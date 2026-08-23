from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from popsm.custom_yields import (
    CustomYieldProvenanceError,
    EcoCropParameters,
    ForestIncrementParameters,
    IRRIGATION_DEMAND_FORMULA,
    IRRIGATION_DEMAND_PROVIDER,
    IRRIGATION_DEMAND_SEMANTIC,
    IRRIGATION_DEMAND_UNIT,
    LowInputTrial,
    MaterializedIrrigationDemand,
    SilkChainParameters,
    TrapezoidEnvelope,
    ValidationRecord,
    calibrate_low_input_trials,
    convert_host_leaf_to_raw_silk,
    environmental_response,
    file_sha256,
    manifest_fingerprint,
    materialize_ecocrop_yield,
    materialize_irrigation_demand,
    materialize_mod17_forest_increment,
    materialize_silk_yield,
    mod17_to_merchantable_increment,
    run_materialization_config,
    sidecar_path,
    upper_quantile_climatology,
    validate_materialized_custom_yield,
    validate_materialized_irrigation_demand,
    validate_source_role,
)


def test_irrigated_ecocrop_removes_drought_limit_but_retains_excess_rain_limit() -> None:
    parameters = EcoCropParameters(
        temperature_c=TrapezoidEnvelope(10.0, 20.0, 35.0, 45.0),
        annual_precipitation_mm=TrapezoidEnvelope(100.0, 200.0, 300.0, 400.0),
        calibration_quantile=0.5,
        evidence_ids=("fixture",),
    )
    response = environmental_response(
        [30.0, 30.0, 30.0, 30.0],
        [0.0, 250.0, 350.0, 500.0],
        [1.0, 1.0, 1.0, 1.0],
        parameters,
        precipitation_limited=False,
    )
    assert response.tolist() == pytest.approx([1.0, 1.0, 0.5, 0.0])


def test_structural_zero_soil_overrides_missing_climate_only_for_known_zero() -> None:
    parameters = EcoCropParameters(
        temperature_c=TrapezoidEnvelope(4.0, 10.0, 18.0, 24.0),
        annual_precipitation_mm=TrapezoidEnvelope(250.0, 400.0, 850.0, 1400.0),
        calibration_quantile=0.5,
        evidence_ids=("fixture",),
    )
    response = environmental_response(
        [np.nan, np.nan, 15.0, -5.0],
        [np.nan, np.nan, 600.0, 600.0],
        [0.0, np.nan, 0.0, np.nan],
        parameters,
    )
    assert response[0] == 0.0
    assert np.isnan(response[1])
    assert response[2] == 0.0
    assert response[3] == 0.0


def _write_raster(path: Path, values: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0.0, float(values.shape[0]), 1.0, 1.0),
        nodata=-9999.0,
    ) as destination:
        destination.write(values.astype(np.float32), 1)
    return path


def _write_json(path: Path, value: object) -> Path:
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return path


def _parameters(path: Path) -> Path:
    return _write_json(
        path,
        {
            "schema_version": 1,
            "temperature_c": {
                "minimum": 0.0,
                "lower_optimum": 10.0,
                "upper_optimum": 20.0,
                "maximum": 30.0,
            },
            "annual_precipitation_mm": {
                "minimum": 0.0,
                "lower_optimum": 500.0,
                "upper_optimum": 1000.0,
                "maximum": 1500.0,
            },
            "calibration_quantile": 0.5,
            "evidence_ids": ["ecocrop_fixture"],
        },
    )


def _trials(path: Path) -> Path:
    return _write_json(
        path,
        {
            "schema_version": 1,
            "management": "low_input",
            "output_unit": "kg_leaf_per_ha_year",
            "trials": [
                {
                    "trial_id": "trial-optimum",
                    "yield_per_ha": 100.0,
                    "mean_temperature_c": 15.0,
                    "annual_precipitation_mm": 750.0,
                    "soil_response": 1.0,
                    "evidence_id": "trial_source_a",
                    "validation_region": "region-a",
                },
                {
                    "trial_id": "trial-marginal",
                    "yield_per_ha": 50.0,
                    "mean_temperature_c": 5.0,
                    "annual_precipitation_mm": 750.0,
                    "soil_response": 1.0,
                    "evidence_id": "trial_source_b",
                    "validation_region": "region-b",
                },
            ],
        },
    )


def _validation() -> ValidationRecord:
    return ValidationRecord(
        status="partial",
        regions=("holdout-a",),
        evidence_ids=("validation_a",),
        notes="Synthetic fixture only.",
    )


def _materialize_host(tmp_path: Path):
    temperature = _write_raster(
        tmp_path / "temperature.tif",
        np.array([[15.0, 5.0, 25.0], [0.0, 30.0, -9999.0]]),
    )
    precipitation = _write_raster(
        tmp_path / "precipitation.tif",
        np.array([[750.0, 750.0, 750.0], [750.0, 750.0, -9999.0]]),
    )
    soil = _write_raster(
        tmp_path / "soil.tif",
        np.array([[1.0, 1.0, 1.0], [1.0, 1.0, -9999.0]]),
    )
    return materialize_ecocrop_yield(
        temperature_path=temperature,
        precipitation_path=precipitation,
        soil_response_path=soil,
        soil_role="hwsd_soil_response",
        ecocrop_parameters_path=_parameters(tmp_path / "ecocrop.json"),
        low_input_trials_path=_trials(tmp_path / "trials.json"),
        output_path=tmp_path / "host_leaf.tif",
        output_unit="kg_leaf_per_ha_year",
        validation=_validation(),
    )


def _materialize_irrigation(tmp_path: Path):
    requirement = _write_raster(
        tmp_path / "crop-water-requirement.tif",
        np.array([[100.0, 50.0, -9999.0], [30.0, 0.0, 75.0]]),
    )
    precipitation = _write_raster(
        tmp_path / "effective-precipitation.tif",
        np.array([[40.0, 80.0, -9999.0], [5.0, 0.0, 25.0]]),
    )
    return materialize_irrigation_demand(
        crop_water_requirement_path=requirement,
        effective_precipitation_path=precipitation,
        output_path=tmp_path / "fixture.wdl_mm.tif",
        crop_water_requirement_evidence_ids=("crop-water-review",),
        effective_precipitation_evidence_ids=(
            "agera5-2001-2020",
            "effective-precipitation-method",
        ),
        validation=_validation(),
    )


def test_trapezoid_and_low_input_calibration_are_physical() -> None:
    parameters = EcoCropParameters(
        temperature_c=TrapezoidEnvelope(0.0, 10.0, 20.0, 30.0),
        annual_precipitation_mm=TrapezoidEnvelope(0.0, 500.0, 1000.0, 1500.0),
        calibration_quantile=0.5,
        evidence_ids=("ecocrop",),
    )
    response = parameters.temperature_c.response(
        np.array([-1.0, 0.0, 5.0, 10.0, 20.0, 25.0, 30.0, 31.0])
    )
    np.testing.assert_allclose(response, [0.0, 0.0, 0.5, 1.0, 1.0, 0.5, 0.0, 0.0])
    trials = (
        LowInputTrial("a", 100.0, 15.0, 750.0, 1.0, "ev-a", "a"),
        LowInputTrial("b", 50.0, 5.0, 750.0, 1.0, "ev-b", "b"),
    )
    calibration = calibrate_low_input_trials(trials, parameters)
    assert calibration.maximum_yield_per_ha == 100.0
    assert calibration.trial_count == 2


def test_ecocrop_integration_materializes_and_validates_sidecar(tmp_path: Path) -> None:
    result = _materialize_host(tmp_path)
    with rasterio.open(result.raster_path) as source:
        values = source.read(1, masked=True).filled(np.nan)
    np.testing.assert_allclose(values[0], [100.0, 50.0, 50.0])
    np.testing.assert_allclose(values[1, :2], [0.0, 0.0])
    assert np.isnan(values[1, 2])

    manifest = validate_materialized_custom_yield(
        result.raster_path,
        expected_provider="ecocrop",
        expected_output_unit="kg_leaf_per_ha_year",
        required_evidence_ids=("trial_source_a", "ecocrop_fixture"),
    )
    assert manifest["calibration"]["status"] == "calibrated_low_input_trials"
    assert manifest["calibration"]["trial_count"] == 2
    assert {item["role"] for item in manifest["sources"]} == {
        "agera5_temperature_2001_2020_climatology",
        "agera5_precipitation_2001_2020_climatology",
        "hwsd_soil_response",
        "fao_ecocrop_parameters",
        "low_input_trial_yields",
    }

    before = result.sidecar_path.read_bytes()
    _materialize_host(tmp_path)
    assert result.sidecar_path.read_bytes() == before


def test_mod17_upper_quantile_conversion_and_materialization(tmp_path: Path) -> None:
    stack = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
    climatology = upper_quantile_climatology(
        stack,
        quantile=0.75,
        minimum_observations=2,
    )
    np.testing.assert_allclose(climatology, [[2.5, 3.5]])
    parameters = ForestIncrementParameters(
        input_unit="fixture_npp",
        output_unit="fixture_roundwood",
        climatology_quantile=0.75,
        minimum_years=2,
        input_to_kg_carbon_per_m2_year=1.0,
        carbon_to_dry_biomass_ratio=1.0,
        stem_allocation_fraction=1.0,
        merchantable_fraction=1.0,
        kg_dry_biomass_per_output_unit=1.0,
        evidence_ids=("forest_fixture",),
    )
    np.testing.assert_allclose(
        mod17_to_merchantable_increment(climatology, parameters),
        [[25_000.0, 35_000.0]],
    )

    first = _write_raster(tmp_path / "npp-1.tif", stack[0])
    second = _write_raster(tmp_path / "npp-2.tif", stack[1])
    parameter_path = _write_json(
        tmp_path / "forest.json",
        {"schema_version": 1, **parameters.__dict__},
    )
    # Tuples serialize as JSON lists and remain explicit source values.
    result = materialize_mod17_forest_increment(
        annual_npp_paths=(first, second),
        conversion_parameters_path=parameter_path,
        output_path=tmp_path / "forest.tif",
        validation=_validation(),
    )
    manifest = validate_materialized_custom_yield(
        result.raster_path,
        expected_provider="mod17_npp",
        expected_output_unit="fixture_roundwood",
    )
    assert manifest["parameters"]["climatology_quantile"] == 0.75
    assert [item["role"] for item in manifest["sources"]].count("mod17_npp") == 2
    with rasterio.open(result.raster_path) as source:
        np.testing.assert_allclose(source.read(1), [[25_000.0, 35_000.0]])

    missing_first = _write_raster(
        tmp_path / "npp-missing-1.tif", np.array([[-9999.0, 2.0]])
    )
    missing_second = _write_raster(
        tmp_path / "npp-missing-2.tif", np.array([[-9999.0, 4.0]])
    )
    zones = _write_raster(tmp_path / "zones.tif", np.array([[0.0, 1.0]]))
    structural = materialize_mod17_forest_increment(
        annual_npp_paths=(missing_first, missing_second),
        conversion_parameters_path=parameter_path,
        output_path=tmp_path / "forest-structural-zero.tif",
        validation=_validation(),
        forest_zone_response_path=zones,
    )
    with rasterio.open(structural.raster_path) as source:
        values = source.read(1, masked=True).filled(np.nan)
    assert values[0, 0] == 0.0
    assert values[0, 1] == 35_000.0


def test_silk_chain_requires_validated_host_provenance(tmp_path: Path) -> None:
    host = _materialize_host(tmp_path)
    parameters = SilkChainParameters(
        input_unit="kg_leaf_per_ha_year",
        output_unit="kg_raw_silk_per_ha_year",
        leaf_kg_per_cocoon_kg=2.0,
        cocoon_kg_per_raw_silk_kg=4.0,
        rearing_survival_fraction=0.5,
        processing_recovery_fraction=0.8,
        evidence_ids=("silk_fixture",),
    )
    np.testing.assert_allclose(
        convert_host_leaf_to_raw_silk(np.array([100.0, 50.0]), parameters),
        [5.0, 2.5],
    )
    parameter_path = _write_json(
        tmp_path / "silk.json",
        {"schema_version": 1, **parameters.__dict__},
    )
    result = materialize_silk_yield(
        host_leaf_yield_path=host.raster_path,
        chain_parameters_path=parameter_path,
        output_path=tmp_path / "raw_silk.tif",
        validation=_validation(),
    )
    manifest = validate_materialized_custom_yield(
        result.raster_path,
        expected_provider="ecocrop_sericulture",
        expected_output_unit="kg_raw_silk_per_ha_year",
    )
    assert manifest["calibration"]["host_output_sha256"] == host.output_sha256
    with rasterio.open(result.raster_path) as source:
        values = source.read(1, masked=True).filled(np.nan)
    np.testing.assert_allclose(values[0], [5.0, 2.5, 2.5])


def test_tampered_output_and_sidecar_are_rejected(tmp_path: Path) -> None:
    result = _materialize_host(tmp_path)
    manifest = json.loads(result.sidecar_path.read_text(encoding="utf-8"))
    manifest["parameters"]["calibrated_maximum_yield_per_ha"] = 999_999.0
    _write_json(result.sidecar_path, manifest)
    with pytest.raises(CustomYieldProvenanceError, match="fingerprint"):
        validate_materialized_custom_yield(result.raster_path)

    _materialize_host(tmp_path)
    with rasterio.open(result.raster_path, "r+") as destination:
        values = destination.read(1)
        values[0, 0] += 1.0
        destination.write(values, 1)
    with pytest.raises(CustomYieldProvenanceError, match="raster hash"):
        validate_materialized_custom_yield(result.raster_path)


def test_forbidden_source_roles_fail_even_with_recomputed_fingerprint(
    tmp_path: Path,
) -> None:
    result = _materialize_host(tmp_path)
    manifest = json.loads(result.sidecar_path.read_text(encoding="utf-8"))
    manifest["sources"][0]["role"] = "current-production-density"
    body = dict(manifest)
    body.pop("manifest_fingerprint")
    manifest["manifest_fingerprint"] = manifest_fingerprint(body)
    _write_json(result.sidecar_path, manifest)
    with pytest.raises(CustomYieldProvenanceError, match="forbidden"):
        validate_materialized_custom_yield(result.raster_path)

    for role in (
        "GAEZ-RES05-YCX",
        "HYDE_1300",
        "history",
        "historical_availability",
        "current_RGO",
        "price_surface",
        "native-range-mask",
        "occurrence_density",
    ):
        with pytest.raises(CustomYieldProvenanceError, match="forbidden"):
            validate_source_role(role)


def test_trial_file_cannot_substitute_current_production(tmp_path: Path) -> None:
    result = _trials(tmp_path / "trials.json")
    raw = json.loads(result.read_text(encoding="utf-8"))
    raw["management"] = "current_production"
    _write_json(result, raw)
    temperature = _write_raster(tmp_path / "temperature.tif", np.ones((1, 1)))
    precipitation = _write_raster(tmp_path / "precipitation.tif", np.ones((1, 1)))
    soil = _write_raster(tmp_path / "soil.tif", np.ones((1, 1)))
    with pytest.raises(CustomYieldProvenanceError, match="low_input"):
        materialize_ecocrop_yield(
            temperature_path=temperature,
            precipitation_path=precipitation,
            soil_response_path=soil,
            soil_role="hwsd_soil_response",
            ecocrop_parameters_path=_parameters(tmp_path / "ecocrop.json"),
            low_input_trials_path=result,
            output_path=tmp_path / "bad.tif",
            output_unit="kg_leaf_per_ha_year",
            validation=_validation(),
        )


def test_missing_sidecar_is_not_accepted(tmp_path: Path) -> None:
    raster = _write_raster(tmp_path / "unproven.tif", np.ones((1, 1)))
    assert not sidecar_path(raster).exists()
    with pytest.raises(CustomYieldProvenanceError, match="sidecar"):
        validate_materialized_custom_yield(raster)


def test_irrigation_demand_materializes_exact_contract_and_formula(
    tmp_path: Path,
) -> None:
    result = _materialize_irrigation(tmp_path)
    assert result.provider == IRRIGATION_DEMAND_PROVIDER
    assert result.output_unit == IRRIGATION_DEMAND_UNIT
    assert result.output_semantic == IRRIGATION_DEMAND_SEMANTIC
    with rasterio.open(result.raster_path) as source:
        values = source.read(1, masked=True).filled(np.nan)
    np.testing.assert_allclose(values[0, :2], [60.0, 0.0])
    np.testing.assert_allclose(values[1], [25.0, 0.0, 50.0])
    assert np.isnan(values[0, 2])

    manifest = validate_materialized_irrigation_demand(
        result.raster_path,
        required_evidence_ids=("crop-water-review", "agera5-2001-2020"),
    )
    assert manifest["provider"] == IRRIGATION_DEMAND_PROVIDER
    assert manifest["model_formula"] == IRRIGATION_DEMAND_FORMULA
    assert manifest["output"]["semantic"] == IRRIGATION_DEMAND_SEMANTIC
    assert manifest["output"]["unit"] == IRRIGATION_DEMAND_UNIT
    assert all(len(source["sha256"]) == 64 for source in manifest["sources"])
    assert {source["role"] for source in manifest["sources"]} == {
        "crop_water_requirement_per_growing_period",
        "agera5_effective_precipitation_2001_2020_growing_period",
    }

    before = result.sidecar_path.read_bytes()
    _materialize_irrigation(tmp_path)
    assert result.sidecar_path.read_bytes() == before


def test_irrigation_validator_recomputes_formula_after_self_consistent_tamper(
    tmp_path: Path,
) -> None:
    result = _materialize_irrigation(tmp_path)
    with rasterio.open(result.raster_path, "r+") as destination:
        values = destination.read(1)
        values[0, 0] = 999.0
        destination.write(values, 1)
    manifest = json.loads(result.sidecar_path.read_text(encoding="utf-8"))
    manifest["output"]["sha256"] = file_sha256(result.raster_path)
    body = dict(manifest)
    body.pop("manifest_fingerprint")
    manifest["manifest_fingerprint"] = manifest_fingerprint(body)
    _write_json(result.sidecar_path, manifest)

    with pytest.raises(CustomYieldProvenanceError, match="canonical formula"):
        validate_materialized_irrigation_demand(result.raster_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("semantic", "generic_water", "semantic"),
        ("unit", "mm_per_year", "unit"),
    ],
)
def test_irrigation_output_contract_is_exact_even_with_new_fingerprint(
    tmp_path: Path,
    field: str,
    value: str,
    message: str,
) -> None:
    result = _materialize_irrigation(tmp_path)
    manifest = json.loads(result.sidecar_path.read_text(encoding="utf-8"))
    manifest["output"][field] = value
    body = dict(manifest)
    body.pop("manifest_fingerprint")
    manifest["manifest_fingerprint"] = manifest_fingerprint(body)
    _write_json(result.sidecar_path, manifest)
    with pytest.raises(CustomYieldProvenanceError, match=message):
        validate_materialized_irrigation_demand(result.raster_path)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("provider", "opaque_water_model", "provider"),
        ("model_formula", "WDL=provided_raster", "formula"),
    ],
)
def test_irrigation_provider_and_formula_are_frozen(
    tmp_path: Path,
    field: str,
    value: str,
    message: str,
) -> None:
    result = _materialize_irrigation(tmp_path)
    manifest = json.loads(result.sidecar_path.read_text(encoding="utf-8"))
    manifest[field] = value
    body = dict(manifest)
    body.pop("manifest_fingerprint")
    manifest["manifest_fingerprint"] = manifest_fingerprint(body)
    _write_json(result.sidecar_path, manifest)
    with pytest.raises(CustomYieldProvenanceError, match=message):
        validate_materialized_irrigation_demand(result.raster_path)


@pytest.mark.parametrize(
    "role",
    [
        "audit_layer",
        "current-production-water-demand",
        "GAEZ-RES05-YCX",
        "HYDE_audit",
        "current_RGO_audit",
    ],
)
def test_irrigation_sources_reject_audit_current_production_and_ycx(
    tmp_path: Path,
    role: str,
) -> None:
    result = _materialize_irrigation(tmp_path)
    manifest = json.loads(result.sidecar_path.read_text(encoding="utf-8"))
    manifest["sources"][0]["role"] = role
    body = dict(manifest)
    body.pop("manifest_fingerprint")
    manifest["manifest_fingerprint"] = manifest_fingerprint(body)
    _write_json(result.sidecar_path, manifest)
    with pytest.raises(CustomYieldProvenanceError, match="forbidden"):
        validate_materialized_irrigation_demand(result.raster_path)


def test_irrigation_source_hashes_and_evidence_fail_closed(tmp_path: Path) -> None:
    result = _materialize_irrigation(tmp_path)
    with pytest.raises(CustomYieldProvenanceError, match="required evidence_ids"):
        validate_materialized_irrigation_demand(
            result.raster_path,
            required_evidence_ids=("missing-review",),
        )

    manifest = json.loads(result.sidecar_path.read_text(encoding="utf-8"))
    requirement_path = Path(
        next(
            source["path"]
            for source in manifest["sources"]
            if source["role"] == "crop_water_requirement_per_growing_period"
        )
    )
    with rasterio.open(requirement_path, "r+") as destination:
        values = destination.read(1)
        values[0, 0] += 1.0
        destination.write(values, 1)
    with pytest.raises(CustomYieldProvenanceError, match="source hash mismatch"):
        validate_materialized_irrigation_demand(result.raster_path)

    with pytest.raises(CustomYieldProvenanceError, match="requires nonempty"):
        materialize_irrigation_demand(
            crop_water_requirement_path=requirement_path,
            effective_precipitation_path=tmp_path / "effective-precipitation.tif",
            output_path=tmp_path / "missing-evidence.wdl_mm.tif",
            crop_water_requirement_evidence_ids=(),
            effective_precipitation_evidence_ids=("agera5",),
            validation=_validation(),
        )


def test_irrigation_job_config_materializes_and_validates(tmp_path: Path) -> None:
    _write_raster(
        tmp_path / "requirement.tif",
        np.array([[90.0, 20.0]], dtype=np.float32),
    )
    _write_raster(
        tmp_path / "precipitation.tif",
        np.array([[30.0, 40.0]], dtype=np.float32),
    )
    config = _write_json(
        tmp_path / "custom-yields.yaml",
        {
            "schema_version": 1,
            "jobs": [],
            "irrigation_jobs": [
                {
                    "id": "fixture-water",
                    "provider": IRRIGATION_DEMAND_PROVIDER,
                    "output": "fixture.wdl_mm.tif",
                    "output_unit": IRRIGATION_DEMAND_UNIT,
                    "output_semantic": IRRIGATION_DEMAND_SEMANTIC,
                    "sources": {
                        "crop_water_requirement": {
                            "path": "requirement.tif",
                            "evidence_ids": ["crop-water"],
                        },
                        "effective_precipitation": {
                            "path": "precipitation.tif",
                            "evidence_ids": ["agera5", "effective-rain"],
                        },
                    },
                    "validation": {
                        "status": "partial",
                        "regions": ["region-a"],
                        "evidence_ids": ["validation-a"],
                        "notes": "fixture",
                    },
                }
            ],
        },
    )
    built = run_materialization_config(config, only="fixture-water")
    assert len(built) == 1
    assert isinstance(built[0], MaterializedIrrigationDemand)
    validated = run_materialization_config(
        config,
        only="fixture-water",
        validate_only=True,
    )
    assert validated[0].output_semantic == IRRIGATION_DEMAND_SEMANTIC
