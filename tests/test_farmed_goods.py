from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from popsm.auxiliary_surfaces import (
    AuxiliarySource,
    AuxiliaryValidation,
    FRESHWATER_DISTANCE,
    FRESHWATER_LIFT,
    auxiliary_sidecar_path,
    materialize_terrain_labor,
    register_hydro_surface,
)
from popsm.efficiency import IrrigationLaborCoefficients, NormalizationAnchors
from popsm.farmed_goods import (
    ComponentLabor,
    FarmedComponent,
    FarmedGoodClimate,
    FarmedGoodConfig,
    FarmedGoodsPipelineConfig,
    build_good_locations,
    build_good_surfaces,
    _required_missing_paths,
    _validate_surface_provenance,
    _write_normalization_anchors_atomic,
    load_good_config,
    load_good_configs,
    plan_good,
    run_goods,
)
from popsm.location_exports import FARMED_GOODS
from popsm.location_overlap import LocationOverlapAggregation


def _write_res05(
    root: Path,
    variable: str,
    crop: str,
    regime: str,
    values: np.ndarray,
) -> Path:
    mapset = f"RES05-{variable}"
    folder = root / "DATA" / "GAEZ-V5" / "MAPSET" / mapset
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"GAEZ-V5.{mapset}.HP0120.AGERA5.HIST.{crop}.{regime}.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=-9.0,
    ) as dest:
        dest.write(values.astype(np.float32), 1)
    return path


def _write_grid(path: Path, values: np.ndarray) -> Path:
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
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=-9.0,
    ) as dest:
        dest.write(values.astype(np.float32), 1)
    return path


def _auxiliary_validation() -> AuxiliaryValidation:
    return AuxiliaryValidation(
        status="pending",
        regions=(),
        evidence_ids=("ev_validation_protocol",),
        notes="Synthetic ingestion fixture.",
    )


def _materialize_terrain(path: Path, values: np.ndarray) -> Path:
    slope = _write_grid(path.with_name(path.stem + ".slope.tif"), values)
    materialize_terrain_labor(
        slope_path=slope,
        output_path=path,
        slope_evidence_ids=("ev_slope",),
        free_slope_degrees=0.0,
        person_days_per_ha_per_degree=1.0,
        evidence_ids=("ev_operation_labor",),
        validation=_auxiliary_validation(),
    )
    return path


def _register_water_access(pipeline: FarmedGoodsPipelineConfig) -> None:
    root = pipeline.water_distance_raster.parent
    rivers = root / "hydrorivers.gpkg"
    lakes = root / "hydrolakes.gpkg"
    rivers.write_text("fixture river geometry", encoding="utf-8")
    lakes.write_text("fixture lake geometry", encoding="utf-8")
    water_sources = (
        AuxiliarySource(
            rivers,
            "hydrorivers_vector",
            "vector_geometry",
            ("ev_hydrorivers",),
        ),
        AuxiliarySource(
            lakes,
            "hydrolakes_vector",
            "vector_geometry",
            ("ev_hydrolakes",),
        ),
    )
    register_hydro_surface(
        pipeline.water_distance_raster,
        kind=FRESHWATER_DISTANCE,
        sources=water_sources,
        evidence_ids=("ev_geodesic_distance",),
        validation=_auxiliary_validation(),
        parameters={
            "engine": "fixture-nearest-geometry",
            "engine_version": "1",
            "earth_model": "WGS84",
            "freshwater_filter": "fixture all freshwater features",
            "grid_specification": "fixture EPSG:4326 1-degree grid",
        },
    )
    dem = _write_grid(root / "hydrosheds_dem.tif", np.ones((2, 2)))
    register_hydro_surface(
        pipeline.water_lift_raster,
        kind=FRESHWATER_LIFT,
        sources=(
            AuxiliarySource(
                dem,
                "hydrosheds_dem",
                "m",
                ("ev_hydrosheds_dem",),
            ),
            *water_sources,
            AuxiliarySource(
                pipeline.water_distance_raster,
                "freshwater_distance_raster",
                "km",
                ("ev_geodesic_distance",),
            ),
            AuxiliarySource(
                auxiliary_sidecar_path(pipeline.water_distance_raster),
                "freshwater_distance_provenance",
                "manifest",
                ("ev_geodesic_distance",),
            ),
        ),
        evidence_ids=("ev_vertical_lift",),
        validation=_auxiliary_validation(),
        parameters={
            "engine": "fixture-nearest-source-lift",
            "engine_version": "1",
            "elevation_datum": "fixture",
            "nearest_source_selection": "minimum registered distance",
            "grid_specification": "fixture EPSG:4326 1-degree grid",
        },
    )


def _component() -> FarmedComponent:
    return FarmedComponent(
        id="test_crop",
        scientific_names=("Test crop",),
        output_form="merchantable",
        output_unit="kg_product",
        yield_provider="gaez_yxx",
        gaez_crop="WHE",
        relationship="direct",
        regimes=("LRLM",),
        output_conversion=0.2,
        labor=ComponentLabor(10.0, 0.1, 0.0, 0.0),
        calibration_status="provisional_prior",
        confidence="medium",
        evidence_ids=(),
        source_ids=("gaez_yxx",),
    )


def _pipeline(tmp_path: Path) -> FarmedGoodsPipelineConfig:
    return FarmedGoodsPipelineConfig(
        custom_yield_root=tmp_path / "custom",
        water_distance_raster=tmp_path / "distance.tif",
        water_lift_raster=tmp_path / "lift.tif",
        export_dir=tmp_path / "exports",
        irrigation_coefficients=IrrigationLaborCoefficients(),
    )


def _config(tmp_path: Path) -> FarmedGoodConfig:
    path = tmp_path / "test_good.yaml"
    path.write_text("schema_version: 2\n", encoding="utf-8")
    anchors = tmp_path / "anchors.yaml"
    anchors.write_text("goods: {}\n", encoding="utf-8")
    return FarmedGoodConfig(
        eu5_good="test_good",
        output_dir=tmp_path / "output",
        output_unit="kg_product",
        components=(_component(),),
        path=path,
        anchor_path=anchors,
        modifier_minimum=-0.3,
        modifier_maximum=0.3,
        diagnostics=("gaez_sxx", "gaez_sx3"),
    )


def test_repository_configs_are_all_explicit_and_complete() -> None:
    configs = load_good_configs()
    assert tuple(config.eu5_good for config in configs) == FARMED_GOODS
    assert all(config.components for config in configs)
    assert all(
        component.yield_provider != "gaez_ycx"
        for config in configs
        for component in config.components
    )
    assert all(
        set(component.regimes) <= {"LRLM", "LILM"}
        for config in configs
        for component in config.components
    )
    terrain_required_goods = {"wine", "olives", "lumber"}
    for config in configs:
        if config.eu5_good not in terrain_required_goods:
            continue
        for component in config.components:
            assert component.labor.terrain_labor_raster is not None
            assert (
                component.labor.terrain_labor_raster_unit
                == "person_days_per_ha"
            )


def test_component_resolves_regime_specific_yield_provider() -> None:
    component = FarmedComponent(
        id="custom_crop",
        scientific_names=("Custom crop",),
        output_form="merchantable",
        output_unit="kg_product",
        yield_provider="ecocrop",
        regime_yield_providers={"LILM": "ecocrop_irrigated"},
        gaez_crop=None,
        relationship="direct",
        regimes=("LRLM", "LILM"),
        output_conversion=1.0,
        labor=ComponentLabor(10.0, 0.1, 0.0, 0.0),
        calibration_status="provisional_prior",
        confidence="medium",
        evidence_ids=(),
        source_ids=(),
    )
    assert component.provider_for("LRLM") == "ecocrop"
    assert component.provider_for("LILM") == "ecocrop_irrigated"


def test_component_rejects_unknown_regime_specific_yield_provider() -> None:
    with pytest.raises(ValueError, match="unsupported canonical provider"):
        FarmedComponent(
            id="custom_crop",
            scientific_names=("Custom crop",),
            output_form="merchantable",
            output_unit="kg_product",
            yield_provider="ecocrop",
            regime_yield_providers={"LILM": "unknown"},
            gaez_crop=None,
            relationship="direct",
            regimes=("LRLM", "LILM"),
            output_conversion=1.0,
            labor=ComponentLabor(10.0, 0.1, 0.0, 0.0),
            calibration_status="provisional_prior",
            confidence="medium",
            evidence_ids=(),
            source_ids=(),
        )
def test_plan_resolves_yxx_and_diagnostics(tmp_path: Path) -> None:
    climate = FarmedGoodClimate(tmp_path)
    for variable in ("YXX", "SXX", "SX3"):
        _write_res05(tmp_path, variable, "WHE", "LRLM", np.ones((2, 2)))
    plan = plan_good(_config(tmp_path), climate, _pipeline(tmp_path))
    assert len(plan) == 1
    assert plan[0].yield_path.name.startswith("GAEZ-V5.RES05-YXX")
    assert plan[0].sxx_path is not None and plan[0].sxx_path.exists()
    assert plan[0].sx3_path is not None and plan[0].sx3_path.exists()


def test_build_direct_surface_applies_conversion_and_labor(tmp_path: Path) -> None:
    climate = FarmedGoodClimate(tmp_path)
    _write_res05(
        tmp_path,
        "YXX",
        "WHE",
        "LRLM",
        np.array([[100.0, 0.0], [50.0, 25.0]]),
    )
    _write_res05(tmp_path, "SXX", "WHE", "LRLM", np.full((2, 2), 8000.0))
    _write_res05(tmp_path, "SX3", "WHE", "LRLM", np.full((2, 2), 5000.0))
    result = build_good_surfaces(
        _config(tmp_path),
        climate,
        _pipeline(tmp_path),
    )
    assert result is not None
    with rasterio.open(result.raw_efficiency) as src:
        raw = src.read(1)
    # 100 kg/ha * .2 / (10 fixed + .1 * 20 merchantable kg)
    assert raw[0, 0] == np.float32(20.0 / 12.0)
    assert raw[0, 1] == 0.0
    with rasterio.open(result.suitable_fraction) as src:
        np.testing.assert_allclose(src.read(1), np.full((2, 2), 0.5))
    assert result.winner_legend.exists()


def test_gaez_global_nodata_is_structural_unsuitable_not_missing(
    tmp_path: Path,
) -> None:
    climate = FarmedGoodClimate(tmp_path)
    values = np.array([[100.0, -9.0], [0.0, 25.0]])
    _write_res05(tmp_path, "YXX", "WHE", "LRLM", values)
    _write_res05(
        tmp_path,
        "SXX",
        "WHE",
        "LRLM",
        np.array([[8000.0, -9.0], [0.0, 4000.0]]),
    )
    _write_res05(
        tmp_path,
        "SX3",
        "WHE",
        "LRLM",
        np.array([[5000.0, -9.0], [0.0, 2500.0]]),
    )

    result = build_good_surfaces(_config(tmp_path), climate, _pipeline(tmp_path))
    assert result is not None
    with rasterio.open(result.raw_efficiency) as src:
        raw = src.read(1)
    with rasterio.open(result.suitable_fraction) as src:
        extent = src.read(1)

    assert raw[0, 1] == 0.0
    assert extent[0, 1] == 0.0
    assert np.isfinite(raw).all()
    assert np.isfinite(extent).all()


def test_spatial_terrain_labor_changes_equal_yield_efficiency(
    tmp_path: Path,
) -> None:
    terrain_path = _materialize_terrain(
        tmp_path / "terrain.person_days_per_ha.tif",
        np.array([[0.0, 10.0], [20.0, 30.0]]),
    )
    component = FarmedComponent(
        **{
            **_component().__dict__,
            "labor": ComponentLabor(
                10.0,
                0.1,
                0.0,
                0.0,
                terrain_labor_raster=terrain_path,
                terrain_labor_raster_unit="person_days_per_ha",
            ),
        }
    )
    base = _config(tmp_path)
    config = FarmedGoodConfig(**{**base.__dict__, "components": (component,)})
    climate = FarmedGoodClimate(tmp_path)
    for variable, values in (
        ("YXX", np.full((2, 2), 100.0)),
        ("SXX", np.full((2, 2), 8000.0)),
        ("SX3", np.full((2, 2), 5000.0)),
    ):
        _write_res05(tmp_path, variable, "WHE", "LRLM", values)

    result = build_good_surfaces(config, climate, _pipeline(tmp_path))
    assert result is not None
    with rasterio.open(result.raw_efficiency) as src:
        values = src.read(1)
    merchantable_yield = 100.0 * 0.2
    expected = merchantable_yield / (
        10.0 + 0.1 * merchantable_yield + np.array([[0.0, 10.0], [20.0, 30.0]])
    )
    np.testing.assert_allclose(values, expected, rtol=1e-6)
    manifest = json.loads(
        (config.output_dir / "surface_manifest.json").read_text(encoding="utf-8")
    )
    assert str(terrain_path) in manifest["inputs"]
    assert str(auxiliary_sidecar_path(terrain_path)) in manifest["inputs"]


def test_declared_spatial_terrain_labor_raster_is_required(
    tmp_path: Path,
) -> None:
    terrain_path = tmp_path / "missing-terrain.person_days_per_ha.tif"
    component = FarmedComponent(
        **{
            **_component().__dict__,
            "labor": ComponentLabor(
                10.0,
                0.1,
                0.0,
                0.0,
                terrain_labor_raster=terrain_path,
                terrain_labor_raster_unit="person_days_per_ha",
            ),
        }
    )
    base = _config(tmp_path)
    config = FarmedGoodConfig(**{**base.__dict__, "components": (component,)})
    climate = FarmedGoodClimate(tmp_path)
    for variable in ("YXX", "SXX", "SX3"):
        _write_res05(tmp_path, variable, "WHE", "LRLM", np.ones((2, 2)))

    with pytest.raises(SystemExit, match="missing-terrain"):
        build_good_surfaces(config, climate, _pipeline(tmp_path))


def test_spatial_terrain_raster_without_provenance_is_rejected(
    tmp_path: Path,
) -> None:
    terrain_path = _write_grid(
        tmp_path / "terrain-without-sidecar.tif",
        np.ones((2, 2)),
    )
    component = FarmedComponent(
        **{
            **_component().__dict__,
            "labor": ComponentLabor(
                10.0,
                0.1,
                0.0,
                0.0,
                terrain_labor_raster=terrain_path,
                terrain_labor_raster_unit="person_days_per_ha",
            ),
        }
    )
    base = _config(tmp_path)
    config = FarmedGoodConfig(**{**base.__dict__, "components": (component,)})
    climate = FarmedGoodClimate(tmp_path)
    for variable in ("YXX", "SXX", "SX3"):
        _write_res05(tmp_path, variable, "WHE", "LRLM", np.ones((2, 2)))

    with pytest.raises(SystemExit, match=r"terrain-without-sidecar\.tif\.json"):
        build_good_surfaces(config, climate, _pipeline(tmp_path))


def test_dry_run_lists_missing_custom_inputs_without_writing(tmp_path: Path) -> None:
    component = FarmedComponent(
        **{
            **_component().__dict__,
            "id": "custom_crop",
            "yield_provider": "ecocrop",
            "gaez_crop": None,
        }
    )
    base = _config(tmp_path)
    config = FarmedGoodConfig(
        **{**base.__dict__, "components": (component,)}
    )
    result = build_good_surfaces(
        config,
        FarmedGoodClimate(tmp_path),
        _pipeline(tmp_path),
        dry_run=True,
    )
    assert result is None
    assert not config.output_dir.exists()


def test_custom_lilm_preflight_requires_irrigation_demand_sidecar(
    tmp_path: Path,
) -> None:
    component = FarmedComponent(
        **{
            **_component().__dict__,
            "id": "custom_irrigated_crop",
            "yield_provider": "ecocrop",
            "gaez_crop": None,
            "regimes": ("LILM",),
        }
    )
    base = _config(tmp_path)
    config = FarmedGoodConfig(**{**base.__dict__, "components": (component,)})
    pipeline = _pipeline(tmp_path)
    candidates = plan_good(config, FarmedGoodClimate(tmp_path), pipeline)

    missing = set(_required_missing_paths(candidates, pipeline))
    assert candidates[0].wdl_path is not None
    assert candidates[0].wdl_path in missing
    assert candidates[0].wdl_path.with_suffix(".tif.json") in missing
    assert auxiliary_sidecar_path(pipeline.water_distance_raster) in missing
    assert auxiliary_sidecar_path(pipeline.water_lift_raster) in missing


def test_location_export_rejects_wholly_missing_suitability_diagnostic_coverage(
    tmp_path: Path,
) -> None:
    class PartialExtentOverlap:
        def aggregate(self, *args: object, **kwargs: object) -> LocationOverlapAggregation:
            return LocationOverlapAggregation(
                location_ids=np.array([0x010203], dtype=np.uint32),
                raw_efficiency=np.array([1.0]),
                viable_fraction=np.array([1.0]),
                observed_fraction=np.array([1.0]),
                extent=np.array([np.nan]),
                winner_code=np.array([1], dtype=np.uint32),
                extent_observed_fraction=np.array([0.0]),
            )

    surfaces = type(
        "Surfaces",
        (),
        {
            "raw_efficiency": tmp_path / "raw.tif",
            "suitable_fraction": tmp_path / "extent.tif",
            "winner": tmp_path / "winner.tif",
        },
    )()

    with pytest.raises(ValueError, match="suitability diagnostic is wholly missing"):
        build_good_locations(
            _config(tmp_path),
            surfaces,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            minimum_observed_fraction=0.999999,
            overlap_index=PartialExtentOverlap(),  # type: ignore[arg-type]
        )


def test_canonical_surface_hash_ignores_audit_only_inputs(tmp_path: Path) -> None:
    climate = FarmedGoodClimate(tmp_path)
    for variable, values in (
        ("YXX", np.array([[100.0, 0.0], [50.0, 25.0]])),
        ("SXX", np.full((2, 2), 8000.0)),
        ("SX3", np.full((2, 2), 5000.0)),
    ):
        _write_res05(tmp_path, variable, "WHE", "LRLM", values)
    config = _config(tmp_path)
    pipeline = _pipeline(tmp_path)
    build_good_surfaces(config, climate, pipeline)
    manifest_path = config.output_dir / "surface_manifest.json"
    before = json.loads(manifest_path.read_text(encoding="utf-8"))["outputs"]

    # These represent the explicitly audit-only/current-state namespaces.
    _write_res05(
        tmp_path,
        "YCX",
        "WHE",
        "LRLM",
        np.full((2, 2), 999_999.0),
    )
    (tmp_path / "hyde_1300_audit.bin").write_bytes(b"changed HYDE")
    (tmp_path / "historical_availability_audit.yaml").write_text(
        "changed: true\n", encoding="utf-8"
    )
    build_good_surfaces(config, climate, pipeline)
    after = json.loads(manifest_path.read_text(encoding="utf-8"))["outputs"]
    assert before == after


def test_suitability_layers_change_diagnostics_not_canonical_efficiency(
    tmp_path: Path,
) -> None:
    climate = FarmedGoodClimate(tmp_path)
    _write_res05(
        tmp_path,
        "YXX",
        "WHE",
        "LRLM",
        np.array([[100.0, 0.0], [50.0, 25.0]]),
    )
    sxx_path = _write_res05(
        tmp_path, "SXX", "WHE", "LRLM", np.full((2, 2), 8000.0)
    )
    sx3_path = _write_res05(
        tmp_path, "SX3", "WHE", "LRLM", np.full((2, 2), 5000.0)
    )
    config = _config(tmp_path)
    build_good_surfaces(config, climate, _pipeline(tmp_path))
    manifest_path = config.output_dir / "surface_manifest.json"
    before = json.loads(manifest_path.read_text(encoding="utf-8"))["outputs"]

    _write_grid(sxx_path, np.full((2, 2), 1000.0))
    _write_grid(sx3_path, np.full((2, 2), 2000.0))
    build_good_surfaces(config, climate, _pipeline(tmp_path))
    after = json.loads(manifest_path.read_text(encoding="utf-8"))["outputs"]

    for canonical in ("raw_efficiency", "viable", "winner"):
        assert after[canonical] == before[canonical]
    assert after["suitable_fraction"] != before["suitable_fraction"]
    assert after["suitability_index"] != before["suitability_index"]


def test_lilm_is_unavailable_beyond_low_technology_water_budget(
    tmp_path: Path,
) -> None:
    component = FarmedComponent(
        **{
            **_component().__dict__,
            "regimes": ("LILM",),
            "labor": ComponentLabor(10.0, 0.1, 2.0, 0.0),
        }
    )
    base = _config(tmp_path)
    config = FarmedGoodConfig(**{**base.__dict__, "components": (component,)})
    climate = FarmedGoodClimate(tmp_path)
    for variable, values in (
        ("YXX", np.full((2, 2), 100.0)),
        ("WDL", np.full((2, 2), 100.0)),
        ("SXX", np.full((2, 2), 8000.0)),
        ("SX3", np.full((2, 2), 5000.0)),
    ):
        _write_res05(tmp_path, variable, "WHE", "LILM", values)
    pipeline = _pipeline(tmp_path)
    _write_grid(
        pipeline.water_distance_raster,
        np.array([[1.0, 11.0], [1.0, 1.0]]),
    )
    _write_grid(
        pipeline.water_lift_raster,
        np.array([[1.0, 1.0], [51.0, 1.0]]),
    )
    _register_water_access(pipeline)
    result = build_good_surfaces(config, climate, pipeline)
    assert result is not None
    with rasterio.open(result.raw_efficiency) as src:
        values = src.read(1)
    assert values[0, 0] > 0
    assert values[0, 1] == 0.0
    assert values[1, 0] == 0.0


def test_normalizer_calibration_is_complete_and_atomic(tmp_path: Path) -> None:
    path = tmp_path / "anchors.yaml"
    path.write_text(
        "schema_version: 1\ngoods:\n"
        + "".join(
            f"  {good}: {{status: uncalibrated, log_q05: null, log_q95: null}}\n"
            for good in FARMED_GOODS
        ),
        encoding="utf-8",
    )
    before = path.read_bytes()
    incomplete = {
        good: NormalizationAnchors(good, 0.1, 1.0)
        for good in FARMED_GOODS[:-1]
    }
    try:
        _write_normalization_anchors_atomic(path, incomplete)
    except ValueError:
        pass
    else:
        raise AssertionError("incomplete calibration unexpectedly succeeded")
    assert path.read_bytes() == before

    complete = {
        good: NormalizationAnchors(good, 0.1, 1.0) for good in FARMED_GOODS
    }
    _write_normalization_anchors_atomic(path, complete)
    document = path.read_text(encoding="utf-8")
    assert document.count("status: accepted") == len(FARMED_GOODS)


def test_partial_runs_cannot_calibrate_or_overwrite_canonical_outputs() -> None:
    try:
        run_goods(["tea"], pilot_providers=["gaez_yxx"])
    except SystemExit as exc:
        assert "incomplete pilot" in str(exc)
    else:
        raise AssertionError("provider-filtered canonical overwrite unexpectedly succeeded")

    try:
        run_goods(["coffee"], calibrate_normalizers=True)
    except SystemExit as exc:
        assert "complete 25-good" in str(exc)
    else:
        raise AssertionError("single-good calibration unexpectedly succeeded")

    try:
        run_goods(FARMED_GOODS, pilot_normalizers=True)
    except SystemExit as exc:
        assert "Pilot normalization is for incomplete subsets" in str(exc)
    else:
        raise AssertionError("complete-set pilot normalization unexpectedly succeeded")

    try:
        run_goods(["rice"], regimes=["LRLM"], export=False)
    except SystemExit as exc:
        assert "diagnostic-only" in str(exc)
    else:
        raise AssertionError("filtered canonical overwrite unexpectedly succeeded")


def test_provider_filtered_surface_is_rejected_by_canonical_export(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "surface_manifest.json"
    manifest.write_text(
        json.dumps({"pilot_scope": {"providers": ["gaez_yxx"]}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="provider-filtered pilot"):
        _validate_surface_provenance(load_good_config("tea"), manifest)
