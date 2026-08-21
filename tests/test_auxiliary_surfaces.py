from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from popsm.auxiliary_surfaces import (
    AuxiliarySource,
    AuxiliarySurfaceProvenanceError,
    AuxiliaryValidation,
    FRESHWATER_DISTANCE,
    FRESHWATER_LIFT,
    TERRAIN_LABOR,
    TERRAIN_SLOPE,
    auxiliary_sidecar_path,
    materialize_gaez_slope_degrees,
    materialize_terrain_labor,
    register_hydro_surface,
    run_config,
    validate_materialized_auxiliary_surface,
)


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
        transform=from_origin(0.0, 2.0, 1.0, 1.0),
        nodata=-9999.0,
    ) as destination:
        destination.write(values.astype(np.float32), 1)
    return path


def _validation() -> AuxiliaryValidation:
    return AuxiliaryValidation(
        status="pending",
        regions=(),
        evidence_ids=("ev_validation_protocol",),
        notes="Synthetic contract fixture; not an accepted calibration.",
    )


def _distance_parameters() -> dict[str, str]:
    return {
        "engine": "fixture-nearest-geometry",
        "engine_version": "1",
        "earth_model": "WGS84",
        "freshwater_filter": "fixture all freshwater features",
        "grid_specification": "fixture EPSG:4326 1-degree grid",
    }


def _lift_parameters() -> dict[str, str]:
    return {
        "engine": "fixture-nearest-source-lift",
        "engine_version": "1",
        "elevation_datum": "fixture datum",
        "nearest_source_selection": "minimum registered distance",
        "grid_specification": "fixture EPSG:4326 1-degree grid",
    }


def test_materialize_terrain_labor_uses_spatial_slope_and_extraction(
    tmp_path: Path,
) -> None:
    slope = _write_raster(
        tmp_path / "slope.tif",
        np.array([[0.0, 5.0], [10.0, 20.0]]),
    )
    extraction = _write_raster(
        tmp_path / "manual_extraction_distance.tif",
        np.array([[0.0, 1.0], [2.0, 3.0]]),
    )
    output = tmp_path / "terrain.person_days_per_ha.tif"
    result = materialize_terrain_labor(
        slope_path=slope,
        output_path=output,
        slope_evidence_ids=("ev_slope",),
        extraction_distance_path=extraction,
        extraction_distance_evidence_ids=("ev_extraction",),
        free_slope_degrees=5.0,
        person_days_per_ha_per_degree=2.0,
        person_days_per_ha_per_extraction_km=3.0,
        evidence_ids=("ev_operation_labor",),
        validation=_validation(),
    )

    assert result.output_unit == "person_days_per_ha"
    with rasterio.open(output) as source:
        np.testing.assert_allclose(
            source.read(1),
            np.array([[0.0, 3.0], [16.0, 39.0]]),
        )
    manifest = validate_materialized_auxiliary_surface(
        output,
        expected_kind=TERRAIN_LABOR,
        expected_unit="person_days_per_ha",
        required_evidence_ids=("ev_slope", "ev_extraction", "ev_operation_labor"),
    )
    assert manifest["output"]["semantic"] == (
        "spatial_terrain_and_manual_extraction_labor"
    )
    assert {item["role"] for item in manifest["sources"]} == {
        "terrain_slope_degrees",
        "manual_extraction_distance_km",
    }


def test_materialize_gaez_slope_classes_to_degrees(tmp_path: Path) -> None:
    classes = _write_raster(
        tmp_path / "GAEZ-V5.SLOPE-MED.tif",
        np.array([[1.0, 2.0], [9.0, 10.0]]),
    )
    output = tmp_path / "slope_degrees.tif"
    representatives = {
        1: 0.25,
        2: 1.25,
        3: 3.5,
        4: 6.5,
        5: 10.0,
        6: 14.0,
        7: 20.0,
        8: 27.0,
        9: 37.5,
        10: 45.0,
    }
    materialize_gaez_slope_degrees(
        slope_class_path=classes,
        output_path=output,
        class_representative_percent=representatives,
        source_evidence_ids=("ev_gaez_slope",),
        evidence_ids=("ev_slope_conversion",),
        validation=_validation(),
        target_width=2,
        target_height=2,
        target_transform=from_origin(0.0, 2.0, 1.0, 1.0),
    )

    with rasterio.open(output) as source:
        expected = np.degrees(
            np.arctan(np.array([[0.25, 1.25], [37.5, 45.0]]) / 100.0)
        )
        np.testing.assert_allclose(source.read(1), expected, rtol=1e-6)
    manifest = validate_materialized_auxiliary_surface(
        output,
        expected_kind=TERRAIN_SLOPE,
        expected_unit="degree",
        required_evidence_ids=("ev_gaez_slope", "ev_slope_conversion"),
    )
    assert manifest["output"]["semantic"] == "terrain_slope_degrees"


def test_auxiliary_validation_rejects_changed_source_and_output(
    tmp_path: Path,
) -> None:
    slope = _write_raster(tmp_path / "slope.tif", np.full((2, 2), 10.0))
    output = tmp_path / "terrain.tif"
    materialize_terrain_labor(
        slope_path=slope,
        output_path=output,
        slope_evidence_ids=("ev_slope",),
        free_slope_degrees=0.0,
        person_days_per_ha_per_degree=1.0,
        evidence_ids=("ev_labor",),
        validation=_validation(),
    )
    slope.write_bytes(slope.read_bytes() + b"changed")
    with pytest.raises(AuxiliarySurfaceProvenanceError, match="source byte_size"):
        validate_materialized_auxiliary_surface(
            output,
            expected_kind=TERRAIN_LABOR,
            expected_unit="person_days_per_ha",
        )

    # Rebuild, then mutate the canonical raster itself.
    _write_raster(slope, np.full((2, 2), 10.0))
    materialize_terrain_labor(
        slope_path=slope,
        output_path=output,
        slope_evidence_ids=("ev_slope",),
        free_slope_degrees=0.0,
        person_days_per_ha_per_degree=1.0,
        evidence_ids=("ev_labor",),
        validation=_validation(),
    )
    output.write_bytes(output.read_bytes() + b"changed")
    with pytest.raises(AuxiliarySurfaceProvenanceError, match="raster hash"):
        validate_materialized_auxiliary_surface(
            output,
            expected_kind=TERRAIN_LABOR,
            expected_unit="person_days_per_ha",
        )


@pytest.mark.parametrize(
    "forbidden_name",
    [
        "hyde_1300.tif",
        "historical_access.tif",
        "current_production.tif",
        "current_rgo.tif",
        "GAEZ-RES05-YCX.tif",
        "current_cropland.tif",
    ],
)
def test_auxiliary_sources_reject_forbidden_canonical_layers(
    tmp_path: Path,
    forbidden_name: str,
) -> None:
    output = _write_raster(tmp_path / "distance.tif", np.ones((2, 2)))
    rivers = tmp_path / forbidden_name
    rivers.write_text("not a canonical physical source", encoding="utf-8")
    lakes = tmp_path / "hydrolakes.gpkg"
    lakes.write_text("fixture", encoding="utf-8")
    with pytest.raises(AuxiliarySurfaceProvenanceError, match="forbidden"):
        register_hydro_surface(
            output,
            kind=FRESHWATER_DISTANCE,
            sources=(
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
            ),
            evidence_ids=("ev_geodesic_method",),
            validation=_validation(),
            parameters=_distance_parameters(),
        )


def test_hydro_distance_and_lift_sidecars_form_a_verified_chain(
    tmp_path: Path,
) -> None:
    rivers = tmp_path / "hydrorivers.gpkg"
    lakes = tmp_path / "hydrolakes.gpkg"
    rivers.write_text("river geometry fixture", encoding="utf-8")
    lakes.write_text("lake geometry fixture", encoding="utf-8")
    dem = _write_raster(tmp_path / "hydrosheds_dem.tif", np.ones((2, 2)))
    distance = _write_raster(
        tmp_path / "freshwater_distance_km.tif",
        np.array([[0.0, 1.0], [2.0, 3.0]]),
    )
    distance_sources = (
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
        distance,
        kind=FRESHWATER_DISTANCE,
        sources=distance_sources,
        evidence_ids=("ev_geodesic_distance",),
        validation=_validation(),
        parameters=_distance_parameters(),
    )

    lift = _write_raster(
        tmp_path / "freshwater_lift_m.tif",
        np.array([[0.0, 5.0], [10.0, 15.0]]),
    )
    register_hydro_surface(
        lift,
        kind=FRESHWATER_LIFT,
        sources=(
            AuxiliarySource(
                dem,
                "hydrosheds_dem",
                "m",
                ("ev_hydrosheds_dem",),
            ),
            *distance_sources,
            AuxiliarySource(
                distance,
                "freshwater_distance_raster",
                "km",
                ("ev_geodesic_distance",),
            ),
            AuxiliarySource(
                auxiliary_sidecar_path(distance),
                "freshwater_distance_provenance",
                "manifest",
                ("ev_geodesic_distance",),
            ),
        ),
        evidence_ids=("ev_vertical_lift",),
        validation=_validation(),
        parameters=_lift_parameters(),
    )
    manifest = validate_materialized_auxiliary_surface(
        lift,
        expected_kind=FRESHWATER_LIFT,
        expected_unit="m",
        expected_linked_distance=distance,
    )
    assert manifest["output"]["unit"] == "m"

    unrelated = _write_raster(tmp_path / "other_distance.tif", np.ones((2, 2)))
    with pytest.raises(AuxiliarySurfaceProvenanceError, match="different distance"):
        validate_materialized_auxiliary_surface(
            lift,
            expected_kind=FRESHWATER_LIFT,
            expected_unit="m",
            expected_linked_distance=unrelated,
        )


def test_exact_output_unit_is_required_by_ingestion(tmp_path: Path) -> None:
    slope = _write_raster(tmp_path / "slope.tif", np.ones((2, 2)))
    output = tmp_path / "terrain.tif"
    materialize_terrain_labor(
        slope_path=slope,
        output_path=output,
        slope_evidence_ids=("ev_slope",),
        free_slope_degrees=0.0,
        person_days_per_ha_per_degree=1.0,
        evidence_ids=("ev_labor",),
        validation=_validation(),
    )
    with pytest.raises(AuxiliarySurfaceProvenanceError, match="exact unit"):
        validate_materialized_auxiliary_surface(
            output,
            expected_kind=TERRAIN_LABOR,
            expected_unit="days_per_hectare",
        )


def test_config_interface_materializes_a_tracked_terrain_job(
    tmp_path: Path,
) -> None:
    slope = _write_raster(tmp_path / "slope.tif", np.full((2, 2), 8.0))
    config = tmp_path / "auxiliary_surfaces.yaml"
    output = tmp_path / "terrain.tif"
    config.write_text(
        """
schema_version: 1
jobs:
  - id: terrain-fixture
    kind: terrain_labor
    output: terrain.tif
    sources:
      - role: terrain_slope_degrees
        path: slope.tif
        unit: degree
        evidence_ids: [ev_slope]
    parameters:
      free_slope_degrees: 3
      person_days_per_ha_per_degree: 2
    evidence_ids: [ev_labor]
    validation:
      status: pending
      regions: []
      evidence_ids: [ev_validation_protocol]
      notes: fixture
""".lstrip(),
        encoding="utf-8",
    )
    assert run_config(config, dry_run=True) == []
    results = run_config(config)
    assert [item.raster_path for item in results] == [output]
    assert auxiliary_sidecar_path(output).exists()


def test_sidecar_fingerprint_rejects_semantic_tampering(tmp_path: Path) -> None:
    slope = _write_raster(tmp_path / "slope.tif", np.ones((2, 2)))
    output = tmp_path / "terrain.tif"
    materialize_terrain_labor(
        slope_path=slope,
        output_path=output,
        slope_evidence_ids=("ev_slope",),
        free_slope_degrees=0.0,
        person_days_per_ha_per_degree=1.0,
        evidence_ids=("ev_labor",),
        validation=_validation(),
    )
    sidecar = auxiliary_sidecar_path(output)
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    manifest["output"]["unit"] = "hours_per_ha"
    sidecar.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AuxiliarySurfaceProvenanceError, match="fingerprint"):
        validate_materialized_auxiliary_surface(
            output,
            expected_kind=TERRAIN_LABOR,
            expected_unit="person_days_per_ha",
        )
