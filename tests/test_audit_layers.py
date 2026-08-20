from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import rasterio
from rasterio.transform import from_origin
import yaml

from popsm.availability import REGION_KEYS
from popsm.audit_layers import (
    AUDIT_COLUMNS,
    audit_source_hashes,
    build_farmed_good_audit_layers,
    load_audit_layers,
    write_audit_layers,
)
from popsm.efficiency import geodesic_row_areas
from popsm.eu5_map import Eu5CylindricalTransform
from popsm.location_exports import FARMED_GOODS
from popsm.location_overlap import build_location_overlap_index


def _transform() -> Eu5CylindricalTransform:
    return Eu5CylindricalTransform(
        lon_coefficients=(0.0, 1.0),
        lat_coefficients=(1.0, -1.0, 0.0, 0.0),
        x_mean=0.0,
        y_mean=0.0,
        x_scale=1.0,
        y_scale=1.0,
        calibration_source_sha256="a" * 64,
    )


def _write_locations(path: Path, ids: np.ndarray) -> Path:
    values = np.asarray(ids, dtype=np.uint32)
    rgb = np.stack(
        [
            ((values >> 16) & 0xFF).astype(np.uint8),
            ((values >> 8) & 0xFF).astype(np.uint8),
            (values & 0xFF).astype(np.uint8),
        ]
    )
    with rasterio.open(
        path,
        "w",
        driver="PNG",
        width=values.shape[1],
        height=values.shape[0],
        count=3,
        dtype="uint8",
    ) as destination:
        destination.write(rgb)
    return path


def _write_hyde(path: Path, fractions: np.ndarray, *, source_year: int = 1300) -> Path:
    area_km2 = geodesic_row_areas([0.5], 1.0, 1.0)[0] / 1_000_000.0
    values = np.asarray(fractions, dtype=np.float32) * np.float32(area_km2)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0.0, 1.0, 1.0, 1.0),
        nodata=np.nan,
    ) as destination:
        destination.write(values, 1)
        destination.update_tags(
            requested_year="1337",
            hyde_year=str(source_year),
            units="km²",
        )
    return path


def _write_regions(path: Path) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=2,
        height=1,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(0.0, 1.0, 1.0, 1.0),
        nodata=0,
    ) as destination:
        destination.write(np.array([[1, 13]], dtype=np.uint8), 1)
    return path


def _write_fixture(
    root: Path,
    *,
    hyde_missing_policy: str = "error",
    history_missing_policy: str = "error",
    source_year: int = 1300,
    omit_hyde: bool = False,
    omit_availability: bool = False,
) -> tuple[Path, Path, pl.DataFrame]:
    first_id = 0x010203
    second_id = 0x040506
    locations_png = _write_locations(
        root / "locations.png",
        np.array([[first_id, second_id]], dtype=np.uint32),
    )
    hyde = root / "hyde.tif"
    if not omit_hyde:
        _write_hyde(hyde, np.array([[0.25, 0.75]]), source_year=source_year)

    availability = root / "availability"
    if not omit_availability:
        availability.mkdir(parents=True)
        (availability / "regions.yaml").write_text(
            yaml.safe_dump(
                {
                    "year": 1337,
                    "nodata": 0,
                    "regions": [
                        {"id": index + 1, "key": key, "label": key}
                        for index, key in enumerate(REGION_KEYS)
                    ],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        (availability / "crops.yaml").write_text(
            yaml.safe_dump(
                {
                    "year": 1337,
                    "crops": {
                        "WHE": {
                            "name": "Wheat",
                            "scientific_name": "Triticum aestivum",
                            "existed_in_1337": True,
                            "allowed_regions": ["europe"],
                            "notes": "synthetic test mapping",
                            "sources": ["synthetic fixture"],
                        }
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        _write_regions(availability / "regions.tif")

    good_configs = root / "goods"
    good_configs.mkdir(parents=True)
    for good in FARMED_GOODS:
        components = [{"id": f"{good}_mapped", "gaez_crop": "WHE"}]
        if good == "chili":
            components.append({"id": "chili_custom", "yield_provider": "ecocrop"})
        (good_configs / f"{good}.yaml").write_text(
            yaml.safe_dump(
                {
                    "schema_version": 2,
                    "eu5_good": good,
                    "components": components,
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    audit_config = root / "audits.yaml"
    audit_config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "hyde_cropland": {
                    "raster": str(hyde),
                    "requested_year": 1337,
                    "source_year": 1300,
                    "units": "km²",
                    "missing_policy": hyde_missing_policy,
                },
                "historical_availability": {
                    "directory": str(availability),
                    "year": 1337,
                    "good_config_dir": str(good_configs),
                    "missing_policy": history_missing_policy,
                },
                "output_dir": str(root / "output"),
                "minimum_observed_fraction": 0.999999,
                "maximum_fraction_tolerance": 0.00001,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    reference = pl.DataFrame(
        {
            "location_tag": ["east", "west"],
            "color_id": [second_id, first_id],
        }
    )
    return locations_png, audit_config, reference


def test_builds_complete_null_free_hyde_and_history_table(tmp_path: Path) -> None:
    locations_png, config, reference = _write_fixture(tmp_path)
    hyde = tmp_path / "hyde.tif"
    index = build_location_overlap_index(
        locations_png,
        _transform(),
        hyde,
        reference.get_column("color_id").to_list(),
        chunk_rows=1,
    )

    first = build_farmed_good_audit_layers(
        index, reference, root=tmp_path, config_path=config
    )
    second = build_farmed_good_audit_layers(
        index, reference, root=tmp_path, config_path=config
    )

    assert tuple(first.table.columns) == AUDIT_COLUMNS
    assert first.table.height == 2 * len(FARMED_GOODS)
    assert first.table.null_count().sum_horizontal().item() == 0
    assert first.manifest == second.manifest
    wheat = first.table.filter(pl.col("eu5_good") == "wheat").sort("location_tag")
    assert wheat.get_column("location_tag").to_list() == ["east", "west"]
    assert wheat.get_column("hyde_cropland_fraction_1300").to_list() == pytest.approx(
        [0.75, 0.25], abs=2.0e-7
    )
    assert wheat.get_column("history_available_fraction_1337").to_list() == [
        0.0,
        1.0,
    ]
    assert wheat.get_column("audit_missing_flag").to_list() == [False, False]

    chili = first.table.filter(pl.col("eu5_good") == "chili")
    assert chili.get_column("history_component_coverage_fraction").to_list() == [
        0.5,
        0.5,
    ]
    assert chili.get_column("history_missing_flag").to_list() == [True, True]
    assert set(chili.get_column("history_status")) == {"partial_component_mapping"}
    hashes = audit_source_hashes(first)
    assert hashes["audit_overlap_index"] == index.index_hash
    assert hashes["audit_table"] == first.manifest["hashes"]["audit_table_sha256"]


def test_writer_loader_validates_complete_domain_and_checksums(tmp_path: Path) -> None:
    locations_png, config, reference = _write_fixture(tmp_path)
    index = build_location_overlap_index(
        locations_png,
        _transform(),
        tmp_path / "hyde.tif",
        reference.get_column("color_id").to_list(),
    )
    bundle = build_farmed_good_audit_layers(
        index, reference, root=tmp_path, config_path=config
    )
    written = write_audit_layers(bundle, tmp_path / "artifacts")
    loaded = load_audit_layers(
        written.parquet,
        expected_location_tags=reference.get_column("location_tag").to_list(),
        manifest_path=written.manifest,
    )
    assert loaded.table.equals(bundle.table)
    manifest = json.loads(written.manifest.read_text(encoding="utf-8"))
    assert manifest["artifacts"]["parquet"]["name"] == written.parquet.name

    damaged = pl.read_parquet(written.parquet).with_columns(
        pl.when(
            (pl.col("location_tag") == "east") & (pl.col("eu5_good") == "wheat")
        )
        .then(0.125)
        .otherwise(pl.col("hyde_cropland_fraction_1300"))
        .alias("hyde_cropland_fraction_1300")
    )
    damaged.write_parquet(written.parquet)
    with pytest.raises(ValueError, match="file checksum"):
        load_audit_layers(
            written.parquet,
            expected_location_tags=reference.get_column("location_tag").to_list(),
            manifest_path=written.manifest,
        )


def test_provenance_mismatch_fails_closed(tmp_path: Path) -> None:
    locations_png, config, reference = _write_fixture(tmp_path, source_year=1200)
    index = build_location_overlap_index(
        locations_png,
        _transform(),
        tmp_path / "hyde.tif",
        reference.get_column("color_id").to_list(),
    )
    with pytest.raises(ValueError, match="provenance tag mismatch"):
        build_farmed_good_audit_layers(
            index, reference, root=tmp_path, config_path=config
        )


def test_flags_policy_emits_explicit_missing_states_without_nulls(
    tmp_path: Path,
) -> None:
    locations_png, config, reference = _write_fixture(
        tmp_path,
        hyde_missing_policy="flags",
        history_missing_policy="flags",
        omit_hyde=True,
        omit_availability=True,
    )
    template = tmp_path / "template.tif"
    _write_hyde(template, np.array([[0.0, 0.0]]))
    index = build_location_overlap_index(
        locations_png,
        _transform(),
        template,
        reference.get_column("color_id").to_list(),
    )
    bundle = build_farmed_good_audit_layers(
        index, reference, root=tmp_path, config_path=config
    )

    assert bundle.table.null_count().sum_horizontal().item() == 0
    assert bundle.table.get_column("hyde_missing_flag").all()
    assert bundle.table.get_column("history_missing_flag").all()
    assert set(bundle.table.get_column("hyde_status")) == {"missing_source"}
    assert set(bundle.table.get_column("history_status")) == {"missing_source"}
    assert bundle.table.get_column("hyde_observed_fraction").sum() == 0.0
    assert bundle.table.get_column("history_observed_fraction").sum() == 0.0
