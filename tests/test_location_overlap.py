from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from popsm.efficiency import weighted_quantile
from popsm.eu5_map import Eu5CylindricalTransform
from popsm.location_overlap import (
    aggregate_location_overlap,
    build_location_overlap_index,
    load_location_overlap_index,
    load_or_build_location_overlap_index,
    write_location_value_raster,
)


def _transform(*, north: float) -> Eu5CylindricalTransform:
    return Eu5CylindricalTransform(
        lon_coefficients=(0.0, 1.0),
        lat_coefficients=(north, -1.0, 0.0, 0.0),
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


def _write_raster(
    path: Path,
    values: np.ndarray,
    *,
    west: float = 0.0,
    north: float | None = None,
    nodata: float | int | None = -9999.0,
    dtype: str = "float32",
) -> Path:
    array = np.asarray(values)
    top = float(array.shape[0] if north is None else north)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=array.shape[1],
        height=array.shape[0],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(west, top, 1.0, 1.0),
        nodata=nodata,
    ) as destination:
        destination.write(array.astype(dtype), 1)
    return path


def test_sparse_index_aggregates_p75_coverage_extent_and_winner(tmp_path: Path) -> None:
    location_id = 0x010203
    locations = _write_locations(
        tmp_path / "locations.png",
        np.full((2, 3), location_id, dtype=np.uint32),
    )
    raw = _write_raster(
        tmp_path / "raw.tif",
        np.array([[1.0, 2.0], [0.0, 4.0]], dtype=np.float32),
        north=2.0,
    )
    extent = _write_raster(
        tmp_path / "extent.tif",
        np.array([[0.0, 0.5], [1.0, 0.5]], dtype=np.float32),
        north=2.0,
    )
    winner = _write_raster(
        tmp_path / "winner.tif",
        np.array([[3, 4], [0, 7]], dtype=np.uint16),
        north=2.0,
        nodata=0,
        dtype="uint16",
    )
    index = build_location_overlap_index(
        locations, _transform(north=2.0), raw, [location_id], chunk_rows=1
    )

    assert index.location_ids.tolist() == [location_id]
    assert index.source_cell_ids.tolist() == [0, 1, 2, 3]
    assert index.pair_location_index.tolist() == [0, 0, 0, 0]
    on_source_area = int(index.pair_area_m2.sum(dtype=np.uint64))
    total_area = int(index.total_location_area_m2[0])
    assert 0 < on_source_area < total_area

    result = aggregate_location_overlap(
        index,
        raw,
        extent_raster=extent,
        winner_raster=winner,
    )
    source_values = np.array([1.0, 2.0, 0.0, 4.0])
    positive = source_values > 0
    expected_p75 = weighted_quantile(
        source_values[positive], index.pair_area_m2[positive], 0.75
    )
    assert result.raw_efficiency[0] == expected_p75
    assert result.observed_fraction[0] == pytest.approx(on_source_area / total_area)
    assert result.viable_fraction[0] == pytest.approx(
        int(index.pair_area_m2[positive].sum(dtype=np.uint64)) / on_source_area
    )
    expected_extent = np.average(
        np.array([0.0, 0.5, 1.0, 0.5]),
        weights=index.pair_area_m2.astype(np.float64),
    )
    assert result.extent is not None
    assert result.extent[0] == pytest.approx(expected_extent)
    assert result.extent_observed_fraction is not None
    assert result.extent_observed_fraction[0] == pytest.approx(
        on_source_area / total_area
    )
    assert result.winner_code is not None
    assert result.winner_code.tolist() == [7]


def test_extent_coverage_counts_partial_nodata_against_full_location_area(
    tmp_path: Path,
) -> None:
    location_id = 0x0A0A0A
    locations = _write_locations(
        tmp_path / "locations.png",
        np.full((1, 2), location_id, dtype=np.uint32),
    )
    raw = _write_raster(
        tmp_path / "raw.tif", np.ones((1, 2), dtype=np.float32), north=1.0
    )
    extent = _write_raster(
        tmp_path / "extent.tif",
        np.array([[0.75, -9999.0]], dtype=np.float32),
        north=1.0,
    )
    index = build_location_overlap_index(
        locations, _transform(north=1.0), raw, [location_id]
    )

    result = index.aggregate(raw, extent_raster=extent)

    assert result.observed_fraction.tolist() == [1.0]
    assert result.extent is not None
    assert result.extent.tolist() == [0.75]
    assert result.extent_observed_fraction is not None
    expected = float(index.pair_area_m2[0] / index.total_location_area_m2[0])
    assert result.extent_observed_fraction[0] == pytest.approx(expected)
    assert result.extent_observed_fraction[0] < 1.0


def test_zero_is_unsuitable_while_nodata_is_unobserved(tmp_path: Path) -> None:
    location_id = 0x123456
    locations = _write_locations(
        tmp_path / "locations.png", np.full((1, 2), location_id, dtype=np.uint32)
    )
    zero = _write_raster(tmp_path / "zero.tif", np.zeros((1, 2)), north=1.0)
    missing = _write_raster(
        tmp_path / "missing.tif", np.full((1, 2), -9999.0), north=1.0
    )
    index = build_location_overlap_index(
        locations, _transform(north=1.0), zero, [location_id]
    )

    unsuitable = index.aggregate(zero)
    assert unsuitable.raw_efficiency.tolist() == [0.0]
    assert unsuitable.viable_fraction.tolist() == [0.0]
    assert unsuitable.observed_fraction.tolist() == [1.0]

    absent = index.aggregate(missing)
    assert np.isnan(absent.raw_efficiency[0])
    assert absent.viable_fraction.tolist() == [0.0]
    assert absent.observed_fraction.tolist() == [0.0]


def test_upper_tail_winner_uses_smallest_code_for_equal_area_tie(tmp_path: Path) -> None:
    location_id = 0x010101
    locations = _write_locations(
        tmp_path / "locations.png", np.full((1, 2), location_id, dtype=np.uint32)
    )
    raw = _write_raster(tmp_path / "raw.tif", np.array([[4.0, 4.0]]), north=1.0)
    winners = _write_raster(
        tmp_path / "winner.tif",
        np.array([[2, 1]], dtype=np.uint16),
        north=1.0,
        nodata=0,
        dtype="uint16",
    )
    index = build_location_overlap_index(
        locations, _transform(north=1.0), raw, [location_id]
    )
    result = index.aggregate(raw, winner_raster=winners)
    assert result.winner_code is not None
    assert result.winner_code.tolist() == [1]


def test_build_is_bit_exact_and_manifest_stable_across_chunk_sizes(
    tmp_path: Path,
) -> None:
    first_id = 0x111111
    second_id = 0x222222
    ids = np.array(
        [
            [first_id, first_id, 0, second_id, second_id, second_id, 0],
            [first_id, first_id, first_id, second_id, 0, second_id, second_id],
            [0, first_id, first_id, first_id, second_id, second_id, second_id],
            [first_id, 0, first_id, second_id, second_id, 0, second_id],
            [first_id, first_id, first_id, 0, second_id, second_id, second_id],
        ],
        dtype=np.uint32,
    )
    locations = _write_locations(tmp_path / "locations.png", ids)
    template = _write_raster(tmp_path / "template.tif", np.ones((5, 6)), north=5.0)
    one = build_location_overlap_index(
        locations,
        _transform(north=5.0),
        template,
        [second_id, first_id],
        chunk_rows=1,
    )
    three = build_location_overlap_index(
        locations,
        _transform(north=5.0),
        template,
        [first_id, second_id],
        chunk_rows=3,
    )

    for field in (
        "location_ids",
        "pair_location_index",
        "source_cell_ids",
        "pair_area_m2",
        "total_location_area_m2",
    ):
        np.testing.assert_array_equal(getattr(one, field), getattr(three, field))
    assert one.profile_hash == three.profile_hash
    assert one.index_hash == three.index_hash
    assert one.manifest == three.manifest


def test_cache_round_trip_validates_arrays_and_rebuilds_changed_profile(
    tmp_path: Path,
) -> None:
    first_id = 0x101010
    second_id = 0x202020
    locations = _write_locations(
        tmp_path / "locations.png",
        np.array([[first_id, second_id]], dtype=np.uint32),
    )
    template = _write_raster(tmp_path / "template.tif", np.ones((1, 2)), north=1.0)
    transform = _transform(north=1.0)
    cache = tmp_path / "overlap-index"

    first = load_or_build_location_overlap_index(
        cache, locations, transform, template, [first_id], chunk_rows=1
    )
    loaded = load_location_overlap_index(cache)
    assert loaded.index_hash == first.index_hash
    assert isinstance(loaded.location_ids, np.memmap)

    changed = load_or_build_location_overlap_index(
        cache, locations, transform, template, [first_id, second_id], chunk_rows=1
    )
    assert changed.index_hash != first.index_hash
    assert changed.location_ids.tolist() == [first_id, second_id]


def test_aggregation_rejects_a_different_geographic_grid(tmp_path: Path) -> None:
    location_id = 0x0A0B0C
    locations = _write_locations(
        tmp_path / "locations.png", np.array([[location_id]], dtype=np.uint32)
    )
    template = _write_raster(tmp_path / "template.tif", np.ones((1, 1)), north=1.0)
    shifted = _write_raster(
        tmp_path / "shifted.tif", np.ones((1, 1)), west=1.0, north=1.0
    )
    index = build_location_overlap_index(
        locations, _transform(north=1.0), template, [location_id]
    )
    with pytest.raises(ValueError, match="grid does not match"):
        index.aggregate(shifted)


def test_chunked_location_paint_does_not_require_a_full_id_map(tmp_path: Path) -> None:
    first_id = 0x010203
    second_id = 0x040506
    ids = np.array(
        [[first_id, second_id, 0], [second_id, first_id, 0]], dtype=np.uint32
    )
    locations = _write_locations(tmp_path / "locations.png", ids)
    output = write_location_value_raster(
        locations,
        tmp_path / "painted.tif",
        [first_id, second_id],
        [0.25, 0.75],
        chunk_rows=1,
    )
    with rasterio.open(output) as source:
        painted = source.read(1)
    np.testing.assert_allclose(painted[:, :2], [[0.25, 0.75], [0.75, 0.25]])
    assert np.isnan(painted[:, 2]).all()


def test_chunked_location_paint_keeps_unsorted_ids_aligned(tmp_path: Path) -> None:
    first_id = 0x010203
    second_id = 0x040506
    locations = _write_locations(
        tmp_path / "locations.png",
        np.array([[first_id, second_id], [second_id, first_id]], dtype=np.uint32),
    )

    output = write_location_value_raster(
        locations,
        tmp_path / "painted-unsorted.tif",
        [second_id, first_id],
        [0.75, 0.25],
        chunk_rows=1,
    )

    with rasterio.open(output) as source:
        painted = source.read(1)
    np.testing.assert_allclose(painted, [[0.25, 0.75], [0.75, 0.25]])
