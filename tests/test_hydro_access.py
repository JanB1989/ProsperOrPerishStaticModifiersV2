from __future__ import annotations

import numpy as np
import rasterio
from rasterio.transform import from_origin

from popsm.hydro_access import _read_working_dem, _unit_sphere, derive_access_arrays


def test_unit_sphere_wraps_antimeridian() -> None:
    points = _unit_sphere(np.array([-180.0, 180.0]), np.array([0.0, 0.0]))
    np.testing.assert_allclose(points[0], points[1], atol=1e-12)


def test_derive_access_arrays_returns_geodesic_distance_and_positive_lift() -> None:
    mask = np.zeros((2, 4), dtype=np.uint8)
    mask[0, 1] = 1
    dem = np.array(
        [[10.0, 5.0, 20.0, 30.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float32
    )
    transform = from_origin(-2.0, 1.0, 1.0, 1.0)

    distance, lift = derive_access_arrays(
        mask,
        transform,
        dem,
        target_width=4,
        target_height=2,
        target_transform=transform,
        row_batch_size=1,
    )

    assert distance.shape == (2, 4)
    assert distance[0, 1] == 0.0
    assert 110.0 < distance[0, 2] < 112.0
    assert lift[0, 1] == 0.0
    assert lift[0, 2] == 15.0
    assert lift[0, 0] == 5.0


def test_working_dem_is_reprojected_without_stretching_source_extent(tmp_path) -> None:
    source_path = tmp_path / "regional_dem.tif"
    with rasterio.open(
        source_path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="int16",
        crs="EPSG:4326",
        transform=from_origin(0.0, 4.0, 1.0, 1.0),
        nodata=32767,
    ) as destination:
        destination.write(np.array([[1, 2], [3, 4]], dtype=np.int16), 1)

    result = _read_working_dem(
        source_path,
        shape=(4, 4),
        transform=from_origin(0.0, 4.0, 1.0, 1.0),
    )

    np.testing.assert_array_equal(result[:2, :2], [[1.0, 2.0], [3.0, 4.0]])
    assert np.isnan(result[:, 2:]).all()
    assert np.isnan(result[2:, :]).all()
