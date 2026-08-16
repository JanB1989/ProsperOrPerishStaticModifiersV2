from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import rasterio
from rasterio.transform import from_origin

from popsm.eu5_map import (
    CYLINDRICAL_MODEL_ID,
    DEFAULT_LABELING_BASELINE,
    EU5_MAP_CRS,
    Eu5CylindricalTransform,
    Eu5MapConfig,
    hex_to_rgb_int,
    layer_output_path,
    location_ids,
    location_mean_from_georaster,
    map_affine,
    map_size,
    ownable_location_colors,
    warp_raster,
    write_basemap,
    write_qgis_project,
    zonal_mean,
)
from popsm.paths import resolve_host_path

HASH = "a" * 64
RED = 0xFF0000
GREEN = 0x00FF00


def _write_rgb_png(path: Path) -> None:
    rgb = np.stack(
        [
            np.array([[255, 0], [255, 0]], dtype=np.uint8),
            np.array([[0, 255], [0, 255]], dtype=np.uint8),
            np.zeros((2, 2), dtype=np.uint8),
        ]
    )
    profile = {
        "driver": "PNG",
        "width": 2,
        "height": 2,
        "count": 3,
        "dtype": "uint8",
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(rgb)


def _write_baseline(
    path: Path,
    *,
    hexes: tuple[str, ...] = ("#ff0000", "#00ff00"),
    materials: tuple[str, ...] = ("coffee", "wheat"),
) -> Path:
    pl.DataFrame(
        {
            "location_tag": [f"loc{i}" for i in range(len(hexes))],
            "location_hex": list(hexes),
            "raw_material": list(materials),
        }
    ).write_parquet(path)
    return path


def _linear_transform() -> Eu5CylindricalTransform:
    return Eu5CylindricalTransform(
        lon_coefficients=(0.0, 1.0),
        lat_coefficients=(0.0, -1.0, 0.0, 0.0),
        x_mean=0.0,
        y_mean=0.0,
        x_scale=1.0,
        y_scale=1.0,
        calibration_source_sha256=HASH,
    )


def test_lon_depends_only_on_x_and_lat_only_on_y() -> None:
    transform = _linear_transform()
    lon, lat = transform.predict(np.array([2.0, 2.0]), np.array([1.0, 8.0]))
    np.testing.assert_allclose(lon, [2.0, 2.0])
    np.testing.assert_allclose(lat, [-1.0, -8.0])


def test_inverse_recovers_linear_map_pixels() -> None:
    transform = _offset_transform()
    x = np.array([0.5, 1.5, 3.0])
    y = np.array([0.5, 1.5, 2.5])
    lon, lat = transform.predict(x, y)
    np.testing.assert_allclose(transform.x_from_lon(lon, width=8), x)
    np.testing.assert_allclose(transform.y_from_lat(lat), y)


def test_inverse_recovers_cubic_calibration() -> None:
    transform = Eu5CylindricalTransform.from_mapping(
        {
            "model": CYLINDRICAL_MODEL_ID,
            "lon_coefficients": [50.89332231474497, 56.42570990310341],
            "lat_coefficients": [21.73660253038201, -22.24162279574547, -0.7427315392085261, 0.2549860773789665],
            "x_mean": 10006.981739540774,
            "x_scale": 2569.2676535359483,
            "y_mean": 3634.3108362695416,
            "y_scale": 1265.069335800344,
            "calibration_source_sha256": HASH,
        }
    )
    x = np.array([100.0, 4000.0, 10000.0, 16000.0])
    y = np.array([100.0, 1500.0, 3600.0, 7000.0])
    lon, lat = transform.predict(x, y)
    np.testing.assert_allclose(transform.x_from_lon(lon, width=20000), x, rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(transform.y_from_lat(lat), y, rtol=1e-6, atol=1e-4)


def test_antimeridian_wrap() -> None:
    transform = Eu5CylindricalTransform(
        lon_coefficients=(170.0, 30.0),
        lat_coefficients=(0.0, 1.0, 0.0, 0.0),
        x_mean=0.0,
        y_mean=0.0,
        x_scale=1.0,
        y_scale=1.0,
        calibration_source_sha256=HASH,
    )
    lon = transform.lon_from_x(np.array([0.0, 1.0]))
    np.testing.assert_allclose(lon, [170.0, -160.0])


def test_scale_preserves_geographic_prediction() -> None:
    transform = Eu5CylindricalTransform.from_mapping(
        {
            "model": CYLINDRICAL_MODEL_ID,
            "lon_coefficients": [50.0, 56.0],
            "lat_coefficients": [21.0, -22.0, -0.7, 0.25],
            "x_mean": 10000.0,
            "y_mean": 3600.0,
            "x_scale": 2500.0,
            "y_scale": 1200.0,
            "calibration_source_sha256": HASH,
        }
    )
    scaled = transform.scaled(0.25)
    x, y = np.array([8000.0]), np.array([2000.0])
    lon, lat = transform.predict(x, y)
    lon_s, lat_s = scaled.predict(x * 0.25, y * 0.25)
    np.testing.assert_allclose(lon_s, lon)
    np.testing.assert_allclose(lat_s, lat)


def test_windows_path_resolves_under_wsl() -> None:
    path = resolve_host_path(r"C:\Games\steamapps\common\Europa Universalis V")
    assert str(path).replace("\\", "/") in {
        "/mnt/c/Games/steamapps/common/Europa Universalis V",
        "C:/Games/steamapps/common/Europa Universalis V",
    }


def _offset_transform() -> Eu5CylindricalTransform:
    """lon = 100 + x, lat = 50 - y. Avoids GDAL dropping an identity geotransform."""

    return Eu5CylindricalTransform(
        lon_coefficients=(100.0, 1.0),
        lat_coefficients=(50.0, -1.0, 0.0, 0.0),
        x_mean=0.0,
        y_mean=0.0,
        x_scale=1.0,
        y_scale=1.0,
        calibration_source_sha256=HASH,
    )


def _write_source(path: Path, values: np.ndarray, *, dtype: str, nodata: float | int | None) -> None:
    height, width = values.shape
    profile = {
        "driver": "GTiff",
        "width": width,
        "height": height,
        "count": 1,
        "dtype": dtype,
        "crs": "EPSG:4326",
        "transform": from_origin(100.0, 50.0, 1.0, 1.0),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(values, 1)


def test_warp_samples_known_geographic_cell(tmp_path: Path) -> None:
    source = tmp_path / "world.tif"
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    _write_source(source, values, dtype="float32", nodata=np.nan)

    dest_path = tmp_path / "on_map.tif"
    warp_raster(
        source,
        dest_path,
        transform=_offset_transform(),
        width=4,
        height=2,
        resampling="nearest",
    )
    with rasterio.open(dest_path) as warped:
        assert warped.crs == EU5_MAP_CRS
        assert warped.transform == map_affine(2)
        data = warped.read(1)

    assert data[0, 0] == 0.0
    assert data[0, 2] == 2.0
    assert data[1, 1] == 5.0


def test_integer_raster_uses_nearest_and_preserves_codes(tmp_path: Path) -> None:
    source = tmp_path / "crops.tif"
    values = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    _write_source(source, values, dtype="uint16", nodata=0)
    dest_path = tmp_path / "crops_map.tif"
    warp_raster(
        source,
        dest_path,
        transform=_offset_transform(),
        width=2,
        height=2,
    )
    with rasterio.open(dest_path) as warped:
        assert warped.dtypes[0] == "uint16"
        np.testing.assert_array_equal(warped.read(1), values)


def test_basemap_and_qgis_project(tmp_path: Path) -> None:
    png = tmp_path / "locations.png"
    rgb = np.stack(
        [
            np.full((3, 4), 10, dtype=np.uint8),
            np.full((3, 4), 20, dtype=np.uint8),
            np.full((3, 4), 30, dtype=np.uint8),
        ]
    )
    profile = {
        "driver": "PNG",
        "width": 4,
        "height": 3,
        "count": 3,
        "dtype": "uint8",
    }
    with rasterio.open(png, "w", **profile) as dest:
        dest.write(rgb)

    tif = tmp_path / "locations.tif"
    write_basemap(png, tif, scale=0.5)
    with rasterio.open(tif) as basemap:
        assert basemap.width == 2
        assert basemap.height == 2
        assert basemap.crs == EU5_MAP_CRS
        assert basemap.transform == map_affine(2)

    layer = tmp_path / "layers" / "pfy.tif"
    layer.parent.mkdir()
    write_basemap(png, layer, scale=0.5)

    project = write_qgis_project(tmp_path, width=2, height=2, layer_paths=[layer])
    text = project.read_text(encoding="utf-8")
    assert "EU5 locations" in text
    assert "pfy" in text
    assert "./locations.tif" in text
    assert "./layers/pfy.tif" in text


def test_config_loads_vanilla_relative_locations(tmp_path: Path) -> None:
    vanilla = tmp_path / "game_root"
    png = vanilla / "game" / "in_game" / "map_data" / "locations.png"
    png.parent.mkdir(parents=True)
    png.write_bytes(b"not-a-real-png")
    config_path = tmp_path / "eu5_map.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"vanilla_root: {vanilla.as_posix()}",
                "locations_png: game/in_game/map_data/locations.png",
                "output_dir: out",
                "scale: 0.5",
                "transform:",
                f"  model: {CYLINDRICAL_MODEL_ID}",
                f"  calibration_source_sha256: {HASH}",
                "  lon_coefficients: [0, 1]",
                "  lat_coefficients: [0, -1, 0, 0]",
                "  x_mean: 0",
                "  y_mean: 0",
                "  x_scale: 1",
                "  y_scale: 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    config = Eu5MapConfig.load(config_path, tmp_path)
    assert config.locations_png == png
    assert config.scale == 0.5
    assert config.output_dir == tmp_path / "out"
    assert config.labeling_baseline.name == "locations_with_raw_material.parquet"
    assert DEFAULT_LABELING_BASELINE.endswith("locations_with_raw_material.parquet")


def test_config_loads_explicit_labeling_baseline(tmp_path: Path) -> None:
    vanilla = tmp_path / "game_root"
    png = vanilla / "game" / "in_game" / "map_data" / "locations.png"
    png.parent.mkdir(parents=True)
    png.write_bytes(b"not-a-real-png")
    baseline = tmp_path / "ownable.parquet"
    baseline.write_bytes(b"")
    config_path = tmp_path / "eu5_map.yaml"
    config_path.write_text(
        "\n".join(
            [
                f"vanilla_root: {vanilla.as_posix()}",
                "locations_png: game/in_game/map_data/locations.png",
                "labeling_baseline: ownable.parquet",
                "output_dir: out",
                "scale: 1.0",
                "transform:",
                f"  model: {CYLINDRICAL_MODEL_ID}",
                f"  calibration_source_sha256: {HASH}",
                "  lon_coefficients: [0, 1]",
                "  lat_coefficients: [0, -1, 0, 0]",
                "  x_mean: 0",
                "  y_mean: 0",
                "  x_scale: 1",
                "  y_scale: 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    config = Eu5MapConfig.load(config_path, tmp_path)
    assert config.labeling_baseline == baseline


def test_layer_output_path_uses_repo_relative_parts(tmp_path: Path) -> None:
    source = tmp_path / "data" / "output_data" / "HRLM" / "pfy_per_ha.tif"
    source.parent.mkdir(parents=True)
    source.write_text("x", encoding="utf-8")
    dest = layer_output_path(source, tmp_path / "eu5", root=tmp_path)
    assert dest == tmp_path / "eu5" / "layers" / "data__output_data__HRLM__pfy_per_ha.tif"


def test_map_size_scales(tmp_path: Path) -> None:
    png = tmp_path / "locations.png"
    profile = {
        "driver": "PNG",
        "width": 8,
        "height": 4,
        "count": 1,
        "dtype": "uint8",
    }
    with rasterio.open(png, "w", **profile) as dest:
        dest.write(np.zeros((1, 4, 8), dtype=np.uint8))
    assert map_size(png, 0.5) == (4, 2)


def test_location_ids_pack_rgb(tmp_path: Path) -> None:
    png = tmp_path / "locations.png"
    rgb = np.stack(
        [
            np.array([[255, 0], [255, 0]], dtype=np.uint8),
            np.array([[0, 255], [0, 255]], dtype=np.uint8),
            np.array([[0, 0], [0, 0]], dtype=np.uint8),
        ]
    )
    profile = {
        "driver": "PNG",
        "width": 2,
        "height": 2,
        "count": 3,
        "dtype": "uint8",
    }
    with rasterio.open(png, "w", **profile) as dest:
        dest.write(rgb)
    ids = location_ids(png)
    assert ids[0, 0] == 0xFF0000
    assert ids[0, 1] == 0x00FF00
    np.testing.assert_array_equal(ids[:, 0], [0xFF0000, 0xFF0000])


def test_zonal_mean_paints_each_location() -> None:
    ids = np.array([[1, 1], [2, 0]], dtype=np.uint32)
    values = np.array([[10.0, 30.0], [8.0, 99.0]], dtype=np.float32)
    out = zonal_mean(values, ids)
    np.testing.assert_allclose(out[0], [20.0, 20.0])
    np.testing.assert_allclose(out[1, 0], 8.0)
    assert np.isnan(out[1, 1])


def test_location_mean_from_georaster_averages_cells(tmp_path: Path) -> None:
    source = tmp_path / "yield.tif"
    values = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    _write_source(source, values, dtype="float32", nodata=np.nan)
    png = tmp_path / "locations.png"
    _write_rgb_png(png)
    painted = location_mean_from_georaster(
        source,
        location_ids(png),
        _offset_transform(),
        ownable_ids=np.array([RED, GREEN], dtype=np.uint32),
    )
    np.testing.assert_allclose(painted[:, 0], [20.0, 20.0])
    np.testing.assert_allclose(painted[:, 1], [30.0, 30.0])


def test_location_mean_from_georaster_sums_cells(tmp_path: Path) -> None:
    source = tmp_path / "people.tif"
    values = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    _write_source(source, values, dtype="float32", nodata=np.nan)
    png = tmp_path / "locations.png"
    _write_rgb_png(png)
    painted = location_mean_from_georaster(
        source,
        location_ids(png),
        _offset_transform(),
        ownable_ids=np.array([RED, GREEN], dtype=np.uint32),
        statistic="sum",
    )
    np.testing.assert_allclose(painted[:, 0], [40.0, 40.0])
    np.testing.assert_allclose(painted[:, 1], [60.0, 60.0])


def test_location_mean_fills_unsampled_ownable_with_zero(tmp_path: Path) -> None:
    source = tmp_path / "yield.tif"
    values = np.array([[10.0]], dtype=np.float32)
    _write_source(source, values, dtype="float32", nodata=np.nan)
    png = tmp_path / "locations.png"
    _write_rgb_png(png)
    painted = location_mean_from_georaster(
        source,
        location_ids(png),
        _offset_transform(),
        ownable_ids=np.array([RED, GREEN], dtype=np.uint32),
    )
    np.testing.assert_allclose(painted[:, 0], [10.0, 10.0])
    np.testing.assert_allclose(painted[:, 1], [0.0, 0.0])


def test_location_mean_ignores_colors_without_raw_material(tmp_path: Path) -> None:
    source = tmp_path / "yield.tif"
    values = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    _write_source(source, values, dtype="float32", nodata=np.nan)
    png = tmp_path / "locations.png"
    _write_rgb_png(png)
    painted = location_mean_from_georaster(
        source,
        location_ids(png),
        _offset_transform(),
        ownable_ids=np.array([RED], dtype=np.uint32),
    )
    np.testing.assert_allclose(painted[:, 0], [20.0, 20.0])
    assert np.all(np.isnan(painted[:, 1]))


def test_ownable_location_colors_skips_empty_raw_material(tmp_path: Path) -> None:
    path = tmp_path / "baseline.parquet"
    _write_baseline(
        path,
        hexes=("#ff0000", "#00ff00"),
        materials=("coffee", ""),
    )
    colors = ownable_location_colors(path)
    np.testing.assert_array_equal(colors, [RED])
    assert hex_to_rgb_int("#00ff00") == GREEN


def test_ownable_location_colors_reads_map_color_int(tmp_path: Path) -> None:
    path = tmp_path / "baseline.parquet"
    pl.DataFrame(
        {
            "location_tag": ["a", "b"],
            "map_color_int": [RED, GREEN],
            "raw_material": ["coffee", "wheat"],
        }
    ).write_parquet(path)
    colors = set(ownable_location_colors(path).tolist())
    assert colors == {RED, GREEN}
