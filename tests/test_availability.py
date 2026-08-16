from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from popsm.availability import (
    REGION_ID_BY_KEY,
    Availability,
    CropAvailability,
    apply_availability,
    load_availability,
    parse_crop_entry,
    region_key_for_feature,
)
from popsm.pfy import CropSpec, PfyConfig, run, update_running_max, yield_to_kcal_ha


def _crop(
    code: str,
    allowed: list[str],
    *,
    existed: bool = True,
) -> CropAvailability:
    return CropAvailability(
        code=code,
        name=code,
        scientific_name=code,
        existed_in_1337=existed,
        allowed_regions=tuple(allowed),
        notes="test",
        sources=("test source",),
    )


def test_region_key_for_feature_splits_south_america() -> None:
    assert region_key_for_feature({"ISO_A3": "PER", "SUBREGION": "South America"}) == "andes"
    assert region_key_for_feature({"ISO_A3": "BRA", "SUBREGION": "South America"}) == "tropical_south_america"
    assert region_key_for_feature({"ISO_A3": "ARG", "SUBREGION": "South America"}) == "southern_cone"
    assert region_key_for_feature({"SUBREGION": "Western Europe"}) == "europe"
    assert region_key_for_feature({"SUBREGION": "Central America"}) == "mesoamerica"


def test_apply_availability_nans_disallowed_cells() -> None:
    yields = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    mask = np.array([[True, False], [False, True]])
    out = apply_availability(yields, mask)
    assert out[0, 0] == 10.0
    assert np.isnan(out[0, 1])
    assert np.isnan(out[1, 0])
    assert out[1, 1] == 40.0
    assert yields[0, 1] == 20.0


def test_mask_for_empty_allow_list_is_all_false() -> None:
    availability = Availability(
        year=1337,
        directory=Path("."),
        regions_path=Path("regions.tif"),
        id_to_key={1: "europe"},
        crops={"TRI": _crop("TRI", [], existed=False)},
    )
    region_ids = np.array([[1, 1], [13, 0]], dtype=np.uint8)
    mask = availability.mask_for("TRI", region_ids)
    assert not mask.any()


def test_mask_for_allows_listed_region_ids() -> None:
    availability = Availability(
        year=1337,
        directory=Path("."),
        regions_path=Path("regions.tif"),
        id_to_key={1: "europe", 13: "north_america"},
        crops={"WHE": _crop("WHE", ["europe"])},
    )
    region_ids = np.array([[1, 13], [0, 1]], dtype=np.uint8)
    mask = availability.mask_for("WHE", region_ids)
    np.testing.assert_array_equal(mask, [[True, False], [False, True]])


def test_unknown_crop_code_exits() -> None:
    availability = Availability(
        year=1337,
        directory=Path("."),
        regions_path=Path("regions.tif"),
        id_to_key={1: "europe"},
        crops={"WHE": _crop("WHE", ["europe"])},
    )
    with pytest.raises(SystemExit, match="RCW"):
        availability.crop("RCW")


def test_parse_crop_rejects_unknown_region(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="atlantis"):
        parse_crop_entry(
            tmp_path / "crops.yaml",
            "WHE",
            {"allowed_regions": ["atlantis"], "sources": ["x"]},
        )


def test_parse_crop_rejects_existed_false_with_regions(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="existed_in_1337"):
        parse_crop_entry(
            tmp_path / "crops.yaml",
            "TRI",
            {
                "existed_in_1337": False,
                "allowed_regions": ["europe"],
                "sources": ["x"],
            },
        )


def test_load_availability_requires_every_included_crop(tmp_path: Path) -> None:
    (tmp_path / "regions.yaml").write_text(
        Path("config/availability/regions.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tmp_path / "regions.tif").write_bytes(b"not-a-real-tif")
    (tmp_path / "crops.yaml").write_text(
        "\n".join(
            [
                "year: 1337",
                "crops:",
                "  WHE:",
                "    name: Wheat",
                "    existed_in_1337: true",
                "    allowed_regions: [europe]",
                "    notes: test",
                "    sources: ['src']",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="MZE"):
        load_availability(tmp_path, required_codes=["WHE", "MZE"])


def _write_tif(path: Path, values: np.ndarray, *, dtype: str = "float32") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": values.shape[1],
        "height": values.shape[0],
        "count": 1,
        "dtype": dtype,
        "crs": "EPSG:4326",
        "transform": from_origin(0.0, 2.0, 1.0, 1.0),
        "nodata": 0 if dtype == "uint8" else np.nan,
        "compress": "lzw",
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(values, 1)
    return path


def test_rice_cannot_win_in_americas_cell(tmp_path: Path) -> None:
    ycx = tmp_path / "DATA" / "GAEZ-V5" / "MAPSET" / "RES05-YCX"
    # Two cells: Europe then North America. Rice yield is huge everywhere;
    # maize yield is smaller. After the 1337 mask, maize must win the Americas cell.
    _write_tif(
        ycx / "GAEZ-V5.RES05-YCX.HP0120.AGERA5.HIST.RCW.HILM.tif",
        np.array([[5000.0, 5000.0]], dtype=np.float32),
    )
    _write_tif(
        ycx / "GAEZ-V5.RES05-YCX.HP0120.AGERA5.HIST.MZE.HILM.tif",
        np.array([[1000.0, 1000.0]], dtype=np.float32),
    )
    cropland = _write_tif(tmp_path / "lc02.tif", np.array([[1.0, 1.0]], dtype=np.float32))
    regions = _write_tif(
        tmp_path / "availability" / "regions.tif",
        np.array([[REGION_ID_BY_KEY["europe"], REGION_ID_BY_KEY["north_america"]]], dtype=np.uint8),
        dtype="uint8",
    )
    regions_yaml = Path("config/availability/regions.yaml").read_text(encoding="utf-8")
    (tmp_path / "availability" / "regions.yaml").write_text(regions_yaml, encoding="utf-8")
    (tmp_path / "availability" / "crops.yaml").write_text(
        "\n".join(
            [
                "year: 1337",
                "crops:",
                "  RCW:",
                "    name: Wetland rice",
                "    existed_in_1337: true",
                "    allowed_regions: [europe]",
                "    notes: test Old World rice",
                "    sources: ['test']",
                "  MZE:",
                "    name: Maize",
                "    existed_in_1337: true",
                "    allowed_regions: [north_america]",
                "    notes: test New World maize",
                "    sources: ['test']",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    availability = load_availability(tmp_path / "availability", required_codes=["RCW", "MZE"])
    config = PfyConfig(
        gaez_root=tmp_path,
        output_dir=tmp_path / "out",
        crops_path=tmp_path / "crops.yaml",
        time_period="HP0120",
        climate_model="AGERA5",
        scenario="HIST",
        water_management=("HILM",),
        fallback_water_management=None,
        kcal_per_person_per_day=2000,
        min_cropland_share=0,
        cropland_raster=cropland,
        crops=[
            CropSpec("RCW", "Wetland rice", 413, True, 1),
            CropSpec("MZE", "Maize", 407, True, 2),
        ],
        availability=availability,
    )
    run(config, dry_run=False)
    with rasterio.open(tmp_path / "out" / "argmax_crop_HILM.tif") as src:
        argmax = src.read(1)
    np.testing.assert_array_equal(argmax, [[1, 2]])


def test_globally_absent_crop_never_wins() -> None:
    max_kcal = np.full((1, 1), np.nan, dtype=np.float32)
    argmax = np.zeros((1, 1), dtype=np.uint16)
    availability = Availability(
        year=1337,
        directory=Path("."),
        regions_path=Path("regions.tif"),
        id_to_key={1: "europe"},
        crops={"TRI": _crop("TRI", [], existed=False)},
    )
    region_ids = np.array([[1]], dtype=np.uint8)
    masked = availability.apply(np.array([[9000.0]], dtype=np.float32), "TRI", region_ids)
    kcal = yield_to_kcal_ha(masked, 404)
    update_running_max(max_kcal, argmax, kcal, crop_id=9)
    assert np.isnan(max_kcal[0, 0])
    assert argmax[0, 0] == 0


def test_availability_null_leaves_yields_unmasked() -> None:
    wheat = yield_to_kcal_ha(np.array([[1000.0, 1000.0]], dtype=np.float32), 377)
    maize = yield_to_kcal_ha(np.array([[2000.0, 2000.0]], dtype=np.float32), 407)
    max_kcal = np.full((1, 2), np.nan, dtype=np.float32)
    argmax = np.zeros((1, 2), dtype=np.uint16)
    update_running_max(max_kcal, argmax, wheat, crop_id=1)
    update_running_max(max_kcal, argmax, maize, crop_id=2)
    np.testing.assert_array_equal(argmax, [[2, 2]])


def test_repo_availability_covers_included_crops_and_columbian_exchange() -> None:
    from popsm.gaez import repo_root
    from popsm.pfy import load_crops

    availability = load_availability(
        repo_root() / "config" / "availability",
        required_codes=[
            crop.code
            for crop in load_crops(repo_root() / "config" / "crops.yaml")
            if crop.include and crop.kcal_per_100g > 0
        ],
    )
    americas = {
        "north_america",
        "mesoamerica",
        "caribbean",
        "andes",
        "tropical_south_america",
        "southern_cone",
    }
    new_world = {"MZE", "MZS", "WPO", "SPO", "CSV", "TANN", "PHB", "SFL", "GRD", "TOM"}
    assert availability.crops["TRI"].allowed_regions == ()
    assert availability.crops["SUB"].allowed_regions == ()
    assert not availability.crops["TRI"].existed_in_1337
    assert not availability.crops["SUB"].existed_in_1337
    for code, crop in availability.crops.items():
        allowed = set(crop.allowed_regions)
        if code in new_world:
            extra = allowed - americas
            if code == "SPO":
                extra -= {"oceania"}
            assert not extra, f"{code} leaked into Old World: {extra}"
        else:
            leaked = allowed & americas
            assert not leaked, f"{code} leaked into Americas: {leaked}"
        assert "RCW" not in code or "north_america" not in allowed
    assert "north_america" not in availability.crops["RCW"].allowed_regions
    assert "europe" not in availability.crops["MZE"].allowed_regions
