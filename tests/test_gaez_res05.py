from __future__ import annotations

from pathlib import Path

from popsm.gaez import discover_res05_rasters


def test_discover_res05_rasters_is_variable_agnostic(tmp_path: Path) -> None:
    folder = tmp_path / "DATA" / "GAEZ-V5" / "MAPSET" / "RES05-YXX"
    folder.mkdir(parents=True)
    expected = folder / "GAEZ-V5.RES05-YXX.HP0120.AGERA5.HIST.WHE.LRLM.tif"
    expected.touch()
    (folder / "GAEZ-V5.RES05-YXX.HP0120.AGERA5.HIST.WHE.LRLM.json").touch()

    index = discover_res05_rasters(tmp_path, "YXX")
    assert index[
        ("HP0120", "AGERA5", "HIST", "WHE", "LRLM")
    ] == expected
    assert discover_res05_rasters(tmp_path, "RES05-SX3") == {}


def test_discover_res05_rasters_rejects_empty_variable(tmp_path: Path) -> None:
    try:
        discover_res05_rasters(tmp_path, "")
    except ValueError as exc:
        assert "must not be empty" in str(exc)
    else:
        raise AssertionError("empty variable should fail")
