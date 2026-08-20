from __future__ import annotations

from pathlib import Path

import polars as pl

from popsm.eu5_map import reference_location_frame


def test_canonical_location_reference_is_independent_of_current_rgo(
    tmp_path: Path,
) -> None:
    path = tmp_path / "locations.parquet"
    common = {
        "location_tag": ["a", "b"],
        "map_color_int": [0xFF0000, 0x00FF00],
    }
    pl.DataFrame({**common, "raw_material": ["coffee", "wheat"]}).write_parquet(
        path
    )
    first = reference_location_frame(path).select("location_tag", "color_id")

    # Removing the current-RGO field altogether must not alter the canonical
    # population of scored locations or their map identity.
    pl.DataFrame(common).write_parquet(path)
    second = reference_location_frame(path).select("location_tag", "color_id")
    assert first.sort("location_tag").equals(second.sort("location_tag"))
