from __future__ import annotations

import json
import math
from pathlib import Path

import polars as pl
import pytest

from popsm.efficiency import NormalizationAnchors
from popsm.location_exports import (
    CANONICAL_COLUMNS,
    FARMED_GOODS,
    GOOD_COLUMN,
    LOCATION_COLUMN,
    MODIFIER_PREVIEW_COLUMN,
    MISSING_COLUMN,
    NormalizationAnchor,
    SCORE_COLUMN,
    WIDE_SCORE_COLUMNS,
    build_location_exports,
    manifest_text,
    write_location_exports,
)


LOCATIONS = ("zanzibar", "acre")


def _canonical(*, reverse: bool = False) -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    for location_index, location in enumerate(LOCATIONS):
        for good_index, good in enumerate(FARMED_GOODS):
            raw_efficiency = 10.0 + good_index + location_index
            score = max(
                0.0,
                min(1.0, (math.log1p(raw_efficiency) - good_index) / 10.0),
            )
            rows.append(
                {
                    LOCATION_COLUMN: location,
                    GOOD_COLUMN: good,
                    "raw_efficiency": raw_efficiency,
                    SCORE_COLUMN: score,
                    "winner_component": f"{good}_component",
                    "winner_regime": "LRLM",
                    "suitable_fraction": min(1.0, score + 0.1),
                    "viable_fraction": min(1.0, score + 0.05),
                    "confidence": "medium",
                    MISSING_COLUMN: False,
                }
            )
    if reverse:
        rows.reverse()
    return pl.DataFrame(rows).select(CANONICAL_COLUMNS)


def _anchors() -> dict[str, NormalizationAnchor]:
    return {
        good: NormalizationAnchor(log_q05=float(index), log_q95=float(index + 10))
        for index, good in enumerate(FARMED_GOODS)
    }


def _audits(*, offset: float = 0.0, reverse: bool = False) -> pl.DataFrame:
    rows = [
        {
            LOCATION_COLUMN: location,
            GOOD_COLUMN: good,
            "hyde_cropland_1300": offset + good_index,
            "history_available_1337": good_index % 2 == 0,
        }
        for location in LOCATIONS
        for good_index, good in enumerate(FARMED_GOODS)
    ]
    if reverse:
        rows.reverse()
    return pl.DataFrame(rows)


def test_builds_exact_wide_and_separate_long_diagnostics() -> None:
    bundle = build_location_exports(
        _canonical(),
        pl.DataFrame({LOCATION_COLUMN: list(reversed(LOCATIONS))}),
        normalization_anchors=_anchors(),
        audits=_audits(),
        source_hashes={"gaez_yxx": "source-hash"},
        config_hashes={"trade_goods": "config-hash"},
    )

    assert bundle.wide.columns == [LOCATION_COLUMN, *WIDE_SCORE_COLUMNS]
    assert bundle.wide.shape == (len(LOCATIONS), 1 + len(FARMED_GOODS))
    assert bundle.wide.get_column(LOCATION_COLUMN).to_list() == sorted(LOCATIONS)
    assert bundle.wide.null_count().sum_horizontal().item() == 0
    assert bundle.diagnostics.shape[0] == len(LOCATIONS) * len(FARMED_GOODS)
    assert MODIFIER_PREVIEW_COLUMN in bundle.diagnostics.columns
    assert "hyde_cropland_1300" in bundle.diagnostics.columns
    assert "history_available_1337" in bundle.diagnostics.columns

    row = bundle.diagnostics.filter(
        (pl.col(LOCATION_COLUMN) == "zanzibar") & (pl.col(GOOD_COLUMN) == FARMED_GOODS[0])
    ).row(0, named=True)
    assert row[MODIFIER_PREVIEW_COLUMN] == pytest.approx(-0.3 + 0.6 * row[SCORE_COLUMN])
    assert bundle.manifest["location_count"] == len(LOCATIONS)
    assert bundle.manifest["record_count"] == len(LOCATIONS) * len(FARMED_GOODS)
    assert bundle.manifest["hashes"]["sources"] == {"gaez_yxx": "source-hash"}
    assert bundle.manifest["hashes"]["configs"] == {"trade_goods": "config-hash"}


def test_audit_values_cannot_change_canonical_scores_or_hash() -> None:
    common = {
        "canonical": _canonical(),
        "ownable_locations": LOCATIONS,
        "normalization_anchors": _anchors(),
    }
    low_audit = build_location_exports(**common, audits=_audits(offset=0.0))
    high_audit = build_location_exports(**common, audits=_audits(offset=1_000_000.0))

    assert low_audit.wide.equals(high_audit.wide)
    assert (
        low_audit.manifest["hashes"]["canonical_records_sha256"]
        == high_audit.manifest["hashes"]["canonical_records_sha256"]
    )
    assert (
        low_audit.manifest["hashes"]["wide_scores_sha256"]
        == high_audit.manifest["hashes"]["wide_scores_sha256"]
    )
    assert (
        low_audit.manifest["hashes"]["diagnostics_sha256"]
        != high_audit.manifest["hashes"]["diagnostics_sha256"]
    )


def test_manifest_is_deterministic_for_input_row_order() -> None:
    first = build_location_exports(
        _canonical(),
        LOCATIONS,
        normalization_anchors=_anchors(),
        audits=_audits(),
    )
    second = build_location_exports(
        _canonical(reverse=True),
        reversed(LOCATIONS),
        normalization_anchors=dict(reversed(list(_anchors().items()))),
        audits=_audits(reverse=True),
    )

    assert first.wide.equals(second.wide)
    assert first.diagnostics.equals(second.diagnostics)
    assert manifest_text(first.manifest) == manifest_text(second.manifest)
    assert "created_at" not in first.manifest


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda frame: pl.concat([frame, frame.head(1)]), "duplicate"),
        (lambda frame: frame.head(frame.height - 1), "every location/good pair"),
        (
            lambda frame: frame.with_columns(
                pl.when(pl.int_range(pl.len()) == 0)
                .then(pl.lit(None))
                .otherwise(pl.col(SCORE_COLUMN))
                .alias(SCORE_COLUMN)
            ),
            "null values",
        ),
        (
            lambda frame: frame.with_columns(
                pl.when(pl.int_range(pl.len()) == 0)
                .then(pl.lit(1.1))
                .otherwise(pl.col(SCORE_COLUMN))
                .alias(SCORE_COLUMN)
            ),
            "within 0..1",
        ),
        (
            lambda frame: frame.with_columns(
                pl.when(pl.int_range(pl.len()) == 0)
                .then(pl.lit(True))
                .otherwise(pl.col(MISSING_COLUMN))
                .alias(MISSING_COLUMN)
            ),
            "missing_flag=true",
        ),
    ],
)
def test_rejects_incomplete_or_invalid_canonical_scores(mutation, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_location_exports(
            mutation(_canonical()),
            LOCATIONS,
            normalization_anchors=_anchors(),
        )


def test_rejects_non_diagnostic_audit_columns() -> None:
    invalid = _audits().rename({"hyde_cropland_1300": "score_override"})
    with pytest.raises(ValueError, match="must start with"):
        build_location_exports(
            _canonical(),
            LOCATIONS,
            normalization_anchors=_anchors(),
            audits=invalid,
        )


def test_rejects_partial_audits_and_score_anchor_mismatch() -> None:
    with pytest.raises(ValueError, match="cover every"):
        build_location_exports(
            _canonical(),
            LOCATIONS,
            normalization_anchors=_anchors(),
            audits=_audits().head(_audits().height - 1),
        )

    corrupted = _canonical().with_columns(
        pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.col(SCORE_COLUMN) + 0.01)
        .otherwise(pl.col(SCORE_COLUMN))
        .alias(SCORE_COLUMN)
    )
    with pytest.raises(ValueError, match="does not match"):
        build_location_exports(
            corrupted,
            LOCATIONS,
            normalization_anchors=_anchors(),
        )


def test_requires_frozen_anchors_for_all_goods() -> None:
    anchors = _anchors()
    anchors.pop("wine")
    with pytest.raises(ValueError, match="exactly the 25"):
        build_location_exports(
            _canonical(),
            LOCATIONS,
            normalization_anchors=anchors,
        )


def test_accepts_core_log_space_normalization_anchors() -> None:
    anchors = {
        good: NormalizationAnchors(good, float(index), float(index + 10))
        for index, good in enumerate(FARMED_GOODS)
    }
    bundle = build_location_exports(
        _canonical(),
        LOCATIONS,
        normalization_anchors=anchors,
    )
    assert bundle.manifest["normalization"]["anchors"]["chili"] == {
        "log_q05": 0.0,
        "log_q95": 10.0,
    }


def test_writes_csv_parquet_and_sorted_manifest(tmp_path: Path) -> None:
    bundle = build_location_exports(
        _canonical(),
        LOCATIONS,
        normalization_anchors=_anchors(),
        audits=_audits(),
    )
    written = write_location_exports(bundle, tmp_path)

    assert pl.read_csv(written.wide_csv).columns == [LOCATION_COLUMN, *WIDE_SCORE_COLUMNS]
    assert pl.read_parquet(written.wide_parquet).equals(bundle.wide)
    assert pl.read_parquet(written.diagnostics_parquet).equals(bundle.diagnostics)
    manifest = json.loads(written.manifest_json.read_text(encoding="utf-8"))
    assert manifest == written.manifest
    assert set(manifest["artifacts"]) == {
        written.wide_csv.name,
        written.wide_parquet.name,
        written.diagnostics_csv.name,
        written.diagnostics_parquet.name,
    }
    for artifact in manifest["artifacts"].values():
        assert artifact["bytes"] > 0
        assert len(artifact["sha256"]) == 64
    text = written.manifest_json.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert list(json.loads(text)) == sorted(json.loads(text))
