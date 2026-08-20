"""Validated, reproducible location-table exports for farmed-good scores.

The functions in this module deliberately accept canonical model results and
historical/HYDE audit values as separate frames.  Audit fields are attached
only after the canonical wide score table has been built, so they cannot
participate in score calculation through this API.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import polars as pl


FARMED_GOODS: tuple[str, ...] = (
    "chili",
    "cloves",
    "cocoa",
    "coffee",
    "cotton",
    "dyes",
    "fiber_crops",
    "fruit",
    "incense",
    "legumes",
    "lumber",
    "maize",
    "medicaments",
    "millet",
    "olives",
    "pepper",
    "potato",
    "rice",
    "saffron",
    "silk",
    "sugar",
    "tea",
    "tobacco",
    "wheat",
    "wine",
)

LOCATION_COLUMN = "location_tag"
GOOD_COLUMN = "eu5_good"
RAW_EFFICIENCY_COLUMN = "raw_efficiency"
SCORE_COLUMN = "score_0_1"
WINNER_COMPONENT_COLUMN = "winner_component"
WINNER_REGIME_COLUMN = "winner_regime"
SUITABLE_FRACTION_COLUMN = "suitable_fraction"
VIABLE_FRACTION_COLUMN = "viable_fraction"
CONFIDENCE_COLUMN = "confidence"
MISSING_COLUMN = "missing_flag"
MODIFIER_PREVIEW_COLUMN = "modifier_preview"

CANONICAL_COLUMNS: tuple[str, ...] = (
    LOCATION_COLUMN,
    GOOD_COLUMN,
    RAW_EFFICIENCY_COLUMN,
    SCORE_COLUMN,
    WINNER_COMPONENT_COLUMN,
    WINNER_REGIME_COLUMN,
    SUITABLE_FRACTION_COLUMN,
    VIABLE_FRACTION_COLUMN,
    CONFIDENCE_COLUMN,
    MISSING_COLUMN,
)

AUDIT_PREFIXES: tuple[str, ...] = ("audit_", "hyde_", "history_")


def score_column(good: str) -> str:
    """Return the stable wide-table column name for an EU5 farmed good."""

    if good not in FARMED_GOODS:
        raise ValueError(f"unknown farmed good: {good!r}")
    return f"{good}_score_0_1"


WIDE_SCORE_COLUMNS: tuple[str, ...] = tuple(score_column(good) for good in FARMED_GOODS)


@dataclass(frozen=True)
class NormalizationAnchor:
    """Frozen log1p-space anchors used to create a good's normalized score."""

    log_q05: float
    log_q95: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.log_q05) or not math.isfinite(self.log_q95):
            raise ValueError("normalization anchors must be finite")
        if self.log_q95 <= self.log_q05:
            raise ValueError("normalization log_q95 must be greater than log_q05")

    def as_dict(self) -> dict[str, float]:
        return {
            "log_q05": float(self.log_q05),
            "log_q95": float(self.log_q95),
        }


@dataclass(frozen=True)
class ModifierPreview:
    """Optional display-only affine transform of the canonical 0..1 score."""

    minimum: float = -0.3
    maximum: float = 0.3

    def __post_init__(self) -> None:
        if not math.isfinite(self.minimum) or not math.isfinite(self.maximum):
            raise ValueError("modifier preview bounds must be finite")
        if self.maximum <= self.minimum:
            raise ValueError("modifier preview maximum must exceed minimum")

    @property
    def slope(self) -> float:
        return self.maximum - self.minimum

    def as_dict(self) -> dict[str, float | str]:
        return {
            "formula": "minimum + (maximum - minimum) * score_0_1",
            "minimum": float(self.minimum),
            "maximum": float(self.maximum),
        }


@dataclass(frozen=True)
class LocationExportBundle:
    """In-memory validated exports and their reproducibility manifest."""

    wide: pl.DataFrame
    diagnostics: pl.DataFrame
    manifest: dict[str, Any]


@dataclass(frozen=True)
class WrittenLocationExports:
    """Paths and final manifest produced by :func:`write_location_exports`."""

    wide_csv: Path
    wide_parquet: Path
    diagnostics_csv: Path
    diagnostics_parquet: Path
    manifest_json: Path
    manifest: dict[str, Any]


def _required_columns(frame: pl.DataFrame, required: Iterable[str], *, label: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {', '.join(missing)}")


def _duplicate_keys(frame: pl.DataFrame, keys: list[str]) -> list[dict[str, Any]]:
    return (
        frame.group_by(keys)
        .len()
        .filter(pl.col("len") > 1)
        .select(keys)
        .head(5)
        .to_dicts()
    )


def _normalize_locations(
    ownable_locations: pl.DataFrame | pl.Series | Iterable[str],
) -> pl.DataFrame:
    if isinstance(ownable_locations, pl.DataFrame):
        _required_columns(ownable_locations, [LOCATION_COLUMN], label="ownable locations")
        locations = ownable_locations.select(LOCATION_COLUMN)
    elif isinstance(ownable_locations, pl.Series):
        locations = pl.DataFrame({LOCATION_COLUMN: ownable_locations})
    else:
        locations = pl.DataFrame({LOCATION_COLUMN: list(ownable_locations)})

    if locations.is_empty():
        raise ValueError("ownable locations must not be empty")
    locations = locations.with_columns(pl.col(LOCATION_COLUMN).cast(pl.Utf8, strict=True))
    if locations.get_column(LOCATION_COLUMN).null_count():
        raise ValueError("ownable locations contain null location_tag values")
    duplicates = _duplicate_keys(locations, [LOCATION_COLUMN])
    if duplicates:
        raise ValueError(f"ownable locations contain duplicates: {duplicates}")
    return locations.sort(LOCATION_COLUMN)


def _non_finite_count(frame: pl.DataFrame, column: str) -> int:
    return frame.filter(~pl.col(column).is_finite()).height


def _validate_canonical(
    canonical: pl.DataFrame,
    locations: pl.DataFrame,
) -> pl.DataFrame:
    _required_columns(canonical, CANONICAL_COLUMNS, label="canonical scores")
    selected = canonical.select(CANONICAL_COLUMNS).with_columns(
        pl.col(LOCATION_COLUMN).cast(pl.Utf8, strict=True),
        pl.col(GOOD_COLUMN).cast(pl.Utf8, strict=True),
        pl.col(RAW_EFFICIENCY_COLUMN).cast(pl.Float64, strict=True),
        pl.col(SCORE_COLUMN).cast(pl.Float64, strict=True),
        pl.col(WINNER_COMPONENT_COLUMN).cast(pl.Utf8, strict=True),
        pl.col(WINNER_REGIME_COLUMN).cast(pl.Utf8, strict=True),
        pl.col(SUITABLE_FRACTION_COLUMN).cast(pl.Float64, strict=True),
        pl.col(VIABLE_FRACTION_COLUMN).cast(pl.Float64, strict=True),
        pl.col(MISSING_COLUMN).cast(pl.Boolean, strict=True),
    )
    duplicates = _duplicate_keys(selected, [LOCATION_COLUMN, GOOD_COLUMN])
    if duplicates:
        raise ValueError(f"canonical scores contain duplicate location/good rows: {duplicates}")

    actual_goods = set(selected.get_column(GOOD_COLUMN).drop_nulls().to_list())
    expected_goods = set(FARMED_GOODS)
    missing_goods = sorted(expected_goods - actual_goods)
    unexpected_goods = sorted(actual_goods - expected_goods)
    if missing_goods or unexpected_goods:
        details: list[str] = []
        if missing_goods:
            details.append(f"missing goods: {', '.join(missing_goods)}")
        if unexpected_goods:
            details.append(f"unexpected goods: {', '.join(unexpected_goods)}")
        raise ValueError("canonical goods mismatch (" + "; ".join(details) + ")")

    canonical_locations = selected.select(LOCATION_COLUMN).unique()
    missing_locations = locations.join(canonical_locations, on=LOCATION_COLUMN, how="anti")
    extra_locations = canonical_locations.join(locations, on=LOCATION_COLUMN, how="anti")
    if missing_locations.height or extra_locations.height:
        raise ValueError(
            "canonical location set does not exactly match ownable locations "
            f"(missing={missing_locations.height}, extra={extra_locations.height})"
        )

    expected_rows = locations.height * len(FARMED_GOODS)
    if selected.height != expected_rows:
        expected = locations.join(
            pl.DataFrame({GOOD_COLUMN: list(FARMED_GOODS)}),
            how="cross",
        )
        missing_pairs = expected.join(
            selected.select(LOCATION_COLUMN, GOOD_COLUMN),
            on=[LOCATION_COLUMN, GOOD_COLUMN],
            how="anti",
        )
        raise ValueError(
            f"canonical scores need one row for every location/good pair; "
            f"expected {expected_rows}, got {selected.height}, "
            f"missing examples={missing_pairs.head(5).to_dicts()}"
        )

    null_columns = [
        name for name in CANONICAL_COLUMNS if selected.get_column(name).null_count()
    ]
    if null_columns:
        raise ValueError(f"canonical scores contain null values in: {', '.join(null_columns)}")

    finite_columns = (
        RAW_EFFICIENCY_COLUMN,
        SCORE_COLUMN,
        SUITABLE_FRACTION_COLUMN,
        VIABLE_FRACTION_COLUMN,
    )
    bad_finite = [name for name in finite_columns if _non_finite_count(selected, name)]
    if bad_finite:
        raise ValueError(f"canonical scores contain non-finite values in: {', '.join(bad_finite)}")
    if selected.filter(pl.col(RAW_EFFICIENCY_COLUMN) < 0).height:
        raise ValueError("raw_efficiency must be non-negative")
    for name in (SCORE_COLUMN, SUITABLE_FRACTION_COLUMN, VIABLE_FRACTION_COLUMN):
        if selected.filter((pl.col(name) < 0.0) | (pl.col(name) > 1.0)).height:
            raise ValueError(f"{name} must be within 0..1")
    if selected.filter(pl.col(MISSING_COLUMN)).height:
        raise ValueError(
            "canonical scores contain missing_flag=true; required data must not be converted to a score"
        )

    return selected.sort(LOCATION_COLUMN, GOOD_COLUMN)


def _validate_anchors(
    anchors: Mapping[str, Any],
) -> dict[str, NormalizationAnchor]:
    actual = set(anchors)
    expected = set(FARMED_GOODS)
    if actual != expected:
        raise ValueError(
            "normalization anchors must cover exactly the 25 farmed goods "
            f"(missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)})"
        )
    normalized: dict[str, NormalizationAnchor] = {}
    for good in FARMED_GOODS:
        value = anchors[good]
        if isinstance(value, NormalizationAnchor):
            normalized[good] = value
        elif hasattr(value, "log_q05") and hasattr(value, "log_q95"):
            anchor_good = getattr(value, "good", good)
            if str(anchor_good) != good:
                raise ValueError(
                    f"normalization anchor key {good!r} does not match anchor good {anchor_good!r}"
                )
            try:
                normalized[good] = NormalizationAnchor(
                    log_q05=float(getattr(value, "log_q05")),
                    log_q95=float(getattr(value, "log_q95")),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid normalization anchor for {good}") from exc
        else:
            try:
                normalized[good] = NormalizationAnchor(
                    log_q05=float(value["log_q05"]),  # type: ignore[index]
                    log_q95=float(value["log_q95"]),  # type: ignore[index]
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid normalization anchor for {good}") from exc
    return normalized


def _validate_score_normalization(
    canonical: pl.DataFrame,
    anchors: Mapping[str, NormalizationAnchor],
) -> None:
    for good in FARMED_GOODS:
        rows = canonical.filter(pl.col(GOOD_COLUMN) == good)
        anchor = anchors[good]
        raw = rows.get_column(RAW_EFFICIENCY_COLUMN).to_numpy()
        actual = rows.get_column(SCORE_COLUMN).to_numpy()
        expected = (
            (pl.Series(raw).log1p().to_numpy() - anchor.log_q05)
            / (anchor.log_q95 - anchor.log_q05)
        ).clip(0.0, 1.0)
        if not bool((abs(actual - expected) <= 1e-12).all()):
            raise ValueError(
                f"{good}: score_0_1 does not match raw_efficiency and frozen anchors"
            )


def _build_wide(canonical: pl.DataFrame) -> pl.DataFrame:
    scores = canonical.select(LOCATION_COLUMN, GOOD_COLUMN, SCORE_COLUMN).with_columns(
        pl.col(GOOD_COLUMN).map_elements(score_column, return_dtype=pl.Utf8).alias("score_column")
    )
    wide = scores.pivot(
        on="score_column",
        index=LOCATION_COLUMN,
        values=SCORE_COLUMN,
        aggregate_function=None,
        maintain_order=False,
        sort_columns=False,
    ).select(LOCATION_COLUMN, *WIDE_SCORE_COLUMNS)
    return wide.sort(LOCATION_COLUMN)


def _validate_audits(audits: pl.DataFrame, canonical: pl.DataFrame) -> pl.DataFrame:
    keys = [LOCATION_COLUMN, GOOD_COLUMN]
    _required_columns(audits, keys, label="audit diagnostics")
    audit_columns = [name for name in audits.columns if name not in keys]
    invalid = sorted(
        name for name in audit_columns if not name.startswith(AUDIT_PREFIXES)
    )
    if invalid:
        raise ValueError(
            "audit diagnostic columns must start with audit_, hyde_, or history_: "
            + ", ".join(invalid)
        )
    if not audit_columns:
        raise ValueError("audit diagnostics contain no audit fields")
    normalized = audits.select(*keys, *audit_columns).with_columns(
        pl.col(LOCATION_COLUMN).cast(pl.Utf8, strict=True),
        pl.col(GOOD_COLUMN).cast(pl.Utf8, strict=True),
    )
    duplicates = _duplicate_keys(normalized, keys)
    if duplicates:
        raise ValueError(f"audit diagnostics contain duplicate location/good rows: {duplicates}")
    extras = normalized.select(keys).join(canonical.select(keys), on=keys, how="anti")
    if extras.height:
        raise ValueError(f"audit diagnostics contain unknown rows: {extras.head(5).to_dicts()}")
    missing = canonical.select(keys).join(normalized.select(keys), on=keys, how="anti")
    if missing.height:
        raise ValueError(
            "audit diagnostics must cover every canonical location/good pair; "
            f"missing examples={missing.head(5).to_dicts()}"
        )
    null_columns = [
        name for name in audit_columns if normalized.get_column(name).null_count()
    ]
    if null_columns:
        raise ValueError(
            "audit diagnostics contain unexplained nulls in: "
            + ", ".join(null_columns)
        )
    return normalized.sort(*keys)


def _json_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    return str(value)


def _frame_hash(frame: pl.DataFrame, *, sort_by: Iterable[str]) -> str:
    columns = list(frame.columns)
    ordered = frame.sort(list(sort_by)).select(columns)
    rows = [[_json_scalar(value) for value in row] for row in ordered.iter_rows()]
    payload = json.dumps(
        {"columns": columns, "rows": rows},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def _quantile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot calculate a quantile of no values")
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _distribution(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "zero_count": sum(value == 0.0 for value in ordered),
        "one_count": sum(value == 1.0 for value in ordered),
        "minimum": ordered[0],
        "q05": _quantile(ordered, 0.05),
        "q25": _quantile(ordered, 0.25),
        "median": _quantile(ordered, 0.50),
        "mean": math.fsum(ordered) / len(ordered),
        "q75": _quantile(ordered, 0.75),
        "q95": _quantile(ordered, 0.95),
        "maximum": ordered[-1],
    }


def _sorted_mapping(values: Mapping[str, str] | None) -> dict[str, str]:
    if values is None:
        return {}
    return {str(key): str(values[key]) for key in sorted(values)}


def build_location_exports(
    canonical: pl.DataFrame,
    ownable_locations: pl.DataFrame | pl.Series | Iterable[str],
    *,
    normalization_anchors: Mapping[str, Any],
    audits: pl.DataFrame | None = None,
    modifier_preview: ModifierPreview | None = ModifierPreview(),
    source_hashes: Mapping[str, str] | None = None,
    config_hashes: Mapping[str, str] | None = None,
) -> LocationExportBundle:
    """Validate canonical results and build wide, diagnostic and manifest outputs.

    ``audits`` is intentionally a separate parameter.  Its non-key columns
    must be explicitly diagnostic (``audit_*``, ``hyde_*`` or ``history_*``),
    and it is joined only after the canonical score table and preview have been
    constructed.
    """

    locations = _normalize_locations(ownable_locations)
    anchors = _validate_anchors(normalization_anchors)
    canonical_valid = _validate_canonical(canonical, locations)
    _validate_score_normalization(canonical_valid, anchors)
    wide = _build_wide(canonical_valid)

    diagnostics = canonical_valid
    if modifier_preview is not None:
        diagnostics = diagnostics.with_columns(
            (
                pl.lit(modifier_preview.minimum)
                + pl.col(SCORE_COLUMN) * modifier_preview.slope
            ).alias(MODIFIER_PREVIEW_COLUMN)
        )
    audit_columns: list[str] = []
    if audits is not None:
        audit_valid = _validate_audits(audits, canonical_valid)
        audit_columns = [
            name for name in audit_valid.columns if name not in (LOCATION_COLUMN, GOOD_COLUMN)
        ]
        diagnostics = diagnostics.join(
            audit_valid,
            on=[LOCATION_COLUMN, GOOD_COLUMN],
            how="left",
            validate="1:1",
        )
    diagnostics = diagnostics.sort(LOCATION_COLUMN, GOOD_COLUMN)

    distributions: dict[str, dict[str, float | int]] = {}
    coverage: dict[str, dict[str, float | int]] = {}
    for good in FARMED_GOODS:
        rows = canonical_valid.filter(pl.col(GOOD_COLUMN) == good)
        scores = rows.get_column(SCORE_COLUMN).to_list()
        distributions[good] = _distribution(scores)
        coverage[good] = {
            "expected_locations": locations.height,
            "exported_locations": rows.height,
            "missing_count": int(rows.get_column(MISSING_COLUMN).sum()),
            "positive_score_count": rows.filter(pl.col(SCORE_COLUMN) > 0.0).height,
            "viable_location_count": rows.filter(pl.col(VIABLE_FRACTION_COLUMN) > 0.0).height,
            "mean_suitable_fraction": float(
                rows.get_column(SUITABLE_FRACTION_COLUMN).mean()
            ),
            "mean_viable_fraction": float(rows.get_column(VIABLE_FRACTION_COLUMN).mean()),
        }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "canonical_metric": "labor_output_efficiency",
        "canonical_independence": {
            "excluded_inputs": [
                "hyde",
                "historical_availability",
                "current_cropland",
                "current_rgo",
                "native_range",
                "price",
            ],
            "enforcement": (
                "Audit fields are accepted only through the separately prefixed "
                "post-score join and cannot enter canonical records."
            ),
        },
        "location_column": LOCATION_COLUMN,
        "location_count": locations.height,
        "record_count": canonical_valid.height,
        "goods": list(FARMED_GOODS),
        "score_columns": list(WIDE_SCORE_COLUMNS),
        "score_bounds": {"minimum": 0.0, "maximum": 1.0},
        "normalization": {
            "method": (
                "clip((log1p(raw_efficiency)-log_q05)/"
                "(log_q95-log_q05), 0, 1)"
            ),
            "anchor_space": "log1p_raw_efficiency",
            "anchors": {good: anchors[good].as_dict() for good in FARMED_GOODS},
        },
        "modifier_preview": modifier_preview.as_dict() if modifier_preview else None,
        "diagnostic_audit_columns": audit_columns,
        "coverage": coverage,
        "distributions": distributions,
        "hashes": {
            "canonical_records_sha256": _frame_hash(
                canonical_valid,
                sort_by=[LOCATION_COLUMN, GOOD_COLUMN],
            ),
            "wide_scores_sha256": _frame_hash(wide, sort_by=[LOCATION_COLUMN]),
            "diagnostics_sha256": _frame_hash(
                diagnostics,
                sort_by=[LOCATION_COLUMN, GOOD_COLUMN],
            ),
            "sources": _sorted_mapping(source_hashes),
            "configs": _sorted_mapping(config_hashes),
        },
    }
    return LocationExportBundle(wide=wide, diagnostics=diagnostics, manifest=manifest)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_text(manifest: Mapping[str, Any]) -> str:
    """Serialize a manifest deterministically with sorted JSON keys."""

    return json.dumps(
        manifest,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def write_location_exports(
    bundle: LocationExportBundle,
    output_dir: Path,
    *,
    stem: str = "farmed_good_locations",
) -> WrittenLocationExports:
    """Write validated wide/long CSV and Parquet artifacts plus a manifest."""

    if not stem or Path(stem).name != stem:
        raise ValueError("export stem must be a non-empty file-name component")
    expected_wide = [LOCATION_COLUMN, *WIDE_SCORE_COLUMNS]
    if bundle.wide.columns != expected_wide:
        raise ValueError("wide export does not have the required location plus 25 score columns")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wide_csv = output_dir / f"{stem}_scores.csv"
    wide_parquet = output_dir / f"{stem}_scores.parquet"
    diagnostics_csv = output_dir / f"{stem}_diagnostics.csv"
    diagnostics_parquet = output_dir / f"{stem}_diagnostics.parquet"
    manifest_json = output_dir / f"{stem}_manifest.json"

    bundle.wide.write_csv(wide_csv)
    bundle.wide.write_parquet(wide_parquet)
    bundle.diagnostics.write_csv(diagnostics_csv)
    bundle.diagnostics.write_parquet(diagnostics_parquet)

    manifest = dict(bundle.manifest)
    manifest["artifacts"] = {
        path.name: {
            "bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }
        for path in sorted(
            (wide_csv, wide_parquet, diagnostics_csv, diagnostics_parquet),
            key=lambda item: item.name,
        )
    }
    manifest_json.write_text(manifest_text(manifest), encoding="utf-8")
    return WrittenLocationExports(
        wide_csv=wide_csv,
        wide_parquet=wide_parquet,
        diagnostics_csv=diagnostics_csv,
        diagnostics_parquet=diagnostics_parquet,
        manifest_json=manifest_json,
        manifest=manifest,
    )
