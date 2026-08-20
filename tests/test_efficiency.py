from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from popsm.efficiency import (
    EfficiencyCandidate,
    EfficiencyManifest,
    EfficiencySelection,
    IrrigationLaborCoefficients,
    LaborCoefficients,
    MissingRequiredDataError,
    NormalizationAnchors,
    aggregate_location_efficiency,
    array_sha256,
    calibrate_normalization_anchors,
    canonical_json_bytes,
    file_sha256,
    geodesic_cell_area,
    geodesic_row_areas,
    irrigation_labor_days,
    labor_output_efficiency,
    modifier_from_score,
    normalize_efficiency,
    sanitize_yield,
    select_best_candidate,
    stable_hash,
    validate_canonical_input,
    weighted_quantile,
)


def _surface(values: list[float], *, conversion: float = 1.0):
    return labor_output_efficiency(
        sanitize_yield(np.asarray(values, dtype=np.float64)),
        output_conversion=conversion,
        labor=LaborCoefficients(fixed=10.0, yield_dependent=0.5),
    )


def test_sanitize_yield_keeps_unsuitable_distinct_from_missing() -> None:
    raw = np.ma.array([10.0, 0.0, -1.0, np.inf, 999.0, 4.0], mask=[0, 0, 0, 0, 0, 1])
    result = sanitize_yield(raw, nodata=999.0)

    np.testing.assert_array_equal(result.viable, [True, False, False, False, False, False])
    np.testing.assert_array_equal(result.unsuitable, [False, True, False, False, False, False])
    np.testing.assert_array_equal(result.missing, [False, False, True, True, True, True])
    assert result.values[0] == 10
    assert result.values[1] == 0
    assert np.all(np.isnan(result.values[2:]))


def test_explicit_zero_nodata_is_missing() -> None:
    result = sanitize_yield([0.0, 2.0], nodata=0.0)
    np.testing.assert_array_equal(result.missing, [True, False])
    np.testing.assert_array_equal(result.unsuitable, [False, False])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fixed": -1, "yield_dependent": 0},
        {"fixed": 1, "yield_dependent": math.inf},
        {"fixed": 1, "yield_dependent": 0, "irrigation": float("nan")},
        {"fixed": 1, "yield_dependent": 0, "terrain": -0.1},
    ],
)
def test_labor_coefficients_require_finite_nonnegative_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        LaborCoefficients(**kwargs)


def test_efficiency_uses_converted_yield_and_all_labor_terms() -> None:
    yields = sanitize_yield([100.0, 0.0, -9.0], nodata=-9.0)
    result = labor_output_efficiency(
        yields,
        output_conversion=0.5,
        labor=LaborCoefficients(
            fixed=10,
            yield_dependent=0.2,
            irrigation=2,
            terrain=3,
        ),
        irrigation_labor=[5, np.nan, np.nan],
        terrain_labor=[10, np.nan, np.nan],
    )

    # 50 merchantable units / (10 + .2*50 + 2 + 3 + 5 + 10)
    assert result.values[0] == pytest.approx(1.25)
    assert result.values[1] == 0
    assert np.isnan(result.values[2])
    np.testing.assert_array_equal(result.viable, [True, False, False])
    np.testing.assert_array_equal(result.unsuitable, [False, True, False])
    np.testing.assert_array_equal(result.missing, [False, False, True])


def test_missing_ancillary_labor_is_missing_only_on_viable_yield() -> None:
    result = labor_output_efficiency(
        sanitize_yield([10.0, 0.0]),
        output_conversion=1,
        labor=LaborCoefficients(fixed=1, yield_dependent=0),
        terrain_labor=[np.nan, np.nan],
    )
    np.testing.assert_array_equal(result.missing, [True, False])
    np.testing.assert_array_equal(result.unsuitable, [False, True])


def test_efficiency_rejects_bad_conversion_labor_and_shapes() -> None:
    yields = sanitize_yield([1.0, 2.0])
    labor = LaborCoefficients(fixed=0, yield_dependent=0)
    with pytest.raises(ValueError, match="output_conversion"):
        labor_output_efficiency(yields, output_conversion=0, labor=labor)
    with pytest.raises(ValueError, match="total labor"):
        labor_output_efficiency(yields, output_conversion=1, labor=labor)
    with pytest.raises(ValueError, match="nonnegative"):
        labor_output_efficiency(
            yields,
            output_conversion=1,
            labor=LaborCoefficients(fixed=1, yield_dependent=0),
            terrain_labor=[0, -1],
        )
    with pytest.raises(ValueError, match="broadcast"):
        labor_output_efficiency(
            yields,
            output_conversion=1,
            labor=LaborCoefficients(fixed=1, yield_dependent=0),
            terrain_labor=[1, 2, 3],
        )


def test_irrigation_labor_contract_broadcasts_and_charges_geometry() -> None:
    coefficients = IrrigationLaborCoefficients(
        base_person_days_per_ha=2,
        per_mm=0.1,
        per_mm_km_distance=0.01,
        per_mm_m_lift=0.001,
    )
    result = irrigation_labor_days(
        [0.0, 10.0, 10.0, np.nan],
        [5.0, 1.0, 3.0, 1.0],
        2.0,
        coefficients,
    )
    np.testing.assert_allclose(result[:3], [0.0, 3.12, 3.32])
    assert np.isnan(result[3])


def test_irrigation_labor_rejects_negative_inputs_and_coefficients() -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        IrrigationLaborCoefficients(per_mm=-1)
    with pytest.raises(ValueError, match="wdl_mm"):
        irrigation_labor_days(
            [-1.0], [0.0], [0.0], IrrigationLaborCoefficients()
        )


@pytest.mark.parametrize("regime", ["HRLM", "hIlM"])
def test_canonical_validation_rejects_high_input_regimes(regime: str) -> None:
    with pytest.raises(ValueError, match="high-input"):
        validate_canonical_input("RES05-YXX", regime)


def test_canonical_validation_rejects_ycx_but_accepts_low_input_sources() -> None:
    with pytest.raises(ValueError, match="diagnostic-only"):
        validate_canonical_input("GAEZ-V5.RES05-YCX", "LRLM")
    validate_canonical_input("RES05-YXX", "LRLM")
    validate_canonical_input("ecocrop-calibrated", "rainfed")
    validate_canonical_input("RES05-YXX", "LILM")


def test_select_best_candidate_preserves_winner_and_stable_ties() -> None:
    first = EfficiencyCandidate("wheat", "LRLM", "YXX", _surface([10, 20, 0]))
    second = EfficiencyCandidate("barley", "LRLM", "YXX", _surface([20, 20, 30]))
    selected = select_best_candidate([first, second])

    np.testing.assert_allclose(selected.values, _surface([20, 20, 30]).values)
    np.testing.assert_array_equal(selected.winner_component, ["barley", "wheat", "barley"])
    np.testing.assert_array_equal(selected.winner_regime, ["LRLM", "LRLM", "LRLM"])
    np.testing.assert_array_equal(selected.viable, [True, True, True])


def test_select_best_tracks_required_missing_and_ignores_optional_missing() -> None:
    required = EfficiencyCandidate("required", "LRLM", "YXX", _surface([-9, 5]))
    optional = EfficiencyCandidate(
        "optional", "rainfed", "custom", _surface([10, -9]), required=False
    )
    selected = select_best_candidate([required, optional])
    np.testing.assert_array_equal(selected.required_missing, [True, False])
    np.testing.assert_array_equal(selected.viable, [True, True])


def test_select_best_rejects_empty_mismatched_and_duplicate_candidates() -> None:
    with pytest.raises(ValueError, match="at least one"):
        select_best_candidate([])
    one = EfficiencyCandidate("x", "LRLM", "YXX", _surface([1]))
    two = EfficiencyCandidate("x", "LRLM", "YXX", _surface([1, 2]))
    with pytest.raises(ValueError, match="same shape"):
        select_best_candidate([one, two])
    with pytest.raises(ValueError, match="duplicate"):
        select_best_candidate([one, one])


def test_weighted_p75_uses_area_not_cell_count() -> None:
    # Three small high-value cells do not outweigh one large low-value cell.
    assert weighted_quantile([1, 10, 20, 30], [10, 1, 1, 1], 0.75) == 1
    assert weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], 0.75) == 3


def test_geodesic_area_is_smaller_near_poles() -> None:
    equator = geodesic_cell_area(-0.5, 0.5, 1)
    high_latitude = geodesic_cell_area(79.5, 80.5, 1)
    assert high_latitude < equator * 0.2
    rows = geodesic_row_areas([0.0, 80.0], 1, 1)
    np.testing.assert_allclose(rows, [equator, high_latitude])


def test_location_aggregation_keeps_extent_separate_from_efficiency() -> None:
    selection = select_best_candidate(
        [EfficiencyCandidate("crop", "LRLM", "YXX", _surface([10, 20, 30, 0]))]
    )
    result = aggregate_location_efficiency(selection, [1, 1, 1, 7])
    assert result.raw_efficiency == _surface([30]).values[0]
    assert result.viable_area == 3
    assert result.total_area == 10
    assert result.viable_fraction == pytest.approx(0.3)
    assert result.viable_cells == 3


def test_location_with_no_viable_cells_is_zero() -> None:
    selection = select_best_candidate(
        [EfficiencyCandidate("crop", "LRLM", "YXX", _surface([0, 0]))]
    )
    result = aggregate_location_efficiency(selection, [2, 3])
    assert result.raw_efficiency == 0
    assert result.viable_area == 0
    assert result.viable_fraction == 0


def test_location_missing_required_data_is_an_error_even_if_another_candidate_wins() -> None:
    required = EfficiencyCandidate("required", "LRLM", "YXX", _surface([-9, 10]))
    fallback = EfficiencyCandidate("fallback", "rainfed", "custom", _surface([20, 20]))
    selection = select_best_candidate([required, fallback])
    with pytest.raises(MissingRequiredDataError, match="1 cells"):
        aggregate_location_efficiency(selection, [1, 1])


def test_zero_area_missing_cell_does_not_fail_location() -> None:
    selection = select_best_candidate(
        [EfficiencyCandidate("crop", "LRLM", "YXX", _surface([-9, 10]))]
    )
    result = aggregate_location_efficiency(selection, [0, 1])
    assert result.raw_efficiency == _surface([10]).values[0]


def test_calibration_requires_explicit_flag_and_positive_distribution() -> None:
    with pytest.raises(ValueError, match="explicit"):
        calibrate_normalization_anchors("wheat", [1, 2, 3])
    with pytest.raises(ValueError, match="two positive"):
        calibrate_normalization_anchors("wheat", [0, 1], recalibrate=True)
    with pytest.raises(ValueError, match="nonnegative"):
        calibrate_normalization_anchors("wheat", [-1, 1, 2], recalibrate=True)
    with pytest.raises(ValueError, match="finite"):
        calibrate_normalization_anchors("wheat", [1, 2, np.nan], recalibrate=True)


def test_log_normalization_uses_frozen_q05_q95_and_clips() -> None:
    raw = np.arange(1.0, 101.0)
    anchors = calibrate_normalization_anchors("wheat", raw, recalibrate=True)
    expected = np.quantile(np.log1p(raw), [0.05, 0.95], method="linear")
    assert anchors.log_q05 == pytest.approx(expected[0])
    assert anchors.log_q95 == pytest.approx(expected[1])
    normalized = normalize_efficiency(
        [0, math.expm1(anchors.log_q05), math.expm1(anchors.log_q95), 1e9],
        anchors,
    )
    np.testing.assert_allclose(normalized, [0, 0, 1, 1], atol=1e-12)


def test_modifier_transform_defaults_to_minus_point_three_plus_point_three() -> None:
    np.testing.assert_allclose(modifier_from_score([0, 0.5, 1]), [-0.3, 0, 0.3])
    np.testing.assert_allclose(
        modifier_from_score([0, 1], minimum=-0.2, maximum=0.4), [-0.2, 0.4]
    )
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        modifier_from_score([1.1])


def test_canonical_json_and_hashes_are_deterministic(tmp_path: Path) -> None:
    left = {"z": [2, 1], "a": {"b": np.float64(3.5)}}
    right = {"a": {"b": 3.5}, "z": [2, 1]}
    assert canonical_json_bytes(left) == canonical_json_bytes(right)
    assert stable_hash(left) == stable_hash(right)

    native = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    wider = np.array([1.0, np.nan, 3.0], dtype=np.float64)
    assert array_sha256(native) == array_sha256(wider)

    path = tmp_path / "input.bin"
    path.write_bytes(b"physical input")
    assert file_sha256(path) == hashlib.sha256(b"physical input").hexdigest()
    assert file_sha256(path, chunk_size=2) == file_sha256(path)


def test_manifest_hash_is_insertion_order_independent_and_self_verifying() -> None:
    digest_a = stable_hash({"a": 1})
    digest_b = stable_hash({"b": 2})
    anchors = NormalizationAnchors("wheat", 1.0, 2.0)
    first = EfficiencyManifest(
        good="wheat",
        anchors=anchors,
        input_hashes={"yield": digest_a, "labor": digest_b},
        config_hash=digest_a,
        output_hashes={"score": digest_b, "raw": digest_a},
    )
    second = EfficiencyManifest(
        good="wheat",
        anchors=anchors,
        input_hashes={"labor": digest_b, "yield": digest_a},
        config_hash=digest_a,
        output_hashes={"raw": digest_a, "score": digest_b},
    )
    assert first.sha256 == second.sha256
    decoded = json.loads(first.to_json())
    assert decoded["manifest_sha256"] == first.sha256
    assert decoded["anchors_sha256"] == anchors.sha256


def test_manifest_rejects_wrong_good_and_non_hash_values() -> None:
    anchors = NormalizationAnchors("wheat", 1, 2)
    digest = stable_hash({})
    with pytest.raises(ValueError, match="match"):
        EfficiencyManifest("rice", anchors, {}, digest, {})
    with pytest.raises(ValueError, match="SHA-256"):
        EfficiencyManifest("wheat", anchors, {"yield": "bad"}, digest, {})


@pytest.mark.parametrize(
    "selection, areas, message",
    [
        (
            EfficiencySelection(
                values=np.array([1.0]),
                viable=np.array([True]),
                required_missing=np.array([False]),
                winner_component=np.array(["x"]),
                winner_regime=np.array(["LRLM"]),
            ),
            [-1.0],
            "nonnegative",
        ),
        (
            EfficiencySelection(
                values=np.array([1.0]),
                viable=np.array([True]),
                required_missing=np.array([False]),
                winner_component=np.array(["x"]),
                winner_regime=np.array(["LRLM"]),
            ),
            [0.0],
            "positive total area",
        ),
    ],
)
def test_location_aggregation_validates_area_weights(
    selection: EfficiencySelection, areas: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        aggregate_location_efficiency(selection, areas)
