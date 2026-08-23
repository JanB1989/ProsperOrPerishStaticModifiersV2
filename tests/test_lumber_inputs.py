from popsm.lumber_inputs import zone_response


def test_forest_zone_response_defaults_and_bounds() -> None:
    assert zone_response("TAr", {"TAr": 1.0}, 0.0) == 1.0
    assert zone_response("P", {"TAr": 1.0}, 0.0) == 0.0


def test_forest_zone_response_rejects_invalid_values() -> None:
    import pytest
    with pytest.raises(ValueError, match="within 0..1"):
        zone_response("TAr", {"TAr": 1.1}, 0.0)
