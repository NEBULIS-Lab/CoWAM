import pytest

from cowam.evaluation.opportunity_audit import summarize_selection_opportunity


def _outcome(
    candidate_id: str,
    *,
    valid: bool,
    success: bool,
    baseline: bool = False,
    oracle: bool = False,
) -> dict:
    return {
        "candidate_id": candidate_id,
        "jointly_valid": valid,
        "task_success": success,
        "baseline_selected": baseline,
        "oracle_selected": oracle,
    }


def test_opportunity_audit_detects_coordination_and_task_rescue() -> None:
    report = summarize_selection_opportunity(
        [
            _outcome("top1", valid=False, success=False, baseline=True),
            _outcome("oracle", valid=True, success=True, oracle=True),
            _outcome("other", valid=True, success=False),
        ]
    )

    assert report["coordination_rescue_opportunity"] is True
    assert report["task_rescue_opportunity"] is True
    assert report["oracle_coordination_rescue"] is True
    assert report["oracle_task_rescue"] is True


def test_opportunity_audit_does_not_count_oracle_reordering_as_rescue() -> None:
    report = summarize_selection_opportunity(
        [
            _outcome("top1", valid=True, success=False, baseline=True),
            _outcome("oracle", valid=True, success=False, oracle=True),
        ]
    )

    assert report["oracle_selection_changed"] is True
    assert report["coordination_rescue_opportunity"] is False
    assert report["task_rescue_opportunity"] is False


def test_opportunity_audit_requires_unique_selections() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        summarize_selection_opportunity(
            [
                _outcome("a", valid=True, success=False),
                _outcome("b", valid=True, success=False, oracle=True),
            ]
        )
