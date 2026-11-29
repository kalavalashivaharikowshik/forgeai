"""Factory vs human baseline: comparison and report (no LLM calls)."""

import json

from forgeai.baseline import compare_outcomes, load_results, render_baseline_report


def test_cases_are_sorted_into_four_groups():
    factory = {"E-001": True, "E-002": True, "E-003": False, "E-004": False}
    human = {"E-001": True, "E-002": False, "E-003": True, "E-004": False}
    assert compare_outcomes(factory, human) == {
        "both pass": ["E-001"],
        "factory only": ["E-002"],
        "human only": ["E-003"],
        "both fail": ["E-004"],
    }


def test_report_shows_scores_and_why_the_loser_failed():
    groups = {"both pass": [], "factory only": ["E-002"], "human only": ["E-003"], "both fail": []}
    report = render_baseline_report(
        factory_card={
            "score": 0.9,
            "practice_score": 0.86,
            "hidden_score": 1.0,
            "passed": 28,
            "total": 31,
        },
        human_card={
            "score": 0.8,
            "practice_score": 0.8,
            "hidden_score": 0.75,
            "passed": 25,
            "total": 31,
        },
        groups=groups,
        questions={"E-002": "What does SP-1002 cost?", "E-003": "Which ports do both serve?"},
        reasons={
            "factory": {"E-003": ["retrieval miss"]},
            "human": {"E-002": ["no valid citations"]},
        },
    )
    assert "| Overall | 90% | 80% |" in report
    assert (
        "Where the factory beats the human" in report
        and "human failed: no valid citations" in report
    )
    assert (
        "Where the human beats the factory" in report and "factory failed: retrieval miss" in report
    )


def test_load_results_accepts_a_list_or_a_wrapped_object(tmp_path):
    rows = [{"case_id": "E-001", "passed": True}]
    (tmp_path / "a.json").write_text(json.dumps(rows), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps({"results": rows}), encoding="utf-8")
    assert load_results(tmp_path / "a.json") == rows == load_results(tmp_path / "b.json")
