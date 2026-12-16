"""
Tests for the deterministic parts: no LLM, no API key needed.

    uv run pytest
"""

from datetime import date

import pytest

from agent import review_project_plan
from plan_checks import Task, critical_path, review_plan
from sources import SourceError, load_csv_rows, load_text

TODAY = date(2026, 12, 15)


# --- critical path ------------------------------------------------------------
PLAN = [
    Task(name="Design", duration_days=3),
    Task(name="Backend", duration_days=5, depends_on=["Design"]),
    Task(name="Frontend", duration_days=2, depends_on=["Design"]),
    Task(name="Launch", duration_days=1, depends_on=["Backend", "Frontend"]),
]


def test_critical_path_picks_longest_chain():
    out = critical_path(PLAN)
    assert out["total_days"] == 9
    assert out["path"] == ["Design", "Backend", "Launch"]


def test_critical_path_cycle_returns_error():
    out = critical_path(
        [Task(name="A", duration_days=1, depends_on=["B"]), Task(name="B", duration_days=1, depends_on=["A"])]
    )
    assert "error" in out


# --- plan review ----------------------------------------------------------------
def issues(result, task):
    return {f["issue"] for f in result["findings"] if f["task"] == task}


def test_sample_plan_review():
    result = review_plan(load_csv_rows("sample_plan.csv"), today=TODAY)
    assert result["overall_status"] == "Red"
    assert result["critical_path"]["path"][-1] == "Go-live"
    assert "missing_owner" in issues(result, "Vendor security review")
    assert "overdue" in issues(result, "Vendor security review")
    assert "blocked" in issues(result, "Training & enablement")
    assert "owner_overload" in issues(result, "Marco")
    # Findings are sorted most severe first
    severities = [f["severity"] for f in result["findings"]]
    assert severities == sorted(severities, key=["high", "medium", "low"].index)


def test_unknown_dependency_is_a_finding_not_a_crash():
    rows = load_csv_rows("task,duration_days,depends_on\nA,2,Ghost\n")
    result = review_plan(rows, today=TODAY)
    assert "unknown_dependency" in issues(result, "A")
    assert result["critical_path"]["path"] == ["A"]


def test_clean_plan_is_green():
    csv = "task,owner,duration_days,depends_on,status\nA,Ann,2,,in progress\nB,Bob,3,A,not started\n"
    assert review_plan(load_csv_rows(csv), today=TODAY)["overall_status"] == "Green"


def test_tool_returns_error_dict_for_bad_source():
    out = review_project_plan.invoke({"source": "missing.csv"})
    assert "error" in out and "Available" in out["error"]


# --- sources: security guards ------------------------------------------------------
def test_cannot_read_outside_data_dir():
    with pytest.raises(SourceError):
        load_text("../.env.txt")


def test_only_google_urls_allowed():
    with pytest.raises(SourceError):
        load_text("http://169.254.169.254/latest/meta-data.txt")


def test_pasted_text_passes_through():
    assert load_text("We need a new CRM because...") == "We need a new CRM because..."
