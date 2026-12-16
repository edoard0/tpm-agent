"""
Deterministic project-plan review: pure Python, no LLM.

The tool in agent.py calls `review_plan(rows, today)`. The code finds the
facts (what's overdue, what's on the critical path); the agent turns them
into judgment and recommendations. Keeping the facts in code means the
same plan always produces the same findings.

Expected CSV columns (case/spacing don't matter, aliases in COLUMN_ALIASES):
  task, owner, start_date, end_date, duration_days, depends_on, status
  - depends_on: task names separated by ";"
  - dates: YYYY-MM-DD
  - duration_days: optional if start_date and end_date are given
"""

from collections import Counter
from datetime import date, datetime

from pydantic import BaseModel, Field

COLUMN_ALIASES = {
    "task": ["task", "name", "task_name", "title"],
    "owner": ["owner", "assignee", "dri", "responsible"],
    "start_date": ["start_date", "start"],
    "end_date": ["end_date", "end", "due", "due_date", "finish"],
    "duration_days": ["duration_days", "duration", "days", "estimate_days"],
    "depends_on": ["depends_on", "dependencies", "predecessors", "deps"],
    "status": ["status", "state"],
}
DONE_STATUSES = {"done", "complete", "completed", "closed"}
OVERLOAD_SHARE = 0.4  # one owner holding >40% of tasks (min 3) is a risk
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
MAX_FINDINGS = 50


class Task(BaseModel):
    name: str
    duration_days: float = 0
    depends_on: list[str] = Field(default_factory=list)
    owner: str = ""
    start: date | None = None
    end: date | None = None
    status: str = ""


# ---------------------------------------------------------------------------
# Critical path (your step-1 code, now a helper instead of a tool)
# ---------------------------------------------------------------------------
def critical_path(tasks: list[Task]) -> dict:
    """Longest chain of dependent tasks. Returns {"total_days", "path",
    "finish_by_task"} or {"error": str}."""
    by_name: dict[str, Task] = {}
    for t in tasks:
        if t.name in by_name:
            return {"error": f"Duplicate task name: {t.name!r}. Names must be unique."}
        by_name[t.name] = t

    for t in tasks:
        for dep in t.depends_on:
            if dep not in by_name:
                return {
                    "error": f"Task {t.name!r} depends on unknown task {dep!r}. "
                    f"Known tasks: {sorted(by_name)}"
                }

    finish: dict[str, float] = {}
    driver: dict[str, str | None] = {}
    visiting: set[str] = set()

    def earliest_finish(name: str) -> float:
        if name in finish:
            return finish[name]
        if name in visiting:
            raise ValueError(name)
        visiting.add(name)
        task = by_name[name]
        start, start_driver = 0.0, None
        for dep in task.depends_on:
            dep_finish = earliest_finish(dep)
            if dep_finish > start:
                start, start_driver = dep_finish, dep
        visiting.remove(name)
        finish[name] = start + task.duration_days
        driver[name] = start_driver
        return finish[name]

    try:
        for name in by_name:
            earliest_finish(name)
    except ValueError as e:
        return {"error": f"Dependency cycle involving task {e.args[0]!r}. Remove the loop."}

    if not finish:
        return {"error": "No tasks provided."}

    last = max(finish, key=finish.get)
    path, node = [], last
    while node is not None:
        path.append(node)
        node = driver[node]
    path.reverse()
    return {"total_days": finish[last], "path": path, "finish_by_task": finish}


# ---------------------------------------------------------------------------
# Parsing CSV rows → Tasks
# ---------------------------------------------------------------------------
def _get(row: dict, field: str) -> str:
    for alias in COLUMN_ALIASES[field]:
        if row.get(alias):
            return row[alias]
    return ""


def _parse_date(value: str) -> date | None:
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    return None


def _finding(severity: str, task: str, issue: str, detail: str) -> dict:
    return {"severity": severity, "task": task, "issue": issue, "detail": detail}


def parse_tasks(rows: list[dict]) -> tuple[list[Task], list[dict]]:
    tasks, findings = [], []
    for i, row in enumerate(rows, start=2):  # row 1 is the header
        name = _get(row, "task")
        if not name:
            findings.append(_finding("medium", f"row {i}", "missing_task_name", "Row has no task name; skipped."))
            continue

        start, end = _parse_date(_get(row, "start_date")), _parse_date(_get(row, "end_date"))
        for field, raw, parsed in (("start_date", _get(row, "start_date"), start), ("end_date", _get(row, "end_date"), end)):
            if raw and parsed is None:
                findings.append(_finding("low", name, "bad_date", f"{field} {raw!r} is not YYYY-MM-DD."))

        try:
            duration = float(_get(row, "duration_days"))
        except ValueError:
            duration = float((end - start).days) if (start and end) else 0.0

        tasks.append(
            Task(
                name=name,
                duration_days=max(duration, 0),
                depends_on=[d.strip() for d in _get(row, "depends_on").split(";") if d.strip()],
                owner=_get(row, "owner"),
                start=start,
                end=end,
                status=_get(row, "status").lower(),
            )
        )
    return tasks, findings


# ---------------------------------------------------------------------------
# The review
# ---------------------------------------------------------------------------
def review_plan(rows: list[dict], today: date) -> dict:
    tasks, findings = parse_tasks(rows)
    if not tasks:
        return {"error": "No valid tasks found. Is there a 'task' column?"}
    by_name = {t.name: t for t in tasks}

    # Unknown deps: report, then drop them so the critical path still runs.
    for t in tasks:
        unknown = [d for d in t.depends_on if d not in by_name]
        if unknown:
            findings.append(_finding("high", t.name, "unknown_dependency", f"Depends on missing task(s): {unknown}."))
            t.depends_on = [d for d in t.depends_on if d in by_name]

    cp = critical_path(tasks)
    if "error" in cp:
        findings.append(_finding("high", "-", "plan_structure", cp["error"]))
        on_cp: set[str] = set()
    else:
        on_cp = set(cp["path"])

    owner_counts = Counter(t.owner for t in tasks if t.owner)

    for t in tasks:
        done = t.status in DONE_STATUSES
        bump = "high" if t.name in on_cp else "medium"  # critical path raises severity

        if not t.owner:
            findings.append(_finding(bump, t.name, "missing_owner", "No owner assigned."))
        if not t.duration_days and not (t.start and t.end):
            findings.append(_finding(bump, t.name, "missing_estimate", "No duration or start/end dates."))
        if t.start and t.end and t.end < t.start:
            findings.append(_finding("high", t.name, "end_before_start", f"Ends {t.end} before it starts {t.start}."))
        if t.end and t.end < today and not done:
            findings.append(_finding("high", t.name, "overdue", f"Due {t.end}, status {t.status or 'unknown'!r}."))
        if "block" in t.status:
            findings.append(_finding("high", t.name, "blocked", "Status is blocked."))
        elif "risk" in t.status:
            findings.append(_finding(bump, t.name, "at_risk", "Status is at risk."))
        for dep in t.depends_on:
            dep_end = by_name[dep].end
            if t.start and dep_end and t.start < dep_end:
                findings.append(
                    _finding(bump, t.name, "dependency_conflict", f"Starts {t.start} but depends on {dep!r}, which ends {dep_end}.")
                )

    for owner, n in owner_counts.items():
        if n >= 3 and n / len(tasks) > OVERLOAD_SHARE:
            findings.append(_finding("medium", owner, "owner_overload", f"Owns {n} of {len(tasks)} tasks: single point of failure."))

    findings.sort(key=lambda f: SEVERITY_ORDER[f["severity"]])
    status, reasons = _overall_status(findings, on_cp)

    return {
        "overall_status": status,
        "status_reasons": reasons,
        "task_count": len(tasks),
        "critical_path": {k: cp[k] for k in ("total_days", "path")} if "error" not in cp else None,
        "finding_counts": dict(Counter(f["severity"] for f in findings)),
        "findings": findings[:MAX_FINDINGS],
    }


def _overall_status(findings: list[dict], on_cp: set[str]) -> tuple[str, list[str]]:
    """RAG rubric (your old rag_status tool, now applied to the findings).
    Uses Green/Yellow/Red to match the system prompt. Edit to taste."""
    high = [f for f in findings if f["severity"] == "high"]
    high_on_cp = [f for f in high if f["task"] in on_cp]
    medium = [f for f in findings if f["severity"] == "medium"]

    if high_on_cp:
        return "Red", [f"{f['task']}: {f['issue']}" for f in high_on_cp[:5]]
    if high or len(medium) >= 3:
        return "Yellow", [f"{len(high)} high and {len(medium)} medium findings off the critical path"]
    return "Green", ["No high-severity findings and fewer than 3 medium"]
