"""Generate a Markdown summary of a model selection report."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List


def table(headers: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def pct(value: float) -> str:
    return "{:+.1f} %".format(value)


def build(report: Dict[str, Any], tests: str = "") -> str:
    runs = report["runs"]
    ensembles = report.get("ensembles") or []
    winner = report["winner"]
    best_fixed = report["best_fixed"]
    grid = report["fixed_grid"]
    test_rows = report["test"]
    seeds = report["seeds_per_workload"]

    by_name = {row["controller"]: row for row in test_rows}
    model = by_name["selected model"]
    baseline = by_name["best fixed plan"]
    versus = model["against_best_fixed"]
    families = {}
    for run in runs:
        families.setdefault(run["candidate"], []).append(run)

    # the leading runs of each family, on validation
    family_rows = []
    for candidate in sorted(families):
        group = sorted(families[candidate],
                       key=lambda r: r["validation"]["delay"])
        family_rows.append([
            "A - duration menu" if candidate == "A" else "B - lock and extend",
            len(group),
            "{:.2f}".format(group[0]["validation"]["delay"]),
            "{:.2f}".format(group[-1]["validation"]["delay"]),
            group[0]["name"],
        ])

    # the test table
    test_table = []
    for row in sorted(test_rows, key=lambda r: r["delay"]):
        against = row.get("against_best_fixed")
        test_table.append([
            row["controller"],
            "{:.2f}".format(row["delay"]),
            "{:.2f}".format(row["waiting"]),
            "{:.1f}".format(row["completed"]),
            "{:.1f}".format(row["pending"]),
            "-" if not against else pct(against["relative_change_percent"]),
            "-" if not against else "{} / {}".format(against["wins"],
                                                     against["of"]),
            "-" if not against else "{:+.2f}".format(against["worst"]),
        ])

    grid_rows = [["{:g}".format(row["ns"]), "{:g}".format(row["ew"]),
                  "{:.2f}".format(row["delay"])] for row in grid[:5]]

    ensemble_rows = [[e["name"], ", ".join(e["members"]),
                      "{:.2f}".format(e["validation"]["delay"])]
                     for e in ensembles]

    counts = report.get("schedule_ids") or {}
    sections = [
        "# IntelliSignal results",
        (f"Validation selected **{winner['name']}** from {len(runs)} runs "
         f"and {len(ensembles)} ensembles. The best of {len(grid)} fixed "
         f"plans used {best_fixed['ns']:g} s north–south and "
         f"{best_fixed['ew']:g} s east–west."),
        (f"Mean delay was {model['delay']:.2f} s with the model and "
         f"{baseline['delay']:.2f} s with fixed time. The model won "
         f"{versus['wins']} of {versus['of']} schedules at {seeds} seeds "
         "per schedule."),
    ]
    if counts:
        sections.append(" · ".join(
            f"{label.title()} {len(ids)}" for label, ids in counts.items()))
    sections.extend([
        "## Test results",
        "Times are in seconds. Negative differences favor the controller "
        "over the validation-selected fixed plan.",
        table(["Controller", "Delay", "Waiting", "Completed per run",
               "Pending per run", "Change", "Schedules won", "Worst difference"],
              test_table),
        "## Validation",
        table(["Action space", "Runs", "Best delay", "Worst delay", "Best run"],
              family_rows),
    ])
    if ensemble_rows:
        sections.append(table(["Ensemble", "Members", "Delay"], ensemble_rows))
    sections.append(table(["NS green", "EW green", "Delay"], grid_rows))
    if report.get("rule"):
        sections.append(report["rule"])
    if report.get("reproduce"):
        sections.extend(["## Reproduction",
                         "```bash\n" + "\n".join(report["reproduce"]) + "\n```"])
    if tests:
        sections.append(tests)
    return "\n\n".join(sections) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tests", default="",
                        help="a sentence about the test suite, appended")
    args = parser.parse_args(argv)

    with open(args.selection, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    text = build(report, tests=args.tests)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write(text)
    print("wrote {} ({} lines)".format(args.out, text.count("\n") + 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
