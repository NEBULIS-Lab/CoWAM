"""Validate and summarize paired episodes from a local robosuite run."""

import argparse
import csv
import json
from pathlib import Path

TASKS = ("SyncLift", "SyncCarry", "AlignedInsert")
METHODS = ("Policy Top-1", "WAV", "FWM", "FIDeL", "PPGuide", "CoWAM")
SEEDS = range(2000, 2050)
RUN_LABELS = {
    "WAV (NeurIPS 2026)": "WAV",
    "FWM (NeurIPS 2026)": "FWM",
    "FIDeL (ICRA 2026)": "FIDeL",
    "PPGuide (ICRA 2026)": "PPGuide",
    "CoWAM (Ours)": "CoWAM",
}


def summarize(path: Path) -> dict[str, dict[str, int | float]]:
    expected = {(task, seed) for task in TASKS for seed in SEEDS}
    outcomes = {method: {} for method in METHODS}
    with path.open(newline="", encoding="utf-8") as stream:
        if path.suffix.lower() == ".json":
            records = json.load(stream)["episodes"]
        else:
            records = csv.DictReader(stream)
        for index, row in enumerate(records, start=1):
            if row["method"] == "Proposer Clean-Mode":
                continue
            key = (row["task"], int(row["seed"]))
            method = RUN_LABELS.get(row["method"], row["method"])
            if method not in outcomes or key not in expected or key in outcomes[method]:
                raise ValueError(f"Unexpected or duplicate record {index}: {method} {key}")
            success, violation, decisions, overrides = (
                int(row[name]) for name in ("success", "viol_any", "n_decisions", "n_overrides")
            )
            if success not in (0, 1) or violation not in (0, 1):
                raise ValueError(f"Invalid episode flag at record {index}")
            if decisions <= 0 or not 0 <= overrides <= decisions:
                raise ValueError(f"Invalid decision counts at record {index}")
            outcomes[method][key] = (success, violation, decisions, overrides)

    for method, entries in outcomes.items():
        if entries.keys() != expected:
            raise ValueError(
                f"Incomplete paired panel for {method}: {len(entries)}/{len(expected)}"
            )

    baseline = outcomes["Policy Top-1"]
    table = {}
    for method, entries in outcomes.items():
        successes, violations, decisions, overrides = zip(*entries.values(), strict=True)
        table[method] = {
            **{task: sum(entries[task, seed][0] for seed in SEEDS) for task in TASKS},
            "success": sum(successes),
            "violations": sum(violations),
            "harms": sum(
                baseline[key][0] == 1 and result[0] == 0 for key, result in entries.items()
            ),
            "override_rate": sum(overrides) / sum(decisions),
        }
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Local results.json or an episode CSV")
    results = summarize(parser.parse_args().report)
    print(f"Episodes per task: {len(SEEDS)}; per method: {len(TASKS) * len(SEEDS)}.")
    print(
        f"{'Method':<14} {'SyncLift':>8} {'SyncCarry':>10} {'AlignedInsert':>14} "
        f"{'Pooled':>8} {'Viol.':>6} {'Harm':>6} {'Override':>9}"
    )
    for method, row in results.items():
        print(
            f"{method:<14} {row['SyncLift']:8} {row['SyncCarry']:10} {row['AlignedInsert']:14} "
            f"{row['success']:8} {row['violations']:6} {row['harms']:6} {row['override_rate']:9.2%}"
        )


if __name__ == "__main__":
    main()
