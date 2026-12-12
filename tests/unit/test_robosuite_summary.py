import csv
import json
from pathlib import Path

import pytest

from scripts.robosuite.summarize import METHODS, RUN_LABELS, SEEDS, TASKS, summarize


@pytest.fixture
def episodes() -> list[dict]:
    return [
        {
            "task": task,
            "seed": seed,
            "method": method,
            "success": 1,
            "viol_any": 0,
            "n_decisions": 1,
            "n_overrides": 0,
        }
        for task in TASKS
        for seed in SEEDS
        for method in METHODS
    ]


def test_local_report_and_csv_pair_by_task_and_seed(tmp_path: Path, episodes: list[dict]) -> None:
    # Two different failures, only one paired with a successful nominal episode.
    episodes[0]["success"] = 0
    episodes[1]["success"] = 0
    episodes[-1].update(success=0, viol_any=1, n_decisions=3, n_overrides=2)
    path = tmp_path / "episodes.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=episodes[0])
        writer.writeheader()
        writer.writerows(episodes)
    table = summarize(path)
    assert table[METHODS[1]]["harms"] == 0
    assert table[METHODS[-1]]["harms"] == 1
    assert table[METHODS[-1]]["violations"] == 1
    assert table[METHODS[-1]]["override_rate"] == 2 / (len(TASKS) * len(SEEDS) + 2)

    labels = {short: full for full, short in RUN_LABELS.items()}
    for row in episodes:
        row["method"] = labels.get(row["method"], row["method"])
    records = [*episodes[1::2], *reversed(episodes[::2])]
    records.append(dict(episodes[0], method="Proposer Clean-Mode"))
    report = tmp_path / "results.json"
    report.write_text(json.dumps({"episodes": records}))
    assert summarize(report) == table


@pytest.mark.parametrize("change", ["missing", "duplicate", "invalid_count", "invalid_flag"])
def test_malformed_panel_rejected(tmp_path: Path, episodes: list[dict], change: str) -> None:
    if change == "missing":
        episodes.pop()
    elif change == "duplicate":
        episodes.append(episodes[-1])
    elif change == "invalid_count":
        episodes[-1]["n_overrides"] = -1
    else:
        episodes[-1]["success"] = 2
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"episodes": episodes}))
    with pytest.raises(ValueError):
        summarize(path)
