from pathlib import Path

import pytest

from benchmarks.robosuite_coord.summarize import EPISODES, summarize


@pytest.mark.parametrize(
    "method,counts,rate",
    [
        ("Policy Top-1", (18, 8, 9, 35, 114, 0), 0.00),
        ("WAV", (27, 1, 1, 29, 92, 24), 84.80),
        ("FWM", (33, 24, 17, 74, 71, 18), 87.17),
        ("FIDeL", (27, 30, 20, 77, 66, 5), 41.13),
        ("PPGuide", (43, 30, 23, 96, 51, 8), 87.87),
        ("CoWAM", (41, 41, 27, 109, 41, 2), 21.98),
    ],
)
def test_published_episode_counts(method: str, counts: tuple[int, ...], rate: float) -> None:
    row = summarize(EPISODES)[method]
    keys = ("SyncLift", "SyncCarry", "AlignedInsert", "success", "violations", "harms")
    assert tuple(row[key] for key in keys) == counts
    assert round(100 * row["override_rate"], 2) == rate


def test_pair_on_task_seed_not_row_order(tmp_path: Path) -> None:
    header, *rows = EPISODES.read_text().splitlines()
    path = tmp_path / "shuffled.csv"
    path.write_text("\n".join([header, *rows[1::2], *rows[::2]]))
    assert summarize(path) == summarize(EPISODES)


@pytest.mark.parametrize("change", ["missing", "duplicate", "invalid_count"])
def test_malformed_panel_rejected(tmp_path: Path, change: str) -> None:
    rows = EPISODES.read_text().splitlines()
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(rows[-1])
    else:
        rows[-1] = rows[-1].rsplit(",", 1)[0] + ",-1"
    path = tmp_path / "invalid.csv"
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError):
        summarize(path)
