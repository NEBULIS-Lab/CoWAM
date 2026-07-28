import json
from pathlib import Path

import numpy as np

from cowam.visualization import export_run_visuals, write_rgb_png


def test_write_rgb_png_emits_png_payload(tmp_path: Path) -> None:
    image = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    output = tmp_path / "image.png"

    write_rgb_png(output, image)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_export_run_visuals_builds_snapshots_charts_and_index(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    artifact_dir = run_dir / "artifacts" / "baseline" / "replans" / "replan-000"
    artifact_dir.mkdir(parents=True)
    np.savez_compressed(
        artifact_dir / "observation.npz",
        state=np.zeros(14, dtype=np.float32),
        head_camera_rgb=np.full((3, 4, 3), 120, dtype=np.uint8),
        front_camera_rgb=np.full((3, 4, 3), 220, dtype=np.uint8),
    )
    (artifact_dir / "execution.json").write_text(
        json.dumps(
            [
                {"policy_step": 1, "progress": 0.1},
                {"policy_step": 2, "progress": 0.5},
            ]
        )
    )
    (artifact_dir / "oracle_labels.json").write_text(
        json.dumps(
            [
                {
                    "candidate_id": "baseline",
                    "coordination_valid": True,
                    "event_timestamps": {"sender_grasp": 1, "receiver_secure": 3},
                }
            ]
        )
    )
    (artifact_dir / "learned_scores.json").write_text(
        json.dumps(
            {
                "selected_candidate_id": "baseline",
                "scores": {
                    "baseline": {
                        "event_probabilities": [0.1],
                        "expected_progress": 0.6,
                        "uncertainty": 0.2,
                        "task_success_probability": 0.4,
                    }
                },
            }
        )
    )
    (artifact_dir / "oracle_futures.json").write_text(
        json.dumps(
            [
                {
                    "candidate_id": "baseline",
                    "frames": [
                        {
                            "agent_states": {
                                "left": {"tcp_pose": [0.0, 0.0, 0.5]},
                                "right": {"tcp_pose": [0.2, 0.0, 0.5]},
                            },
                            "object_states": {
                                "block": {"position": [0.1, 0.1, 0.4]}
                            },
                        },
                        {
                            "agent_states": {
                                "left": {"tcp_pose": [0.1, 0.1, 0.6]},
                                "right": {"tcp_pose": [0.1, 0.1, 0.6]},
                            },
                            "object_states": {
                                "block": {"position": [0.1, 0.1, 0.6]}
                            },
                        },
                    ],
                }
            ]
        )
    )

    output_dir = tmp_path / "visuals"
    manifest = export_run_visuals(run_dir, output_dir)

    assert manifest["snapshot_count"] == 2
    assert manifest["timeline_count"] == 1
    assert manifest["progress"]["series"] == {"baseline": 2}
    assert manifest["score_decomposition_count"] == 1
    assert manifest["trajectory_overlay_count"] == 1
    assert (output_dir / "index.html").is_file()
    assert (output_dir / "progress.svg").is_file()
    assert list((output_dir / "snapshots").rglob("*.png"))
    assert list((output_dir / "timelines").rglob("*.svg"))
    assert list((output_dir / "scores").rglob("*.svg"))
    assert list((output_dir / "trajectories").rglob("*.svg"))
    persisted = json.loads((output_dir / "visual_manifest.json").read_text())
    assert persisted["snapshot_count"] == 2
