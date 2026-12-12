# Reproducibility

## Start with a local check

Run these commands from the repository root. The first command uses only
the Python standard library. The second uses the installed core package.

```bash
python benchmarks/robosuite_coord/summarize.py
python -m examples.lift_pot
```

For training and closed-loop simulation on the three robosuite tasks, use
the [standalone benchmark instructions](../benchmarks/robosuite_coord/README.md).
The remaining sections describe the main CoWAM runtime.

## Environment separation

The project uses explicit component environments:

| Environment | Purpose |
|---|---|
| CoWAM | schemas, datasets, learned verifier, selection, analysis, and tests |
| RoboTwin | simulation, state restoration, execution, and Oracle labels |
| World model | candidate and action-conditioned future generation |

Keeping these environments separate avoids coupling persisted experiment
records to one CUDA or simulator stack.

## External resources

Set paths through environment variables. The public episode table contains
outcomes, not training trajectories. Obtain model weights, training data and
simulator assets separately for the integrations you use.

```bash
export COWAM_ROBOTWIN_ROOT=/path/to/RoboTwin
export COWAM_ROBOTWIN_ASSETS=/path/to/robotwin-assets
export COWAM_FASTWAM_ROOT=/path/to/FastWAM
export COWAM_FASTWAM_PYTHON=/path/to/fastwam/python
export COWAM_FASTWAM_RELEASE=/path/to/fastwam/checkpoint
export COWAM_FASTWAM_BUNDLE=/path/to/fastwam/dependencies
export COWAM_FASTWAM_DATASET=/path/to/fastwam/dataset
export COWAM_LEWORLDMODEL_ROOT=/path/to/LeWorldModel
export COWAM_XWAM_CACHE=/path/to/xwam/cache
```

Copy `configs/system/local.example.yaml` to an ignored local file if a
diagnostics manifest is useful:

```bash
cp configs/system/local.example.yaml configs/system/local.yaml
cowam-diagnostics --config configs/system/local.yaml
```

## Fixed-pool rule

For each `(task, episode, decision step)`, persist one ordered candidate pool.
All selectors and ablations must consume the same candidate IDs and action
arrays. At minimum, retain:

- task, seed, observation identifier, horizon, and execution prefix;
- generation seeds and complete joint action chunks;
- predicted futures and typed coordination labels;
- calibration parameters, selected candidate, and decision reason;
- outcome, runtime, component revisions, and environment metadata.

Do not regenerate candidates independently for different selectors.

## Dataset and learned verifier

The main simulator-free workflow is:

```bash
python scripts/data/build_counterfactual_dataset.py --help
python scripts/data/cache_lewm_features.py --help
python scripts/experiments/train_learned_cowam.py --help
python scripts/analysis/evaluate_learned_cowam.py --help
```

The v0.3.1 dual-source workflow has dedicated dataset, feature, training, and
evaluation entry points:

```bash
python scripts/data/build_v031_xwam_dataset.py --help
python scripts/data/cache_v031_xwam_features.py --help
python scripts/experiments/train_v031_dual_source.py --help
python scripts/analysis/evaluate_v031_dual_source.py --help
```

Use held-out task/seed splits and fit calibration only on the validation split.

## Run validation and media

Formal run directories can be checked without loading a simulator:

```bash
python scripts/analysis/validate_run_artifacts.py RUN_DIR --require-payload
```

Persisted frames and event records can be exported without rerunning a world
model:

```bash
python scripts/visualization/export_run_visuals.py RUN_DIR OUTPUT_DIR
python scripts/visualization/export_video_filmstrip.py --help
```

Generated datasets, checkpoints, caches, runs, reports, and media are ignored by
Git. Record their hashes and source revisions in experiment manifests.
