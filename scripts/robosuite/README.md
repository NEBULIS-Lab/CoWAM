# Bimanual coordination in robosuite

Two Panda arms manipulate a shared object. Each task admits two valid ways to
coordinate: a lift with either approach arc (**SyncLift**), a level carry to
either destination (**SyncCarry**), or an insertion at either handoff zone
(**AlignedInsert**). The protocol tests whether a selector can reject an
uncoordinated motion without forcing a specific trajectory.

## Run the simulator

From the repository root, create a separate Python 3.10 environment. This
standalone benchmark trains its own networks on CPU. It requires no external
checkpoints, rendering device, or installation of the core CoWAM package.

```bash
python3.10 -m venv scripts/robosuite/.venv
source scripts/robosuite/.venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r scripts/robosuite/requirements.txt
python scripts/robosuite/run_benchmark.py --smoke
```

The smoke test collects training data for one seed per task, restores MuJoCo
states, and checks branched transitions and labels. It does not fit models
or write results. Run the complete benchmark with:

```bash
python scripts/robosuite/run_benchmark.py --workers 4 --output-dir outputs/robosuite
```

The runner writes numeric training caches and `results.json` with calibration
settings, per-episode records, paired comparisons and aggregate results.
An interrupted run can reuse completed caches. Use a new output directory
for a new protocol or an independent run. A completed report is never
overwritten by a subsequent invocation.

## Inspect a local run

To validate the paired episodes and print a summary without loading MuJoCo,
pass the report from your run to the standard-library [summarizer](summarize.py):

```bash
python scripts/robosuite/summarize.py outputs/robosuite/results.json
```

Episodes are paired by task and seed. A harmful intervention is a failure
on an episode that Policy Top-1 completes. The override rate is the fraction
of replans that replace the nominal action.

## Protocol

| Split | Seeds per task | Use |
|:--|:--|:--|
| Training | 1000 to 1049 | Expert and perturbed rollouts; state-restored branches on the first 25 seeds |
| Validation | 1500 to 1514 | Selector calibration |
| Test | 2000 to 2049 | Full episodes, 25 per valid mode |

- [Tasks](tasks.py) define controllers, observations, progress, success,
  typed violations and action perturbations.
- [Models](models_and_baselines.py) implement a multimodal proposer, a
  three-member world model ensemble, CoWAM and benchmark-specific adaptations
  of WAV, FWM, FIDeL and PPGuide. These are local implementations, not
  upstream checkpoints.
- [Runner](run_benchmark.py) trains per task and freezes the models before
  testing. Each replan proposes eight joint actions of eight steps each.
  The proposer samples a faulty nominal mode with probability 0.11 at test
  time. Selectors do not receive the mode ID. Methods share reset seeds and
  proposal randomness; observations can diverge after different decisions.
  The clean-mode proposer is a separate diagnostic.
