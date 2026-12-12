# Bimanual coordination in robosuite

Two Panda arms manipulate a shared object. Each task admits two valid ways to
coordinate: a lift with either approach arc (**SyncLift**), a level carry to
either destination (**SyncCarry**), or an insertion at either handoff zone
(**AlignedInsert**). The protocol tests whether a selector can reject an
uncoordinated motion without forcing a specific trajectory.

![SyncLift, SyncCarry and AlignedInsert rollouts](../../docs/static/images/fig_robosuite_cases.jpg)

## Verify the published table

From the repository root, with Python 3.10+ and no additional packages:

```bash
python benchmarks/robosuite_coord/summarize.py
```

[`episodes.csv`](episodes.csv) is the six-method projection of the archived
`v5_multimodal_paired_arm` evaluation. Each of 150 task/seed pairs has one row
per method. The [summarizer](summarize.py) checks this roster before aggregating.
Rows are joined by task and seed, not by file order.

| Column | Interpretation |
|:--|:--|
| `task`, `seed`, `method` | Unique key for one closed-loop episode |
| `success` | Task completion, 0 or 1 |
| `viol_any` | At least one synchronization, role or collision violation, 0 or 1 |
| `n_decisions`, `n_overrides` | Number of replans and number that selected a non-nominal action |

**Harm** counts episodes in which Policy Top-1 succeeded and the compared
method failed on the same task and seed. **Override rate** divides total
overrides by total decisions. Success, violation and harm rates use episodes
as the denominator.

## Run the simulator

Use a separate Python 3.10 environment. This benchmark trains its own small
networks on CPU and requires neither external checkpoints nor a rendering
device. The core CoWAM package is not required for this standalone runner.

```bash
python3.10 -m venv benchmarks/robosuite_coord/.venv
source benchmarks/robosuite_coord/.venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r benchmarks/robosuite_coord/requirements.txt
python benchmarks/robosuite_coord/run_benchmark.py --smoke
```

The smoke test collects training data for one seed per task, restores MuJoCo
states, and checks branched transitions and labels. It does not fit models
or write results. Run the complete benchmark with:

```bash
python benchmarks/robosuite_coord/run_benchmark.py --workers 4 --output-dir outputs/robosuite
```

The runner writes numeric training caches and `results.json` with calibration
settings, per-episode records, paired comparisons and aggregate results.
An interrupted run can reuse completed caches. Use a new output directory
for a new protocol or an independent run. A completed report is never
overwritten by a subsequent invocation.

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
  A clean-mode proposer diagnostic is logged separately from the six-method table.
