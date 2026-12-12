<h1 align="center">CoWAM: Coordination Contracts for Multi-Robot Manipulation with World Action Models</h1>

<p align="center"><em>Turning predicted futures into coordinated actions for robot teams.</em></p>

<p align="center">
  <a href="https://nebulis-lab.github.io/CoWAM/"><img src="https://img.shields.io/badge/Project-Website-C54B30?style=flat-square" alt="Project website"></a>
  <a href="https://arxiv.org/abs/2608.02578"><img src="https://img.shields.io/badge/arXiv-2608.02578-B31B1B?style=flat-square" alt="Paper on arXiv"></a>
  <a href="https://github.com/NEBULIS-Lab/CoWAM/actions/workflows/tests.yml"><img src="https://github.com/NEBULIS-Lab/CoWAM/actions/workflows/tests.yml/badge.svg?branch=main" alt="CPU tests"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square" alt="Python 3.10 or newer"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-237965?style=flat-square" alt="MIT license"></a>
</p>

<p align="center">
  Shuaijun Liu<sup>1</sup>, Qifu Wen<sup>2,3</sup>, Shuyang Hao<sup>1</sup>, Qi Luo<sup>1</sup>,<br>
  Chenglong Zhang<sup>1</sup>, Feiyang You<sup>1</sup>, Chengyu Wu<sup>1</sup>, Ningxin Su<sup>1,*</sup>
</p>
<p align="center">
  <sup>1</sup> The Hong Kong University of Science and Technology (Guangzhou)<br>
  <sup>2</sup> Boston University &nbsp;·&nbsp; <sup>3</sup> Shanghai Jiao Tong University<br>
  <sup>*</sup> Corresponding author: <a href="mailto:ningxinsu@hkust-gz.edu.cn">ningxinsu@hkust-gz.edu.cn</a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#closed-loop-results">Results</a> &nbsp;·&nbsp;
  <a href="benchmarks/robosuite_coord/README.md">Run the benchmark</a> &nbsp;·&nbsp;
  <a href="docs/reproducibility.md">Reproducibility</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

## How CoWAM works

Two arms can reach the right final pose and still tip a pot if one starts
lifting too early. **CoWAM checks whether the robots can execute a proposed
action together.** It evaluates joint actions at execution time without
retraining the policy that proposed them.

[![CoWAM: candidate joint actions, coordination contracts, event-conditioned verification and the intervention gate](docs/static/images/fig_method_overview.png)](docs/static/images/fig_method_overview.png)

1. **Predict.** A world action model predicts how each candidate joint action
   would change the scene.
2. **Verify.** A coordination contract specifies which obligations are active,
   such as synchronizing a lift, maintaining clearance or respecting assigned roles.
   The verifier estimates risk and progress from the predicted futures.
3. **Intervene.** The gate keeps the nominal action when appropriate, switches
   to a qualifying alternative, or invokes a fallback when none qualify.

See the [architecture](docs/architecture.md), [action formats](docs/action_schema.md)
and [experiment protocol](docs/experiment_protocol.md).

## Quick start

**Recompute the published robosuite table** with Python 3.10+ and no
additional dependencies:

```bash
git clone https://github.com/NEBULIS-Lab/CoWAM.git
cd CoWAM
python benchmarks/robosuite_coord/summarize.py
```

To try the [Lift Pot contract](examples/lift_pot.py), install the core package.
The example uses two synthetic trajectories with identical start and end poses.
It requires no simulator, GPU or model weights.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m examples.lift_pot
```

```text
delayed: max lift mismatch 0.10 m -> shared_object_synchronization
synchronized: max lift mismatch 0.00 m -> admissible
```

## Closed-loop results

Each method runs on the same 50 seeds per task. The first three columns show
successful episodes out of 50; pooled success covers all 150 episodes per method.

| Method | SyncLift | SyncCarry | AlignedInsert | Success | Harm | Overrides |
|:--|--:|--:|--:|--:|--:|--:|
| Policy Top-1 | 18 | 8 | 9 | 23.3% | 0 | 0.0% |
| WAV | 27 | 1 | 1 | 19.3% | 24 | 84.8% |
| FWM | 33 | 24 | 17 | 49.3% | 18 | 87.2% |
| FIDeL | 27 | 30 | 20 | 51.3% | 5 | 41.1% |
| PPGuide | **43** | 30 | 23 | 64.0% | 8 | 87.9% |
| **CoWAM** | 41 | **41** | **27** | **72.7%** | **2** | **22.0%** |

Harm counts episodes where Policy Top-1 succeeded but the compared method
failed. Overrides are the fraction of replans that replaced the nominal action.
The [benchmark](benchmarks/robosuite_coord/README.md) includes the task
definitions, training and evaluation code, local adaptations of the comparison
methods and [900 episode records](benchmarks/robosuite_coord/episodes.csv).

## Research workflows

| Goal | Start here |
|:--|:--|
| Train and evaluate on robosuite | [Standalone CPU benchmark](benchmarks/robosuite_coord/README.md) |
| Configure RoboTwin, FastWAM and X-WAM | [Configuration](docs/configuration.md) · [Diagnostics](cowam/diagnostics.py) |
| Build counterfactual data and cache features | [Data scripts](scripts/data/) · [Reproduction commands](docs/reproducibility.md) |
| Train a verifier and run closed-loop control | [Learned models](cowam/learned/) · [Experiment scripts](scripts/experiments/) |
| Analyze outcomes and export media | [Analysis](scripts/analysis/) · [Visualization](scripts/visualization/) |

Install the optional dependencies for model training, media tools and the CPU
test suite in the core environment:

```bash
python -m pip install -e ".[all]"
python -m pytest -q
python -m cowam.diagnostics --help
```

RoboTwin, FastWAM, X-WAM and LeWorldModel use separate runtimes. For those
integrations, follow the [resource setup guide](docs/reproducibility.md#external-resources).
External checkpoints, training datasets and simulator assets are not bundled.

## Citation

The [arXiv preprint](https://arxiv.org/abs/2608.02578) is indexed under its original title.

```bibtex
@misc{liu2026cowam,
  title         = {{CoWAM}: Coordination Contracts for Selective Policy Intervention with {WAMs}},
  author        = {Shuaijun Liu and Qifu Wen and Shuyang Hao and Qi Luo and
                   Chenglong Zhang and Feiyang You and Chengyu Wu and Ningxin Su},
  year          = {2026},
  eprint        = {2608.02578},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2608.02578}
}
```

## License

CoWAM is released under the [MIT License](LICENSE). Third-party code, models,
datasets and simulator assets retain their respective licenses.
