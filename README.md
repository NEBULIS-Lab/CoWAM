# CoWAM

**CoWAM: Coordination Contracts for Selective Policy Intervention with WAMs**<br>
[Paper (arXiv:2608.02578)](https://arxiv.org/abs/2608.02578) · [Project page](https://nebulis-lab.github.io/CoWAM/)

Shuaijun Liu<sup>1</sup>, Qifu Wen<sup>2,3</sup>, Shuyang Hao<sup>1</sup>, Qi Luo<sup>1</sup>,
Chenglong Zhang<sup>1</sup>, Feiyang You<sup>1</sup>, Chengyu Wu<sup>1</sup>, Ningxin Su<sup>1,*</sup>

<sup>1</sup> The Hong Kong University of Science and Technology (Guangzhou)<br>
<sup>2</sup> Boston University · <sup>3</sup> Shanghai Jiao Tong University<br>
<sup>*</sup> Corresponding author: [ningxinsu@hkust-gz.edu.cn](mailto:ningxinsu@hkust-gz.edu.cn)

CoWAM is a coordination-valid world action model framework for multi-agent
manipulation. It evaluates a fixed pool of complete joint actions through their
action-conditioned joint futures, verifies typed coordination obligations, and
selects an admissible action with calibrated uncertainty.

This repository contains the research implementation for:

- versioned dual-arm action and future schemas;
- FastWAM and X-WAM proposal/future adapters;
- RoboTwin state restoration, execution, and Oracle labeling;
- collision, synchronization, role, shared-object, progress, and recovery
  checks;
- learned current/action/future verifiers and calibration;
- preserve, override, and abstain selection over a frozen candidate pool;
- fixed-pool baselines, ablations, paired statistics, audits, and media export.

External model weights, datasets, simulator assets, and generated experiment
artifacts are not distributed in this repository.

## Method

At each replan, an upstream proposer supplies an ordered pool of joint action
chunks. A world model predicts the multi-agent future conditioned on each
complete action. CoWAM evaluates typed event obligations and learned risk,
calibrates uncertainty, then preserves the policy action, overrides it with a
safer admissible candidate, or abstains.

All methods consume identical candidate IDs. This fixed-pool contract separates
candidate availability from selector quality and makes Oracle headroom,
baselines, and ablations directly comparable.

See [Architecture](docs/architecture.md) and
[Experiment Protocol](docs/experiment_protocol.md) for details.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Install learned-model and media dependencies when needed:

```bash
python -m pip install -e ".[all]"
```

RoboTwin, FastWAM, X-WAM, and LeWorldModel are optional integrations and must
be installed according to their own licenses and environment requirements.

## Quick checks

The tests are CPU-only and use the complete optional dependency set:

```bash
python -m pip install -e ".[all]"
pytest
python -m cowam.diagnostics --help
```

To validate external resources, create an ignored local configuration:

```bash
cp configs/system/local.example.yaml configs/system/local.yaml
cowam-diagnostics --config configs/system/local.yaml
```

## Main workflows

Build a counterfactual dataset, cache visual features, train the verifier, and
evaluate a fixed split:

```bash
python scripts/data/build_counterfactual_dataset.py --help
python scripts/data/cache_lewm_features.py --help
python scripts/experiments/train_learned_cowam.py --help
python scripts/analysis/evaluate_learned_cowam.py --help
```

Run the X-WAM service or inspect the closed-loop entry point:

```bash
python scripts/xwam/serve_cowam_xwam.py --help
python scripts/experiments/learned_cowam_unified_closed_loop.py --help
```

Commands expose explicit paths and write machine-readable manifests. See
[Reproducibility](docs/reproducibility.md) and
[Configuration](docs/configuration.md).

## Repository layout

```text
cowam/                    Core library
configs/                  Portable protocol and experiment examples
scripts/data/             Dataset and feature preparation
scripts/experiments/      Training, simulation, and closed-loop entry points
scripts/analysis/         Baselines, aggregation, statistics, and audits
scripts/visualization/    Figure and video export
scripts/xwam/             X-WAM RPC integration
tests/unit/               CPU-focused unit tests
docs/                     Project page (GitHub Pages /docs) and technical docs
```

## Scope

CoWAM consumes complete joint candidates. Those candidates may be generated
jointly or assembled from agent-specific proposals upstream, but they are
frozen before world-model prediction and selector comparison. The repository
does not include policy, simulator, or world-model checkpoints.

## License

The original CoWAM code in this repository is released under the MIT License.
External projects, models, datasets, and assets retain their own licenses.
