<h1 align="center">CoWAM: Coordination Contracts for Multi-Robot Manipulation with World Action Models</h1>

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

**CoWAM** uses a world action model to check whether a robot team can execute
a proposed action together. Coordination contracts specify timing, role, and
collision constraints for each phase of a manipulation task. CoWAM switches
to an alternative only when it satisfies the active constraints and offers
sufficient benefit after accounting for uncertainty. The underlying policy
remains frozen.

## Quick start

Install the core package with Python 3.10 or newer and run the
[Lift Pot example](examples/lift_pot.py). It compares two candidate motions
with different lift timing. No simulator, GPU, or pretrained weights are required.

```bash
git clone https://github.com/NEBULIS-Lab/CoWAM.git
cd CoWAM
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m examples.lift_pot
```

## Documentation

| Topic | Resources |
|:--|:--|
| Core interfaces | [Architecture](docs/architecture.md) · [Joint action schema](docs/action_schema.md) |
| Simulation | [Standalone robosuite benchmark](scripts/robosuite/README.md) · [RoboTwin and world model configuration](docs/configuration.md) |
| Training and evaluation | [Experiment protocol](docs/experiment_protocol.md) · [Reproducibility guide](docs/reproducibility.md) |
| Implementation | [Learned verifier](cowam/learned/) · [Selectors](cowam/selectors/) · [Experiment scripts](scripts/experiments/) |

## Development

Install the optional dependencies for training, visualization, and testing:

```bash
python -m pip install -e ".[all]"
python -m pytest -q
```

## Citation

```bibtex
@misc{liu2026cowam,
  title         = {{CoWAM}: Coordination Contracts for {Multi-Robot Manipulation} with {World Action Models}},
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
