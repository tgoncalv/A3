<div align="center">

# Improving Adversarial Robustness via Activation Amplification and Attenuation

<h3>ECCV 2026</h3>

<p align="center">
    <a href="https://tgoncalv.github.io/">Taïga Gonçalves</a><sup>1</sup>,
    <a href="https://hyongsong.work/">Yongsong Huang</a><sup>1</sup>,
    <a href="https://tomomiyazaki.github.io/">Tomo Miyazaki</a><sup>1</sup>,
    <a href="http://www.iic.ecei.tohoku.ac.jp/~machi/index-e.html">Shinichiro Omachi</a><sup>1</sup>
</p>

<sup>1</sup>Tohoku University

<a href="https://eccv.ecva.net/virtual/2026/poster/3522"><img src="https://img.shields.io/badge/ECCV-2026-005BBB?.svg" alt="ECCV 2026"></a>
&nbsp;&nbsp;<a href="https://arxiv.org/abs/2606.27784"><img src="https://img.shields.io/badge/arXiv-2606.27784-b31b1b.svg" alt="arXiv:2606.27784"></a>
&nbsp;&nbsp;<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>

</div>

---

Official implementation of **Improving Adversarial Robustness via Activation Amplification and Attenuation**.

A3 is a lightweight plug-in module for adversarial robustness. It learns to amplify and attenuate activations with a shared scaling mechanism, using amplification as a negative reference and attenuation for robust prediction.

## Installation

Create a Python 3.9 environment with conda:

```bash
conda create -n a3 python=3.9
conda activate a3
```

Then install the dependencies with:

```bash
pip install -r requirements.txt
```

Alternatively, you can use Poetry:

```bash
poetry install
```

## Configuration

Experiment YAML files live in `A3/cfg/` and follow this naming pattern:

```text
A3/cfg/{dataset}_{model}_{training_strategy}.yaml
```

Available values:

- `dataset`: `cifar10`, `cifar100`, `tinyimagenet`
- `model`: `resnet18`, `wideresnet3410`
- `training_strategy`: `AT`, `TRADES`, `MART`

## Training

Example:

```bash
./train.sh \
  --gpu 0 \
  --dataset cifar10 \
  --input /path/to/cifar10/ \
  --output output/ \
  --yaml ./A3/cfg/cifar10_resnet18_AT.yaml
```

Arguments:

- `--gpu`: GPU id exposed through `CUDA_VISIBLE_DEVICES`.
- `--dataset`: dataset name (`cifar10`, `cifar100`, or `tinyimagenet`).
- `--input`: path to the selected dataset.
- `--output`: directory where logs, samples, and checkpoints are written.
- `--yaml`: experiment configuration file.

## Evaluation

Example:

```bash
./test.sh \
  --gpu 0 \
  --dataset cifar10 \
  --input /path/to/cifar10/ \
  --output output/ \
  --yaml ./A3/cfg/cifar10_resnet18_AT.yaml
```

Arguments:

- `--gpu`: GPU id exposed through `CUDA_VISIBLE_DEVICES`.
- `--dataset`: dataset name (`cifar10`, `cifar100`, or `tinyimagenet`).
- `--input`: path to the selected dataset.
- `--output`: directory where logs and evaluation artifacts are written.
- `--yaml`: experiment configuration file.

Checkpoints are selected from the `resume_path` and `resume_epoch` fields in the YAML file. With the default `resume_epoch: -1`, evaluation loads the best checkpoint when available, otherwise it falls back to the latest numbered checkpoint.

## Pretrained Models

> 🚧 **WIP**: Pretrained weights are planned to be distributed through Hugging Face. 🚧

## Citation

```bibtex
@article{goncalves2026a3,
  title={Improving Adversarial Robustness via Activation Amplification and Attenuation},
  author={Gonçalves, Taïga and Huang, Yongsong and Miyazaki, Tomo and Omachi, Shinichiro},
  journal={arXiv preprint arXiv:2606.27784},
  year={2026}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
