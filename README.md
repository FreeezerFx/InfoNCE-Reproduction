# InfoNCE Induces Gaussian Distribution: DD2610 Reproduction

DD2610 (Deep Learning, Advanced Course) reproducibility study by **Group 14** (David Alonso Alverborg & Magdalena Christiansson), based on the official repository for:

> **InfoNCE Induces Gaussian Distribution**  
> Roy Betser, Eyal Gofer, Meir Yossef Levi, Guy Gilboa (ICLR 2026 Oral)  
> [Paper (arXiv:2602.24012)](https://arxiv.org/abs/2602.24012) · [Project Webpage](https://rbetser.github.io/InfoNCE-induces-Gaussian-distribution/)

## Note on the Original Repository Instructions

The original repository's `README.md` instructed users to run `python run_single.py` for the synthetic Laplace experiment, but no file with that name exists in the repository; the actual script is named `run_single_laplace.py`. Because of this filename mismatch, we could not follow the original repository's instructions word for word and had to adjust the command to `python run_single_laplace.py` to run the experiment.

## Contents

**Original authors' experiment scripts (run unmodified):**
- `run_single_laplace.py`: linear InfoNCE encoder on synthetic Laplace(0, 1) data (runs on CPU).
- `run_single_gmm.py`: linear InfoNCE encoder on synthetic 25-component Gaussian-mixture data (runs on CPU).
- `cifar10_resnet18/train_contrastive.py`: CIFAR-10 contrastive ResNet-18 training with final Gaussianity diagnostics on both the 512-dim backbone and 128-dim projector spaces.
- `cifar10_resnet18/train_supervised.py`: matched CIFAR-10 supervised ResNet-18 baseline with final Gaussianity diagnostics on the 512-dim backbone space.
- `cifar10_resnet18/diagnostics.py`: shared Anderson-Darling (AD) and D'Agostino-Pearson (DP) normality diagnostics.

**Added for our reproduction analysis:**
- `generate_cifar10_figures.py`: loads the saved `contrastive_checkpoint.pt` and `supervised_checkpoint.pt` checkpoints to plot relative L2 norm histograms (thin-shell concentration) and standardized feature distributions against N(0, 1).

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

Packages: `numpy`, `scipy`, `torch`, `torchvision`, and `matplotlib` (for `generate_cifar10_figures.py`).

## Running the Experiments

Run the synthetic experiments from the repository root:

```bash
python run_single_laplace.py
python run_single_gmm.py
```

Run the CIFAR-10 experiments from inside `cifar10_resnet18/` so local imports resolve cleanly (we ran these on an NVIDIA RTX 5070 laptop GPU):

```bash
cd cifar10_resnet18
python train_contrastive.py
python train_supervised.py
```

The CIFAR-10 scripts automatically download CIFAR-10 into `cifar10_resnet18/data/` on first run and save checkpoints in the same directory:
- `cifar10_resnet18/contrastive_checkpoint.pt`
- `cifar10_resnet18/supervised_checkpoint.pt`

After both CIFAR-10 runs finish, generate the diagnostic plots from the repository root:

```bash
python generate_cifar10_figures.py
```

This writes `fig1_norm_concentration.png` and `fig2_gaussianity_distributions.png` to `./figures/` (configurable via `--out-dir`).

## Citation

```bibtex
@inproceedings{betser2026infonce,
  title={InfoNCE Induces Gaussian Distribution},
  author={Betser, Roy and Gofer, Eyal and Levi, Meir Yossef and Gilboa, Guy},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026},
  note={Oral presentation}
}
```
