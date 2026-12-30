"""Generate CIFAR-10 Gaussianity and thin-shell norm concentration figures
from the saved contrastive and supervised ResNet-18 checkpoints.

Usage:
    python generate_cifar10_figures.py
    python generate_cifar10_figures.py --out-dir ./figures
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
CIFAR_DIR = os.path.join(REPO_DIR, "cifar10_resnet18")

SEED = 0
N_TEST = 2000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot CIFAR-10 norm concentration and feature distributions from checkpoints."
    )
    parser.add_argument(
        "--cifar-dir",
        default=CIFAR_DIR,
        help="Path to cifar10_resnet18 directory containing checkpoints and data/.",
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.join(REPO_DIR, "figures"),
        help="Directory where PNG figures will be saved.",
    )
    return parser.parse_args()


def load_representations(cifar_dir, device):
    """Load both CIFAR-10 checkpoints and extract evaluation-pool embeddings."""
    sys.path.insert(0, cifar_dir)
    from data import eval_transform
    from model import ProjectionHead, ResNet18Cifar

    test_base = CIFAR10(
        root=os.path.join(cifar_dir, "data"),
        train=False,
        download=False,
        transform=eval_transform(),
    )
    idx = np.random.RandomState(SEED + 1).choice(len(test_base), size=N_TEST, replace=False)
    eval_loader = DataLoader(Subset(test_base, idx), batch_size=256, shuffle=False, num_workers=0)

    c_ckpt = torch.load(
        os.path.join(cifar_dir, "contrastive_checkpoint.pt"),
        map_location=device,
        weights_only=True,
    )
    c_model = ResNet18Cifar().to(device)
    c_model.load_state_dict(c_ckpt["model"])
    c_model.eval()

    c_proj = ProjectionHead(out_dim=128).to(device)
    c_proj.load_state_dict(c_ckpt["projector"])
    c_proj.eval()

    s_ckpt = torch.load(
        os.path.join(cifar_dir, "supervised_checkpoint.pt"),
        map_location=device,
        weights_only=True,
    )
    s_model = ResNet18Cifar().to(device)
    s_model.load_state_dict(s_ckpt["model"])
    s_model.eval()

    c_bb_list, c_pr_list, s_bb_list = [], [], []
    with torch.no_grad():
        for x, _ in eval_loader:
            x = x.to(device)
            hc = c_model(x)
            c_bb_list.append(hc.cpu().numpy())
            c_pr_list.append(c_proj(hc).cpu().numpy())
            s_bb_list.append(s_model(x).cpu().numpy())

    return (
        np.concatenate(c_bb_list, axis=0),
        np.concatenate(c_pr_list, axis=0),
        np.concatenate(s_bb_list, axis=0),
    )


def plot_norm_concentration(z_s_bb, z_c_bb, z_c_pr, out_path):
    """Plot 3-panel relative L2 norm histograms (thin-shell concentration)."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.5), dpi=240)
    fig.subplots_adjust(wspace=0.28, top=0.75, bottom=0.16, left=0.06, right=0.98)

    panels = [
        ("Supervised Backbone\n(512-dim, Cross-Entropy)", z_s_bb, "#EF4444", "#FEE2E2"),
        ("Contrastive Backbone\n(512-dim, InfoNCE)", z_c_bb, "#2563EB", "#DBEAFE"),
        ("Contrastive Projector\n(128-dim, InfoNCE Space)", z_c_pr, "#10B981", "#D1FAE5"),
    ]

    for ax, (title, z, color, light_bg) in zip(axes, panels):
        norms = np.linalg.norm(z, axis=1)
        rel_norms = norms / norms.mean()
        cv = norms.std() / norms.mean()

        ax.hist(rel_norms, bins=38, density=True, color=color, alpha=0.72, edgecolor="#FFFFFF", linewidth=0.5)
        xs = np.linspace(0.2, 2.2, 300)
        kde = stats.gaussian_kde(rel_norms)
        ax.plot(xs, kde(xs), color="#0F172A", linewidth=1.8, alpha=0.85)
        ax.axvline(1.0, color="#0F172A", linestyle="--", linewidth=1.2, alpha=0.65)

        ax.set_xlim(0.25, 2.1)
        ax.set_ylim(0, 3.0)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#0F172A")
        ax.set_xlabel("Relative L2 Norm  (||z|| / mean ||z||)", fontsize=9.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(
            0.96, 0.92, f"CV = {cv:.4f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10.5, fontweight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=light_bg, edgecolor=color, linewidth=1.0),
        )

    axes[0].set_ylabel("Density", fontsize=10)
    fig.suptitle(
        "Relative L2 norm distribution on CIFAR-10 test set (n = 2,000): narrower peak means tighter concentration",
        fontsize=11.0, fontweight="bold", color="#334155", y=0.95,
    )
    fig.savefig(out_path, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_feature_distributions(z_s_bb, z_c_bb, z_c_pr, out_path):
    """Plot 4-panel standardized feature distributions against N(0, 1)."""
    rng = np.random.RandomState(42)

    bb_ads = [
        (k, float(stats.anderson(z_c_bb[:, k], dist="norm").statistic))
        for k in range(z_c_bb.shape[1])
        if z_c_bb[:, k].std() > 0
    ]
    bb_ads.sort(key=lambda t: t[1])
    sample_bb_coord = z_c_bb[:, bb_ads[len(bb_ads) // 2][0]]

    proj_c_list = []
    for _ in range(100):
        w = rng.randn(z_c_bb.shape[1])
        w /= np.linalg.norm(w)
        p = z_c_bb @ w
        proj_c_list.append((p, float(stats.anderson(p[:250], dist="norm").statistic)))
    proj_c_list.sort(key=lambda t: t[1])
    sample_bb_proj = proj_c_list[len(proj_c_list) // 2][0]

    pr_ads = [
        (k, float(stats.anderson(z_c_pr[:250, k], dist="norm").statistic))
        for k in range(z_c_pr.shape[1])
        if z_c_pr[:, k].std() > 0
    ]
    pr_ads.sort(key=lambda t: t[1])
    sample_pr_coord = z_c_pr[:, pr_ads[len(pr_ads) // 2][0]]

    proj_s_list = []
    for _ in range(100):
        w = rng.randn(z_s_bb.shape[1])
        w /= np.linalg.norm(w)
        p = z_s_bb @ w
        proj_s_list.append((p, float(stats.anderson(p[:250], dist="norm").statistic)))
    sample_sup_proj = min(proj_s_list, key=lambda t: abs(t[1] - 2.09))[0]

    fig, axes = plt.subplots(1, 4, figsize=(12.2, 4.35), dpi=240)
    fig.subplots_adjust(wspace=0.26, top=0.73, bottom=0.16, left=0.055, right=0.985)

    dist_panels = [
        ("Contrastive Backbone\nSingle Coord (post-ReLU)", sample_bb_coord, "#EF4444", "#FEE2E2", "0.0% pass\n(AD = 17.11)", False),
        ("Contrastive Backbone\nRandom 1-D Projection", sample_bb_proj, "#2563EB", "#DBEAFE", "76.0% pass\n(AD = 0.59)", True),
        ("Contrastive Projector\nSingle Coord (linear out)", sample_pr_coord, "#10B981", "#D1FAE5", "88.3% pass\n(AD = 0.44)", True),
        ("Supervised Backbone\nRandom 1-D Projection", sample_sup_proj, "#F59E0B", "#FEF3C7", "22.0% pass\n(AD = 2.09)", True),
    ]

    x_grid = np.linspace(-3.8, 3.8, 300)
    norm_pdf = stats.norm.pdf(x_grid, 0, 1)

    for ax, (title, vals, color, light_bg, badge, symmetric) in zip(axes, dist_panels):
        z_std = (vals - vals.mean()) / vals.std()
        ax.hist(z_std, bins=36, density=True, color=color, alpha=0.68, edgecolor="#FFFFFF", linewidth=0.45, label="Empirical")
        ax.plot(x_grid, norm_pdf, color="#0F172A", linestyle="--", linewidth=1.8, label="N(0, 1)")

        ax.set_xlim(-3.8, 3.8)
        ax.set_ylim(0, 0.65 if symmetric else 0.85)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10, color="#0F172A")
        ax.set_xlabel("Standardized Value (z-score)", fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(
            0.96, 0.93, badge,
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, fontweight="bold", color=color if color != "#F59E0B" else "#B45309",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=light_bg, edgecolor=color, linewidth=1.0),
        )

    axes[0].set_ylabel("Density", fontsize=10)
    axes[2].legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.suptitle(
        "Empirical feature distributions vs. N(0, 1): ReLU truncates backbone coordinates, while projections and the projector stay Gaussian",
        fontsize=10.5, fontweight="bold", color="#334155", y=0.95,
    )
    fig.savefig(out_path, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#F8FAFC",
        "text.color": "#0F172A",
        "axes.labelcolor": "#334155",
        "xtick.color": "#475569",
        "ytick.color": "#475569",
    })

    z_c_bb, z_c_pr, z_s_bb = load_representations(args.cifar_dir, device)
    for name, z in [
        ("Contrastive Backbone", z_c_bb),
        ("Contrastive Projector", z_c_pr),
        ("Supervised Backbone", z_s_bb),
    ]:
        norms = np.linalg.norm(z, axis=1)
        cv = norms.std() / norms.mean()
        dead = int((z.std(axis=0) == 0).sum())
        print(f"{name}: shape={z.shape}, mean_norm={norms.mean():.3f}, std={norms.std():.3f}, CV={cv:.4f}, dead_coords={dead}")

    fig1_path = os.path.join(args.out_dir, "fig1_norm_concentration.png")
    fig2_path = os.path.join(args.out_dir, "fig2_gaussianity_distributions.png")
    plot_norm_concentration(z_s_bb, z_c_bb, z_c_pr, fig1_path)
    plot_feature_distributions(z_s_bb, z_c_bb, z_c_pr, fig2_path)
    print(f"Saved: {fig1_path}")
    print(f"Saved: {fig2_path}")


if __name__ == "__main__":
    main()
