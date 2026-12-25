"""Generate publication-grade single-column vector PDF figures (ACM/IEEE TPAMI style).

Design principles:
- Exact single-column width (3.35 in) matching acmart sigconf \\columnwidth (~3.33 in)
  so figures render at 1:1 scale with zero font shrinking.
- Serif typography (Times New Roman / STIX), colorblind-safe Okabe-Ito palette.
- Clean top/right spine removal, shared top legends where appropriate, zero text overlap.
- Ground-up academic framing (no incremental "baseline vs. v2" draft language).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work" if (ROOT / "work").exists() else ROOT
RESULTS = ROOT / "results_v2"
FIG_DIR = RESULTS / "figures"
REPORT_FIG_DIR = ROOT / "report" / "figures"

COL_W = 3.35  # ACM sigconf single-column width in inches

# Academic Okabe-Ito / Nature-inspired colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#882255"
C_GOLD = "#E69F00"
C_SKY = "#56B4E9"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"
C_DARK = "#0F172A"

CAT_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]


def set_pub_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 7.5,
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.3,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.3,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#0F172A",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": "#CBD5E1",
            "grid.linewidth": 0.4,
            "grid.alpha": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def style_ax(ax, grid_axis="both"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.55, zorder=0)
    ax.set_axisbelow(True)


def draw_cov_ellipse(ax, x, y, color, n_std=2.0):
    if len(x) < 3:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-6))
    ell = Ellipse(
        xy=(np.mean(x), np.mean(y)),
        width=w,
        height=h,
        angle=theta,
        facecolor=color,
        alpha=0.11,
        edgecolor=color,
        linewidth=0.75,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(ell)


def fig1_pipeline():
    """Single-column vertical unified architecture diagram."""
    fig, ax = plt.subplots(figsize=(COL_W, 3.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 114)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#FFFFFF", ec=C_SLATE, tc=C_DARK, lw=0.85, tfs=6.8, sfs=5.8):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.8",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=tc, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=sfs, color="#475569", zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=tc, zorder=4)

    def arrow(x1, y1, x2, y2, color=C_SLATE, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.6,head_width=2.1",
            color=color, linewidth=0.85, zorder=2,
        )
        ax.add_patch(arr)

    # Top shared backbone band
    box(3, 98, 36, 13.5, "Input Image", "224×224 RGB\nZero-Leak Split", fc="#F8FAFC", ec=C_SLATE)
    box(46, 98, 51, 13.5, "Frozen DINOv2 (ViT-S/14)", "Global CLS (384-D) + 16×16 Patches", fc="#E0F2FE", ec=C_BLUE, tc=C_BLUE, lw=1.0)
    arrow(39.6, 104.7, 45.4, 104.7, C_DARK)

    # Task 1 container (Middle)
    ax.add_patch(FancyBboxPatch((1.5, 61.5), 97, 30.5, boxstyle="round,pad=0.35,rounding_size=2.2",
                                facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.7, linestyle="--", zorder=0))
    ax.text(4.0, 89.0, "Task 1: Unsupervised Image Clustering (600 images, 6 classes)",
            fontsize=6.6, fontweight="bold", color=C_BLUE, va="center")

    box(4, 73.5, 43, 12.0, "Spherical PCA", "L2 → PCA-d → L2 (d=64/16)", fc="white", ec=C_BLUE)
    box(53, 73.5, 43, 12.0, "Auto K-Selection", "K ∈ [2..10]: Sil, DB, CH Peak", fc="white", ec=C_BLUE)
    box(4, 63.5, 43, 8.2, "Multi-Family Clustering", "K-means++ / Ward / Spectral / GMM", fc="white", ec=C_BLUE, sfs=5.4)
    box(53, 63.5, 43, 8.2, "Post-Hoc Evaluation", "ARI = NMI = ACC = 1.000", fc="#DBEAFE", ec=C_BLUE, tc=C_BLUE, sfs=5.7)

    arrow(62, 97.6, 25.5, 86.2, C_BLUE, rad=0.10)
    arrow(47.6, 79.5, 52.4, 79.5, C_BLUE)
    arrow(74.5, 73.1, 25.5, 72.1, C_BLUE, rad=0.05)
    arrow(47.6, 67.6, 52.4, 67.6, C_BLUE)

    # Task 2 container (Bottom)
    ax.add_patch(FancyBboxPatch((1.5, 1.8), 97, 56.0, boxstyle="round,pad=0.35,rounding_size=2.2",
                                facecolor="#FFF7ED", edgecolor="#FDBA74", linewidth=0.7, linestyle="--", zorder=0))
    ax.text(4.0, 54.8, "Task 2: Industrial Anomaly Detection (hazelnut & zipper, 102 test)",
            fontsize=6.6, fontweight="bold", color=C_ORANGE, va="center")

    # Left sub-track: Supervised
    ax.text(25.5, 49.5, "Supervised Regime (CLS)", fontsize=6.2, fontweight="bold", color=C_ORANGE, ha="center")
    box(4, 36.5, 43, 11.2, "L2-Norm CLS (384-D)", "Train Good + Defective", fc="white", ec=C_ORANGE)
    box(4, 21.5, 43, 11.8, "5-Fold CV Linear SVM", "Tune C & OOF F1-Margin τ*", fc="white", ec=C_ORANGE)
    box(4, 4.5, 43, 12.8, "Supervised Output", "Macro AUC=1.000, F1=1.000\n(Zero FP / Zero FN)", fc="#FFEDD5", ec=C_ORANGE, tc=C_ORANGE, sfs=5.5)

    arrow(72, 97.6, 25.5, 48.2, C_ORANGE, rad=-0.06)
    arrow(25.5, 36.0, 25.5, 33.8, C_ORANGE)
    arrow(25.5, 21.0, 25.5, 17.8, C_ORANGE)

    # Right sub-track: Normal-Only
    ax.text(74.5, 49.5, "Normal-Only Regime (Patches)", fontsize=6.2, fontweight="bold", color=C_TEAL, ha="center")
    box(53, 36.5, 43, 11.2, "Residual 3×3 Pooling", "16×16 Normal Train Patches", fc="white", ec=C_TEAL)
    box(53, 21.5, 43, 11.8, "Greedy Coreset (2,048)", "k-Center Minimax (-50% Mem)", fc="white", ec=C_TEAL)
    box(53, 4.5, 43, 12.8, "PatchCore Output", "Macro AUC=0.988, F1=0.933\n+ 16×16 Defect Heatmap", fc="#D1FAE5", ec=C_TEAL, tc=C_TEAL, sfs=5.5)

    arrow(84, 97.6, 74.5, 48.2, C_TEAL, rad=-0.04)
    arrow(74.5, 36.0, 74.5, 33.8, C_TEAL)
    arrow(74.5, 21.0, 74.5, 17.8, C_TEAL)

    # Dashed late fusion link between branches
    arr_fuse = FancyArrowPatch(
        (52.5, 27.4), (47.5, 27.4),
        arrowstyle="-|>,head_length=3.0,head_width=1.8",
        color=C_PURPLE, linewidth=0.8, linestyle="--", zorder=3,
    )
    ax.add_patch(arr_fuse)
    ax.text(50.0, 30.2, "Late\nFusion", fontsize=5.1, color=C_PURPLE, ha="center", va="center", fontweight="bold")

    fig.savefig(FIG_DIR / "fig1-pipeline.pdf")
    plt.close(fig)


def fig2_task1_embedding(metrics, cache):
    """Single-column 2-row figure: top 1x2 t-SNE, bottom full-width Silhouette profile."""
    classes = metrics["cluster"]["category_order"]
    y_true = cache["t1_y_true"]
    tsne_hog = cache["t1_tsne_hog"]
    tsne_dino = cache["t1_tsne_dino"]
    sil_dino = cache["t1_sil_dino"]
    sil_hog = cache["t1_sil_hog"]

    fig = plt.figure(figsize=(COL_W, 4.15), layout="constrained")
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.15])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    for ax, emb, title in (
        (ax_a, tsne_hog, "(a) HOG+RGB (t-SNE)"),
        (ax_b, tsne_dino, "(b) DINOv2 PCA-64"),
    ):
        for i, cname in enumerate(classes):
            m = y_true == i
            ax.scatter(
                emb[m, 0], emb[m, 1], s=7.5, alpha=0.82, color=CAT_COLORS[i],
                edgecolors="white", linewidths=0.2, label=cname, zorder=3,
            )
            draw_cov_ellipse(ax, emb[m, 0], emb[m, 1], CAT_COLORS[i], n_std=2.0)
        ax.set_title(title, pad=3)
        ax.set_xlabel("t-SNE Dim 1")
        if ax is ax_a:
            ax.set_ylabel("t-SNE Dim 2")
        style_ax(ax)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center",
        ncol=3, frameon=False, handletextpad=0.25, columnspacing=0.8, markerscale=1.3,
    )

    # Panel (c): Silhouette profile
    y_pos = 0
    yticks, ylabels = [], []
    for i, cname in enumerate(classes):
        vals = np.sort(sil_dino[y_true == i])
        y_end = y_pos + len(vals)
        ax_c.fill_betweenx(
            np.arange(y_pos, y_end), 0, vals,
            facecolor=CAT_COLORS[i], edgecolor="none", alpha=0.86, zorder=3,
        )
        hog_mean_i = float(np.mean(sil_hog[y_true == i]))
        ax_c.scatter([hog_mean_i], [y_pos + len(vals) / 2], color=C_DARK, marker="D", s=14, zorder=5,
                     label="HOG+RGB cluster mean" if i == 0 else None)
        yticks.append(y_pos + len(vals) / 2)
        ylabels.append(cname)
        y_pos = y_end + 16

    mean_dino = float(np.mean(sil_dino))
    mean_hog = float(np.mean(sil_hog))
    ax_c.axvline(mean_dino, color=C_BLUE, linestyle="-", linewidth=1.0, zorder=4, label=f"DINOv2 mean ({mean_dino:.3f})")
    ax_c.axvline(mean_hog, color=C_DARK, linestyle="--", linewidth=0.9, zorder=4, label=f"HOG+RGB mean ({mean_hog:.3f})")
    ax_c.set_yticks(yticks, ylabels)
    ax_c.set_xlim(0.0, 1.02)
    ax_c.set_xlabel("Silhouette Coefficient")
    ax_c.set_title("(c) Per-Cluster Silhouette Profile (DINOv2 vs. HOG+RGB)", pad=3)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.92, fontsize=5.8)
    style_ax(ax_c, grid_axis="x")

    fig.savefig(FIG_DIR / "fig2-task1-embedding.pdf")
    plt.close(fig)


def fig3_task1_ablation(metrics, cache):
    """Single-column 3x1 vertical stack for maximum legibility."""
    k_dino = metrics["cluster"]["k_sweep"]["dino"]
    k_hog = metrics["cluster"]["k_sweep"]["hog"]
    pca_ab = metrics["cluster"]["pca_ablation"]
    stab = metrics["cluster"]["stability"]

    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 5.05), layout="constrained")

    # (a) Unsupervised K-Selection
    ax = axes[0]
    ks = [x["k"] for x in k_dino]
    ax.axvspan(5.65, 6.35, color="#DBEAFE", alpha=0.75, zorder=0)
    l1, = ax.plot(ks, [x["silhouette"] for x in k_dino], "-o", color=C_BLUE, lw=1.25, ms=3.2, label="DINOv2 Sil (↑)")
    l2, = ax.plot(ks, [x["silhouette"] for x in k_hog], "-s", color=C_GRAY, lw=1.05, ms=2.8, label="HOG+RGB Sil (↑)")
    ax.set_xlabel("Candidate Cluster Count ($K$)")
    ax.set_ylabel("Silhouette", color=C_BLUE)
    ax.set_xticks(ks)
    ax.set_ylim(0.20, 0.88)
    style_ax(ax)

    ax2 = ax.twinx()
    l3, = ax2.plot(ks, [x["davies_bouldin"] for x in k_dino], "--^", color=C_ORANGE, lw=1.05, ms=3.0, label="DINOv2 DB (↓)")
    ax2.set_ylabel("Davies-Bouldin", color=C_ORANGE)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_ORANGE)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    ax2.set_ylim(0.25, 2.05)

    ax.annotate("Peak $K=6$\nSil=0.765, DB=0.413", xy=(6, 0.765), xytext=(6.65, 0.76),
                fontsize=5.9, fontweight="bold", color=C_DARK,
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.65))
    ax.legend(handles=[l1, l2, l3], loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.7)
    ax.set_title("(a) Unsupervised $K$-Selection ($K=2\\ldots 10$)", pad=3)

    # (b) PCA Dimensionality Ablation
    ax = axes[1]
    dims = [x["dim"] for x in pca_ab]
    xpos = np.arange(len(dims))
    sils = [x["silhouette"] for x in pca_ab]
    evrs = [x["explained_variance"] for x in pca_ab]
    aris = [x["ari"] for x in pca_ab]
    ax.plot(xpos, evrs, "-s", color=C_TEAL, lw=1.15, ms=3.0, label="Cum. Variance")
    ax.plot(xpos, sils, "-o", color=C_BLUE, lw=1.25, ms=3.2, label="Silhouette")
    ax.plot(xpos, aris, ":d", color=C_ORANGE, lw=1.15, ms=3.0, label="ARI (Post-Hoc)")
    ax.axvspan(2.6, 5.4, color="#ECFDF5", alpha=0.82, zorder=0)
    ax.set_xticks(xpos, [str(d) for d in dims])
    ax.set_xlabel("PCA Subspace Dimension ($d$)")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0.38, 1.07)
    ax.text(4.0, 0.56, "Balanced zone\n$d\\in[16,64]$, ARI=1.000", ha="center", fontsize=5.9, color=C_TEAL, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.7)
    ax.set_title("(b) PCA Dimensionality Trade-Off", pad=3)
    style_ax(ax)

    # (c) 30-Seed Single-Init Stability & Whitening Ablation
    ax = axes[2]
    labels_c = ["HOG+RGB\n(n_init=1)", "DINOv2\nPCA-64", "DINOv2\nPCA-16", "DINOv2\nWhitened"]
    means_c = [
        stab["HOG+RGB"]["ari_mean"],
        stab["DINOv2-PCA64"]["ari_mean"],
        stab["DINOv2-PCA16"]["ari_mean"],
        metrics["cluster"]["methods"]["DINOv2 (PCA-64 White) / K-means"]["ari"],
    ]
    stds_c = [
        stab["HOG+RGB"]["ari_std"],
        stab["DINOv2-PCA64"]["ari_std"],
        stab["DINOv2-PCA16"]["ari_std"],
        0.0,
    ]
    colors_c = [C_GRAY, C_BLUE, C_TEAL, C_ORANGE]
    bars = ax.bar(np.arange(4), means_c, yerr=stds_c, capsize=2.8, color=colors_c, edgecolor="#334155", linewidth=0.55, width=0.54, zorder=3)
    notes = ["24/30\nopt.", "30/30\nopt.", "30/30\nopt.", "Noise\namplified"]
    for b, val, note in zip(bars, means_c, notes):
        ax.text(b.get_x() + b.get_width() / 2, min(val + 0.03, 1.03), f"{val:.3f}",
                ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=C_DARK)
        ax.text(b.get_x() + b.get_width() / 2, val * 0.45, note,
                ha="center", va="center", fontsize=5.7, color="white" if val > 0.55 else C_DARK, fontweight="bold")
    ax.set_xticks(np.arange(4), labels_c)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("ARI (30 Seeds)")
    ax.set_title("(c) Single-Init Stability & Whitening Ablation", pad=3)
    style_ax(ax, grid_axis="y")

    fig.savefig(FIG_DIR / "fig3-task1-ablation.pdf")
    plt.close(fig)


def fig4_task1_confusion(metrics):
    """Single-column 2x1 vertical pair (or crisp 1x2) for Task 1 confusion & cosine similarity."""
    classes = metrics["cluster"]["category_order"]
    cm = np.asarray(metrics["cluster"]["methods"]["DINOv2 (PCA-64) / K-means"]["confusion_matrix"])
    inter_cos = np.asarray(metrics["cluster"]["inter_class_cosine"])
    intra_cos = np.asarray(metrics["cluster"]["intra_class_cosine"])
    sim_mat = inter_cos.copy()
    np.fill_diagonal(sim_mat, intra_cos)

    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.35), layout="constrained")

    # (a) Confusion Matrix
    ax = axes[0]
    im1 = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(6), classes, rotation=25, ha="right")
    ax.set_yticks(range(6), classes)
    ax.set_xlabel("Matched Cluster")
    ax.set_ylabel("True Category")
    ax.set_title("(a) Hungarian-Aligned Confusion Matrix", pad=4)
    for (r, c), v in np.ndenumerate(cm):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=6.5,
                fontweight="bold" if v > 0 else "normal",
                color="white" if v > 50 else "#64748B")
    cbar1 = fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)
    cbar1.ax.tick_params(labelsize=6.0)

    # (b) Intra-Class Cohesion & Inter-Class Cosine
    ax = axes[1]
    im2 = ax.imshow(sim_mat, cmap="RdBu_r", vmin=-0.45, vmax=1.0)
    ax.set_xticks(range(6), classes, rotation=25, ha="right")
    ax.set_yticks(range(6), classes)
    ax.set_xlabel("Category")
    ax.set_ylabel("Category")
    ax.set_title("(b) Intra-Class Cohesion (Diag) & Inter-Class Cosine", pad=4)
    for (r, c), v in np.ndenumerate(sim_mat):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.0,
                fontweight="bold" if r == c else "normal",
                color="white" if v > 0.62 or v < -0.35 else C_DARK)
    cbar2 = fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)
    cbar2.ax.tick_params(labelsize=6.0)

    fig.savefig(FIG_DIR / "fig4-task1-confusion.pdf")
    plt.close(fig)


def fig5_task2_roc_pr(metrics):
    """Single-column 2x2 ROC & PR grid with shared top legend."""
    fig, axes = plt.subplots(2, 2, figsize=(COL_W, 3.65), layout="constrained")
    model_styles = [
        ("HOG+RGB / SVM", C_GRAY, "--", 1.0),
        ("Patch NN (Baseline)", C_GOLD, "-.", 1.15),
        ("PatchCore (+Coreset)", C_TEAL, "-", 1.3),
        ("DINOv2 / Global-Local Fusion", C_PURPLE, ":", 1.3),
        ("DINOv2 / SVM (OOF-Calib)", C_BLUE, "-", 1.45),
    ]
    short_labels = {
        "HOG+RGB / SVM": "HOG+RGB SVM",
        "Patch NN (Baseline)": "Random Patch NN",
        "PatchCore (+Coreset)": "PatchCore (Coreset)",
        "DINOv2 / Global-Local Fusion": "Global-Local Fusion",
        "DINOv2 / SVM (OOF-Calib)": "DINOv2 SVM (OOF)",
    }

    for col, group in enumerate(("hazelnut", "zipper")):
        gm = metrics["anomaly"][group]["metrics"]
        # Row 0: ROC
        ax = axes[0, col]
        ax.plot([0, 1], [0, 1], color="#CBD5E1", linestyle=":", lw=0.75)
        for mname, color, ls, lw in model_styles:
            m = gm[mname]
            ax.plot(m["fpr"], m["tpr"], color=color, linestyle=ls, lw=lw,
                    label=short_labels[mname] if col == 0 else None)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xlabel("FPR")
        if col == 0:
            ax.set_ylabel("TPR")
        ax.set_title(f"({'a' if col == 0 else 'b'}) {group.capitalize()} ROC", pad=3)
        # Concise AUC callout box
        auc_txt = (
            f"SVM: {gm['DINOv2 / SVM (OOF-Calib)']['auc']:.3f}\n"
            f"Coreset: {gm['PatchCore (+Coreset)']['auc']:.3f}\n"
            f"HOG: {gm['HOG+RGB / SVM']['auc']:.3f}"
        )
        ax.text(0.96, 0.06, auc_txt, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=5.4, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.9))
        style_ax(ax)

        # Row 1: PR
        ax = axes[1, col]
        for mname, color, ls, lw in model_styles:
            m = gm[mname]
            ax.plot(m["pr_recall"], m["pr_precision"], color=color, linestyle=ls, lw=lw)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0.18, 1.06)
        ax.set_xlabel("Recall")
        if col == 0:
            ax.set_ylabel("Precision")
        ax.set_title(f"({'c' if col == 0 else 'd'}) {group.capitalize()} PR", pad=3)
        ap_txt = (
            f"SVM AP: {gm['DINOv2 / SVM (OOF-Calib)']['ap']:.3f}\n"
            f"Coreset: {gm['PatchCore (+Coreset)']['ap']:.3f}\n"
            f"HOG: {gm['HOG+RGB / SVM']['ap']:.3f}"
        )
        ax.text(0.04, 0.06, ap_txt, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=5.4, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", alpha=0.9))
        style_ax(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center",
        ncol=2, frameon=False, handletextpad=0.35, columnspacing=0.8,
    )

    fig.savefig(FIG_DIR / "fig5-task2-roc-pr.pdf")
    plt.close(fig)


def fig6_task2_scores(metrics, cache):
    """Single-column 2x1 vertical stack of SVM decision score distributions."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.65), layout="constrained")
    rng = np.random.default_rng(2026)

    for idx, group in enumerate(("hazelnut", "zipper")):
        ax = axes[idx]
        y_te = cache[f"t2_{group}_y_te"]
        paths = [str(p) for p in cache[f"t2_{group}_paths"]]
        sc_cal = cache[f"t2_{group}_sc_svm_cal"]
        thr_cal = float(cache[f"t2_{group}_thr_svm_cal"][0])

        for cls_val, y_pos, col, lbl in (
            (0, 0.0, C_BLUE, "Normal"),
            (1, 1.0, C_ORANGE, "Anomaly"),
        ):
            vals = sc_cal[y_te == cls_val]
            vp = ax.violinplot([vals], positions=[y_pos], vert=False, widths=0.48,
                               showmeans=False, showmedians=True, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor(col)
                body.set_edgecolor(col)
                body.set_alpha(0.22)
            vp["cmedians"].set_color(col)
            vp["cmedians"].set_linewidth(1.2)

            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(vals, y_pos + jitter, s=13, color=col, alpha=0.85,
                       edgecolors="white", linewidths=0.25, zorder=4, label=lbl)

        ax.axvline(0.0, color=C_GRAY, linestyle="--", lw=1.0, zorder=3, label="Zero thr $\\tau=0$")
        ax.axvline(thr_cal, color=C_TEAL, linestyle="-", lw=1.35, zorder=5,
                   label=f"OOF $\\tau^*={thr_cal:+.3f}$")

        max_norm = float(sc_cal[y_te == 0].max())
        min_bad = float(sc_cal[y_te == 1].min())
        if min_bad > max_norm:
            ax.axvspan(max_norm, min_bad, color="#ECFDF5", alpha=0.82, zorder=0)

        if group == "zipper":
            i021 = paths.index("zipper/test/021.png")
            s021 = float(sc_cal[i021])
            ax.scatter([s021], [1.0], s=42, facecolors="none", edgecolors=C_DARK, linewidths=1.2, zorder=6)
            ax.annotate(
                f"zipper/021.png ({s021:+.3f})\nDetected under OOF $\\tau^*$",
                xy=(s021, 1.0), xytext=(s021 + 0.58, 0.38),
                fontsize=5.7, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.22", fc="#FEF9C3", ec=C_GOLD, lw=0.65),
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.8, connectionstyle="arc3,rad=-0.16"),
                zorder=7,
            )

        ax.set_yticks([0.0, 1.0], ["Normal", "Anomaly"])
        if idx == 1:
            ax.set_xlabel("DINOv2 Linear SVM Decision Score")
        ax.set_title(f"({'a' if idx == 0 else 'b'}) {group.capitalize()} Test Score Separation & OOF Threshold", pad=3)
        ax.legend(loc="lower right" if idx == 0 else "upper left", frameon=True,
                  facecolor="white", edgecolor="#CBD5E1", fontsize=5.6, ncol=2)
        style_ax(ax, grid_axis="x")

    fig.savefig(FIG_DIR / "fig6-task2-scores.pdf")
    plt.close(fig)


def fig7_task2_localization(cache):
    """Single-column 4x2 grid (Left col: Hazelnut, Right col: Zipper) for crisp defect visibility."""
    fig, axes = plt.subplots(4, 2, figsize=(COL_W, 5.15), layout="constrained")

    with ZipFile(WORK / "Image_Anomaly_Detection.zip") as zf:
        for col, group in enumerate(("hazelnut", "zipper")):
            y_te = cache[f"t2_{group}_y_te"]
            paths = [str(p) for p in cache[f"t2_{group}_paths"]]
            pmaps = cache[f"t2_{group}_patch_maps"]
            scores = cache[f"t2_{group}_sc_patch_opt"]

            norm_idx = np.where(y_te == 0)[0]
            bad_idx = np.where(y_te == 1)[0]

            sel_norm = norm_idx[np.argsort(scores[norm_idx])[len(norm_idx) // 2]]
            bad_sorted = bad_idx[np.argsort(scores[bad_idx])[::-1]]

            if group == "zipper":
                i021 = paths.index("zipper/test/021.png")
                chosen_bad = [bad_sorted[0], bad_sorted[4], i021]
            else:
                chosen_bad = [bad_sorted[0], bad_sorted[4], bad_sorted[9]]

            chosen = [sel_norm] + chosen_bad
            vmax = float(np.percentile(pmaps[bad_idx], 99.5))
            vmin = float(np.percentile(pmaps[norm_idx], 50.0))

            for row, idx in enumerate(chosen):
                ax = axes[row, col]
                rel_path = paths[idx]
                zip_member = f"Image_Anomaly_Detection/{rel_path}"
                img = Image.open(io.BytesIO(zf.read(zip_member))).convert("RGB").resize((224, 224))
                img_np = np.asarray(img)

                amap = zoom(pmaps[idx].astype(np.float32), 224 / 16.0, order=3)
                amap = gaussian_filter(amap, sigma=6.0)
                amap_norm = np.clip((amap - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)

                ax.imshow(img_np)
                ax.imshow(amap_norm, cmap="inferno", alpha=0.48 * np.clip(amap_norm * 1.4, 0.0, 1.0), vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])

                fname = rel_path.split("/")[-1]
                is_bad = int(y_te[idx]) == 1
                tag = "Anomaly" if is_bad else "Normal"
                border_col = C_ORANGE if is_bad else C_TEAL
                for sp in ax.spines.values():
                    sp.set_edgecolor(border_col)
                    sp.set_linewidth(1.3)
                extra = " (Subtle)" if rel_path == "zipper/test/021.png" else ""
                ax.set_title(f"{group}/{fname}{extra}\n{tag} | s={scores[idx]:.3f}",
                             fontsize=6.1, color=C_DARK, pad=2.5)

    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.025, pad=0.02, aspect=32)
    cbar.set_label("Normalized Patch Anomaly Intensity", fontsize=6.6)
    cbar.ax.tick_params(labelsize=5.8)

    fig.savefig(FIG_DIR / "fig7-task2-localization.pdf")
    plt.close(fig)


def fig8_task2_ablation(metrics):
    """Single-column 2x1 vertical stack for Task 2 supervised & normal-only ablations."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.85), layout="constrained")
    w = 0.25

    # (a) Supervised Detection Comparison
    sup_models = [
        ("HOG+RGB / SVM", "HOG+RGB\nSVM"),
        ("DINOv2 / SVM (Fixed)", "DINOv2 SVM\n($\\tau=0$)"),
        ("DINOv2 / Global-Local Fusion", "Global-Local\nFusion"),
        ("DINOv2 / SVM (OOF-Calib)", "DINOv2 SVM\n(OOF $\\tau^*$)"),
    ]
    ax = axes[0]
    x = np.arange(len(sup_models))
    h_vals = [metrics["anomaly"]["hazelnut"]["metrics"][m]["f1"] for m, _ in sup_models]
    z_vals = [metrics["anomaly"]["zipper"]["metrics"][m]["f1"] for m, _ in sup_models]
    m_vals = [metrics["anomaly"]["macro"][m]["f1"] for m, _ in sup_models]

    b1 = ax.bar(x - w, h_vals, w, label="Hazelnut $F_1$", color=C_BLUE, edgecolor="#334155", lw=0.5, zorder=3)
    b2 = ax.bar(x, z_vals, w, label="Zipper $F_1$", color=C_ORANGE, edgecolor="#334155", lw=0.5, zorder=3)
    b3 = ax.bar(x + w, m_vals, w, label="Macro $F_1$", color=C_TEAL, edgecolor="#334155", lw=0.5, zorder=3)

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=5.3, color=C_DARK)

    ax.set_xticks(x, [lbl for _, lbl in sup_models])
    ax.set_ylim(0.35, 1.13)
    ax.set_ylabel("$F_1$ Score")
    ax.set_title("(a) Supervised Detection Variants", pad=3)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.7, ncol=3)
    style_ax(ax, grid_axis="y")

    # (b) Normal-Only PatchCore Component Ablation
    unsup_models = [
        ("Patch NN (Baseline)", "Rand-4096\nPatch NN"),
        ("PatchCore (+ResPool)", "+ResPool\n(4,096)"),
        ("PatchCore (+Coreset)", "+Coreset\n(2,048)"),
        ("PatchCore-Opt (Normal-Only)", "+Reweight\n& LOIO"),
    ]
    ax = axes[1]
    x = np.arange(len(unsup_models))
    h_u = [metrics["anomaly"]["hazelnut"]["metrics"][m]["f1"] for m, _ in unsup_models]
    z_u = [metrics["anomaly"]["zipper"]["metrics"][m]["f1"] for m, _ in unsup_models]
    ap_u = [metrics["anomaly"]["macro"][m]["ap"] for m, _ in unsup_models]

    b1 = ax.bar(x - w, h_u, w, label="Hazelnut $F_1$", color=C_BLUE, edgecolor="#334155", lw=0.5, zorder=3)
    b2 = ax.bar(x, z_u, w, label="Zipper $F_1$", color=C_ORANGE, edgecolor="#334155", lw=0.5, zorder=3)
    b3 = ax.bar(x + w, ap_u, w, label="Macro AP", color=C_PURPLE, edgecolor="#334155", lw=0.5, zorder=3)

    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=5.3, color=C_DARK)

    ax.set_xticks(x, [lbl for _, lbl in unsup_models])
    ax.set_ylim(0.73, 1.06)
    ax.set_ylabel("Score ($F_1$ / AP)")
    ax.set_title("(b) Normal-Only PatchCore Component Ablation", pad=3)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.7, ncol=3)
    style_ax(ax, grid_axis="y")

    fig.savefig(FIG_DIR / "fig8-task2-ablation.pdf")
    plt.close(fig)


def main():
    set_pub_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Optional sync if report/figures exists
    metrics = json.loads((RESULTS / "metrics_v2.json").read_text(encoding="utf-8"))
    cache = np.load(RESULTS / "plot_cache.npz", allow_pickle=False)

    fig1_pipeline()
    fig2_task1_embedding(metrics, cache)
    fig3_task1_ablation(metrics, cache)
    fig4_task1_confusion(metrics)
    fig5_task2_roc_pr(metrics)
    fig6_task2_scores(metrics, cache)
    fig7_task2_localization(cache)
    fig8_task2_ablation(metrics)

    # Sync all 8 single-column vector PDFs to report/figures/
    import shutil
    if REPORT_FIG_DIR.parent.exists():
        REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
        for pdf in sorted(FIG_DIR.glob("fig*.pdf")):
            shutil.copy2(pdf, REPORT_FIG_DIR / pdf.name)
    print("Generated and synced all 8 single-column publication-grade PDF figures.")


if __name__ == "__main__":
    main()
