"""Generate 3 publication-grade single-column vector PDF figures for Extension Task 2 (FinanceQA).

Uses 100% real data from FinanceQA/analysis/ (questions.csv, statistics.json, retrieval.json)
and matches the exact 3.35-inch Okabe-Ito serif style of Tasks 1-4.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COL_W = 3.35
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_TEAL = "#009E73"
C_PURPLE = "#882255"
C_GOLD = "#E69F00"
C_SLATE = "#475569"
C_GRAY = "#94A3B8"
C_DARK = "#0F172A"


def set_pub_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 7.4,
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.edgecolor": "#334155",
            "axes.labelcolor": C_DARK,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "grid.color": "#CBD5E1",
            "grid.linewidth": 0.4,
            "grid.alpha": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.55, zorder=0)
    ax.set_axisbelow(True)


def fig_ext2_arch():
    """Single-column vertical FinanceQA Agent system architecture diagram."""
    fig, ax = plt.subplots(figsize=(COL_W, 3.45))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 104)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#FFFFFF", ec=C_SLATE, tc=C_DARK, lw=0.85, tfs=5.8, sfs=4.85):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=1.8",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=tc, zorder=4)
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                    fontsize=sfs, color="#475569", linespacing=1.22, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=tfs, fontweight="bold", color=tc, zorder=4)

    def arrow(x1, y1, x2, y2, color=C_SLATE, rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.3,head_width=1.9",
            color=color, linewidth=0.85, zorder=2,
        )
        ax.add_patch(arr)

    # Top input
    box(3, 90, 94, 11.5, "Task Input (Isolated Per-Question Session)",
        "Company CIK + Available FY Ends + Question + Read-Only Guidance", fc="#F8FAFC", ec=C_SLATE)

    # Controller loop box
    ax.add_patch(FancyBboxPatch((1.5, 22.5), 97, 63, boxstyle="round,pad=0.3,rounding_size=2.0",
                                facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.7, linestyle="--", zorder=0))
    ax.text(3.5, 82.8, "Controlled Loop (B <= 7, 150 s)",
            fontsize=5.2, fontweight="bold", color=C_BLUE, va="center")

    box(13, 67, 81, 11.8, "LLM Decision Controller (gpt-6-luna)",
        "Select Whitelisted Tool Call or Submit Cited Final Answer", fc="#E0F2FE", ec=C_BLUE, tc=C_BLUE, lw=1.0)

    # Three tool pillars shifted right to leave a clean left feedback channel
    box(13, 40.5, 25.2, 19.2, "SQLite DB",
        "metrics / annual\n86,306 facts\nPeriod & unit check", fc="white", ec=C_TEAL, tc=C_TEAL, tfs=5.6, sfs=4.65)
    box(40.9, 40.5, 25.2, 19.2, "10-K FTS5",
        "search / read\n8,327 chunks\nPorter + rerank", fc="white", ec=C_ORANGE, tc=C_ORANGE, tfs=5.6, sfs=4.65)
    box(68.8, 40.5, 25.2, 19.2, "Calculator",
        "calculate\nSafe arithmetic\nYoY & pp diff", fc="white", ec=C_PURPLE, tc=C_PURPLE, tfs=5.6, sfs=4.65)

    # Guardrail bar
    box(13, 25.0, 81, 10.2, "Evidence Log & Citation Validator",
        "Block Cross-CIK / Raw SQL; Require >= 1 Valid Tool Evidence", fc="#FFF7ED", ec=C_ORANGE, tc=C_DARK, tfs=5.5, sfs=4.55)

    # Bottom output
    box(3, 2.0, 94, 15.8, "Frozen Predictions & Independent Evaluation",
        "SHA-256 Reproducibility Hash -> Local Qwen3-4B-Q4_K_M Judge\nTest Support Rate: 19/19 (100.0%: Palantir 10/10, Abbott 9/9)",
        fc="#D1FAE5", ec=C_TEAL, tc=C_TEAL, tfs=5.7, sfs=4.8)

    arrow(53.5, 89.5, 53.5, 79.3, C_DARK)
    arrow(36, 66.5, 25.6, 60.3, C_TEAL)
    arrow(53.5, 66.5, 53.5, 60.3, C_ORANGE)
    arrow(71, 66.5, 81.4, 60.3, C_PURPLE)
    arrow(25.6, 40.0, 36, 35.8, C_TEAL)
    arrow(53.5, 40.0, 53.5, 35.8, C_ORANGE)
    arrow(81.4, 40.0, 71, 35.8, C_PURPLE)

    # Clean feedback channel on the far left (x = 6.5)
    ax.plot([12.6, 6.2, 6.2], [30.1, 30.1, 72.9], color=C_BLUE, linewidth=0.85, zorder=2)
    arrow(6.2, 72.9, 12.6, 72.9, C_BLUE)
    ax.text(6.2, 51.5, "Tool\nobs.", fontsize=4.8, color=C_BLUE, ha="center", va="center",
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec="none"), zorder=5)

    arrow(53.5, 24.5, 53.5, 18.4, C_TEAL)

    fig.savefig(OUT / "ext2-fig1-arch.pdf")
    plt.close(fig)


def fig_ext2_tools_cost(stats, rows):
    """2-panel single-column real-data figure: tool usage & latency/tokens across runs."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.75), layout="constrained")

    # (a) Test-set tool call distribution & tool mix
    ax = axes[0]
    cd = stats["test_enhanced"]["call_distribution"]
    xs = [1, 2, 3, 4, 5]
    ys = [int(cd.get(str(k), 0)) for k in xs]
    bars = ax.bar(xs, ys, width=0.52, color=C_BLUE, edgecolor="#334155", linewidth=0.55, zorder=3)
    for b, v in zip(bars, ys):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, str(v),
                ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_DARK)

    # Real tool counts on test_enhanced (42 total: search=24, read=8, calculate=7, annual=3)
    t_rows = [r for r in rows if r["run"] == "test_enhanced"]
    t_search = sum(int(r["search"]) for r in t_rows)
    t_read = sum(int(r["read"]) for r in t_rows)
    t_calc = sum(int(r["calculate"]) for r in t_rows)
    t_annual = sum(int(r["annual"]) for r in t_rows)
    info = (
        f"Total calls: {t_search+t_read+t_calc+t_annual} (19 Qs)\n"
        f"search: {t_search} | read: {t_read}\n"
        f"calculate: {t_calc} | annual: {t_annual}"
    )
    ax.text(0.97, 0.94, info, transform=ax.transAxes, ha="right", va="top",
            fontsize=5.6, bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1"))
    ax.set_xticks(xs)
    ax.set_ylim(0, 9.8)
    ax.set_xlabel("Tool Calls per Question (Test Set)")
    ax.set_ylabel("Questions")
    ax.set_title("(a) Test Tool-Call Distribution & Breakdown", pad=3)
    style_ax(ax, grid_axis="y")

    # (b) Per-question latency & mean token usage across the 3 runs (real data from questions.csv)
    ax = axes[1]
    run_keys = ["train_base", "train_enhanced", "test_enhanced"]
    run_labels = ["Train Base\n(n=37)", "Train Enh.\n(n=37)", "Test Enh.\n(n=19)"]
    secs = [[float(r["seconds"]) for r in rows if r["run"] == rk] for rk in run_keys]
    mean_toks = [stats[rk]["mean_tokens"] / 1000.0 for rk in run_keys]

    pos = np.arange(3)
    bp = ax.boxplot(
        secs, positions=pos - 0.16, widths=0.26, patch_artist=True,
        showfliers=True,
        flierprops=dict(marker="o", markersize=2.5, markerfacecolor=C_SLATE, markeredgecolor="none", alpha=0.6),
        medianprops=dict(color=C_DARK, linewidth=1.1),
        whiskerprops=dict(color="#475569", linewidth=0.7),
        capprops=dict(color="#475569", linewidth=0.7),
    )
    for patch, col in zip(bp["boxes"], [C_GRAY, C_BLUE, C_TEAL]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
        patch.set_edgecolor("#334155")
        patch.set_linewidth(0.6)

    ax.set_ylabel("Latency / Question (s)", color=C_DARK)
    ax.set_ylim(3.5, 22.5)
    ax.set_xticks(pos, run_labels)
    style_ax(ax, grid_axis="y")

    ax2 = ax.twinx()
    b_tok = ax2.bar(pos + 0.17, mean_toks, width=0.26, color=C_ORANGE, alpha=0.82,
                    edgecolor="#334155", linewidth=0.55, label="Mean Tokens (k)", zorder=2)
    for b, v in zip(b_tok, mean_toks):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v:.2f}k",
                 ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_ORANGE)
    ax2.set_ylabel("Mean Total Tokens (k)", color=C_ORANGE)
    ax2.set_ylim(0, 10.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_ORANGE)
    ax2.tick_params(axis="y", colors=C_ORANGE)
    ax.set_title("(b) Per-Question Latency (Box) & Token Cost (Bar)", pad=3)

    fig.savefig(OUT / "ext2-fig2-tools-cost.pdf")
    plt.close(fig)


def fig_ext2_eval_case(ret):
    """2-panel single-column real-data figure: Item 7A retrieval diagnostic & Abbott 2024 profit bridge."""
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 3.85), layout="constrained")

    # (a) Market-risk retrieval localization diagnostic (real data from retrieval.json)
    ax = axes[0]
    b_s = ret["summary"]["base"]
    e_s = ret["summary"]["enhanced"]
    metrics_lbl = ["Item 7A Top-1\n(of 3 Risk Qs)", "Item 7A in Top-5\n(Total Chunks)", "Mean Returned\nChars (×1000)"]
    base_vals = [b_s["top1_7A"], b_s["top5_7A"], b_s["mean_chars"] / 1000.0]
    enh_vals = [e_s["top1_7A"], e_s["top5_7A"], e_s["mean_chars"] / 1000.0]

    x = np.arange(3)
    w = 0.32
    b1 = ax.bar(x - w / 2, base_vals, w, label="BM25 Base", color=C_GRAY, edgecolor="#334155", lw=0.55, zorder=3)
    b2 = ax.bar(x + w / 2, enh_vals, w, label="Porter + Rerank", color=C_BLUE, edgecolor="#334155", lw=0.55, zorder=3)
    for bars, fmt in ((b1, [f"{base_vals[0]:.0f}", f"{base_vals[1]:.0f}", f"{base_vals[2]:.2f}"]),
                      (b2, [f"{enh_vals[0]:.0f}", f"{enh_vals[1]:.0f}", f"{enh_vals[2]:.2f}"])):
        for b, s in zip(bars, fmt):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.28, s,
                    ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_DARK)

    ax.set_xticks(x, metrics_lbl)
    ax.set_ylim(0, 13.0)
    ax.set_ylabel("Count / Length")
    ax.set_title("(a) 10-K Retrieval Diagnostic (37 Train Queries)", pad=3)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)
    style_ax(ax, grid_axis="y")

    # (b) Abbott 2023 vs 2024 income statement comparison (real DB rows from FQA-1800-08)
    ax = axes[1]
    items = ["Operating\nIncome", "Pretax\nIncome", "Income Tax\n(Expense)", "Net\nIncome"]
    y2023 = [6.478, 6.664, 0.941, 5.723]
    y2024 = [6.825, 7.013, -6.389, 13.402]
    x = np.arange(len(items))
    b1 = ax.bar(x - w / 2, y2023, w, label="FY2023", color=C_SLATE, edgecolor="#334155", lw=0.55, zorder=3)
    b2 = ax.bar(x + w / 2, y2024, w, label="FY2024", color=C_TEAL, edgecolor="#334155", lw=0.55, zorder=3)
    ax.axhline(0, color=C_DARK, linewidth=0.7, zorder=4)

    for b, v in zip(b2, y2024):
        va = "bottom" if v >= 0 else "top"
        dy = 0.45 if v >= 0 else -0.45
        ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.2f}",
                ha="center", va=va, fontsize=5.7, fontweight="bold", color=C_DARK)

    ax.annotate("Q4 ~$7.5B tax\nvaluation allowance", xy=(2 + w / 2, -6.389), xytext=(0.45, -5.8),
                fontsize=5.5, fontweight="bold", color=C_ORANGE,
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7ED", ec=C_ORANGE, lw=0.6),
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.75))
    ax.set_xticks(x, items)
    ax.set_ylim(-8.5, 16.0)
    ax.set_ylabel("USD Billions")
    ax.set_title("(b) Case Study FQA-1800-08: Abbott FY2023 vs. FY2024", pad=3)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=5.8)
    style_ax(ax, grid_axis="y")

    fig.savefig(OUT / "ext2-fig3-eval-case.pdf")
    plt.close(fig)


def main():
    set_pub_style()
    stats = json.loads((BASE / "analysis/statistics.json").read_text(encoding="utf-8"))
    ret = json.loads((BASE / "analysis/retrieval.json").read_text(encoding="utf-8"))
    with (BASE / "analysis/questions.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    fig_ext2_arch()
    fig_ext2_tools_cost(stats, rows)
    fig_ext2_eval_case(ret)
    print("Generated all 3 single-column publication-grade PDF figures for Extension Task 2.")


if __name__ == "__main__":
    main()
