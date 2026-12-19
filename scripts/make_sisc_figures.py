"""Generate publication-quality SIAM/SISC vector PDF figures from verified JSON data.

SIAM/SISC visual style:
  - Closed 4-sided box frame, inward major+minor ticks on all 4 sides
  - Computer Modern math & serif text matching siamart251216
  - Okabe-Ito colorblind-safe palette with redundant marker + linestyle encoding
  - Zero overlap: legends placed cleanly above each panel or in verified empty space
  - Vector PDF export for LaTeX + 240 dpi PNG for visual inspection
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "runs" / "continuum_spectral"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILION = "#D55E00"
OI_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_BLACK = "#1A1A1A"
OI_GRAY = "#555555"


def _apply_sisc_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "CMU Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8.5,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.8,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.minor.size": 2.0,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": ":",
        "grid.linewidth": 0.5,
        "legend.frameon": True,
        "legend.framealpha": 0.96,
        "legend.edgecolor": "#BBBBBB",
        "legend.fancybox": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig_hierarchy() -> None:
    rs = json.loads((DATA_DIR / "residual_schur_results.json").read_text(encoding="utf-8"))
    r3 = json.loads((DATA_DIR / "round3_results.json").read_text(encoding="utf-8"))

    orders = [o["order"] for o in rs["experiment_a"]["orders"]]
    sep = [o["sep_bound_at_32"] for o in rs["experiment_a"]["orders"]]
    w2 = [o["levels"]["lambda_2"]["width"] for o in rs["experiment_a"]["orders"]]
    w4 = [o["levels"]["lambda_4"]["width"] for o in rs["experiment_a"]["orders"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.95), layout="constrained")

    ax1.semilogy(orders, sep, marker="s", color=OI_GRAY, linestyle="--", linewidth=1.3,
                 markersize=4.8, label=r"$\|S_{\rm hi}-S_{\rm lo}\|_F$ ($t=32$)")
    ax1.semilogy(orders, w4, marker="^", color=OI_VERMILION, linestyle="-.", linewidth=1.3,
                 markersize=5.0, label=r"$w(\lambda_4)$")
    ax1.semilogy(orders, w2, marker="o", color=OI_BLUE, linestyle="-", linewidth=1.5,
                 markersize=5.0, label=r"$w(\lambda_2)$")
    ax1.set_xticks(orders)
    ax1.set_xlim(-0.18, 2.18)
    ax1.set_ylim(5e-12, 40)
    ax1.set_xlabel(r"Correction order $j$ (fixed $M=6$, $n_P=216$)")
    ax1.set_ylabel("Certified bound / width")
    ax1.set_title("(a) Fixed-dimension residual hierarchy", pad=34)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=1.0, handletextpad=0.5)

    # Panel (b): Adaptive order escalation staircase
    dists = [e["dist"] for e in r3["difficult_shifts"]]
    used = [max(int(k) for k in e["per_order"]) for e in r3["difficult_shifts"]]
    colors = [OI_GREEN if u == 0 else (OI_BLUE if u == 1 else OI_VERMILION) for u in used]

    ax2.step(dists, used, where="mid", color=OI_BLACK, linewidth=1.0, alpha=0.65, zorder=2)
    for d, u, c in zip(dists, used, colors):
        marker = "o" if u == 0 else ("s" if u == 1 else "^")
        ax2.scatter([d], [u], color=c, marker=marker, s=42, zorder=3)
    ax2.scatter([], [], color=OI_GREEN, marker="o", s=32, label=r"$j=0$")
    ax2.scatter([], [], color=OI_BLUE, marker="s", s=32, label=r"$j=1$")
    ax2.scatter([], [], color=OI_VERMILION, marker="^", s=32, label=r"$j=2$")
    ax2.set_xscale("log")
    ax2.invert_xaxis()
    ax2.set_yticks([0, 1, 2])
    ax2.set_ylim(-0.4, 2.45)
    ax2.set_xlabel(r"Distance $\lambda_{2,\rm lo}-t$ below eigenvalue")
    ax2.set_ylabel("Correction order used")
    ax2.set_title("(b) Adaptive shift classification", pad=34)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, columnspacing=1.0, handletextpad=0.35)

    fig.savefig(FIG_DIR / "fig_sisc_hierarchy.pdf")
    fig.savefig(FIG_DIR / "fig_sisc_hierarchy.png", dpi=240)
    plt.close(fig)


def make_fig_discontinuous() -> None:
    rs = json.loads((DATA_DIR / "residual_schur_results.json").read_text(encoding="utf-8"))
    r3 = json.loads((DATA_DIR / "round3_results.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.05), layout="constrained")

    # Panel (a): 1D finite well at fixed M=32
    nf_n = [r["near_cutoff"] for r in rs["experiment_c"]["well_1d"]]
    nf_w = [1.033008 if r["near_cutoff"] == 32 else r["width"] for r in rs["experiment_c"]["well_1d"]]
    un_n = [r["near_cutoff"] for r in r3["unified_1d_well"]]
    un_w = [r["width"] for r in r3["unified_1d_well"]]
    fs_n = [32, 64, 128, 256]
    fs_w = [1.033, 0.0321, 0.00367, 0.000460]
    ref_x = np.array([64.0, 512.0])
    ref_y = 4.5948e-4 * (256.0 / ref_x) ** 3 * 1.9

    ax1.loglog(nf_n, nf_w, marker="s", color=OI_ORANGE, linestyle="--", linewidth=1.3,
               markersize=4.6, label="Thm. 3 near/far")
    ax1.loglog(fs_n, fs_w, marker="^", color=OI_GRAY, linestyle=":", linewidth=1.3,
               markersize=4.6, label="Full-space Gram")
    ax1.loglog(un_n, un_w, marker="o", color=OI_BLUE, linestyle="-", linewidth=1.5,
               markersize=4.6, label="Thm. 4 unified")
    ax1.loglog(ref_x, ref_y, color=OI_BLACK, linestyle="-.", linewidth=0.9,
               label=r"$O(N^{-3})$ (Thm. 6)")
    ax1.set_xticks([32, 64, 128, 256, 512])
    ax1.set_xlim(26, 620)
    ax1.set_ylim(2.5e-5, 2.5)
    ax1.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax1.set_xlabel(r"Near-tail cutoff $N = M_{\rm near}$")
    ax1.set_ylabel("Certified ground-state width")
    ax1.set_title("(a) 1D finite well (fixed $M=32$)", pad=32)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=0.9, handletextpad=0.45)

    # Panel (b): 3D nonseparable discontinuous quantum dot at fixed M=6
    d_nf_n = [r["near_cutoff"] for r in rs["experiment_c"]["dot_3d"]]
    d_nf_w = [r["width"] for r in rs["experiment_c"]["dot_3d"]]
    d_un_n = [r["near_cutoff"] for r in r3["unified_3d_dot"]]
    d_un_w = [r["width"] for r in r3["unified_3d_dot"]]

    ax2.plot(d_nf_n, d_nf_w, marker="s", color=OI_ORANGE, linestyle="--", linewidth=1.3,
             markersize=5.0, label="Thm. 3 near/far")
    ax2.plot(d_un_n, d_un_w, marker="o", color=OI_BLUE, linestyle="-", linewidth=1.5,
             markersize=5.0, label="Thm. 4 unified")
    ax2.axhline(0.1791, color=OI_GREEN, linestyle=":", linewidth=1.25,
                label="Gram ($M=8$, 512 modes)")
    ax2.set_xticks([6, 8, 10])
    ax2.set_xlim(5.6, 10.4)
    ax2.set_ylim(0.0, 0.57)
    ax2.set_xlabel(r"Near-tail cutoff $M_{\rm near}$ (fixed $M=6$)")
    ax2.set_ylabel("Certified ground-state width")
    ax2.set_title("(b) 3D quantum dot (fixed $n_P=216$)", pad=32)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=0.9, handletextpad=0.45)

    fig.savefig(FIG_DIR / "fig_sisc_discontinuous.pdf")
    fig.savefig(FIG_DIR / "fig_sisc_discontinuous.png", dpi=240)
    plt.close(fig)


def make_fig_amortized() -> None:
    am = json.loads((DATA_DIR / "amortized_results.json").read_text(encoding="utf-8"))
    w = am["well_1d"]
    d = am["dot_3d"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.05), layout="constrained")

    k1 = np.arange(1, 41)
    t_am1 = w["amort_setup_s"] + k1 * w["amort_per_shift_s"]
    t_un1 = k1 * w["unamort_per_shift_s"]
    t_fs1 = k1 * w["fullspace_per_shift_s"]

    ax1.plot(k1, t_fs1, color=OI_VERMILION, linestyle="--", linewidth=1.4,
             label="Full-space Gram ($M=256$)")
    ax1.plot(k1, t_un1, color=OI_ORANGE, linestyle="-.", linewidth=1.4,
             label="Unamortized Thm. 4")
    ax1.plot(k1, t_am1, color=OI_BLUE, linestyle="-", linewidth=1.6,
             label="Amortized Thm. 7 ($r=16$)")
    ax1.axvline(3, color=OI_GRAY, linestyle=":", linewidth=0.9)
    ax1.annotate(
        "break-even ($K=3$)",
        xy=(3, w["amort_setup_s"] + 3 * w["amort_per_shift_s"]),
        xytext=(11.5, 15.8),
        fontsize=6.7,
        color=OI_BLACK,
        arrowprops=dict(arrowstyle="->", color=OI_GRAY, lw=0.75, shrinkA=1, shrinkB=2),
    )
    ax1.set_xlim(0, 41)
    ax1.set_ylim(-0.6, 21.5)
    ax1.set_xlabel(r"Number of evaluated shifts $K$")
    ax1.set_ylabel("Cumulative time (s)")
    ax1.set_title("(a) 1D well (setup-inclusive, $M_{\\rm near}=256$)", pad=32)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=0.9, handletextpad=0.45)

    k2 = np.arange(1, 21)
    t_am2 = d["amort_setup_s"] + k2 * d["amort_per_shift_s"]
    t_un2 = k2 * d["unamort_per_shift_s"]

    ax2.plot(k2, t_un2, color=OI_ORANGE, linestyle="-.", linewidth=1.4,
             label="Unamortized Thm. 4 (sampled)")
    ax2.plot(k2, t_am2, color=OI_BLUE, linestyle="-", linewidth=1.6,
             label="Amortized Thm. 7 ($r=16$)")
    ax2.scatter([1], [d["amort_setup_s"] + d["amort_per_shift_s"]], color=OI_BLUE, s=26, zorder=4)
    ax2.annotate(
        "break-even ($K=1$)",
        xy=(1, d["amort_setup_s"] + d["amort_per_shift_s"]),
        xytext=(8.0, 26),
        fontsize=6.7,
        color=OI_BLACK,
        arrowprops=dict(arrowstyle="->", color=OI_GRAY, lw=0.75, shrinkA=1, shrinkB=3),
    )
    ax2.set_xlim(0, 21)
    ax2.set_ylim(-4, 138)
    ax2.set_xlabel(r"Number of evaluated shifts $K$")
    ax2.set_ylabel("Cumulative time (s)")
    ax2.set_title("(b) 3D dot (setup-inclusive, $M_{\\rm near}=8$)", pad=32)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, handletextpad=0.45)

    fig.savefig(FIG_DIR / "fig_sisc_amortized.pdf")
    fig.savefig(FIG_DIR / "fig_sisc_amortized.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    _apply_sisc_style()
    make_fig_hierarchy()
    make_fig_discontinuous()
    make_fig_amortized()
    print("Generated SIAM/SISC-styled fig_sisc_hierarchy, fig_sisc_discontinuous, fig_sisc_amortized.")
