#!/usr/bin/env python3
"""
Generate Publication-Grade Figures (Figs. 2-4) for the Physical Review Applied Manuscript:
  "Hamiltonian- and Hardware-Aware Backward Pauli Propagation
   for Quantum Architecture Prescreening"

Reads directly from sanitized result summaries in data/results/:
  - benchmarks_8q_summary.json
  - scaling_12q_16q_timing.json
  - scaling_3restart_and_grid.json
  - ablations_and_stats.json
  - truncation_mc_and_baihua_cv.json

Outputs (PDF + PNG) into figures/:
  - fig2_main_benchmarks.{pdf,png}      (Manuscript Fig. 2)
  - fig3_noise_scaling_ansatz.{pdf,png} (Manuscript Fig. 3)
  - fig4_diagnostics_scaling.{pdf,png}  (Manuscript Fig. 4)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "data" / "results"
FIG_DIR = REPO_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

AUDIT = json.loads((RES_DIR / "benchmarks_8q_summary.json").read_text(encoding="utf-8"))
SCALE = json.loads((RES_DIR / "scaling_12q_16q_timing.json").read_text(encoding="utf-8"))
UPG = json.loads((RES_DIR / "scaling_3restart_and_grid.json").read_text(encoding="utf-8"))
STATS = json.loads((RES_DIR / "ablations_and_stats.json").read_text(encoding="utf-8"))
ISO = json.loads((RES_DIR / "truncation_mc_and_baihua_cv.json").read_text(encoding="utf-8"))
BAIHUA = ISO["baihua_iso_readout"]["cv"]["spam_mitigated"]["summary"]

# Restrained physics/engineering palette
INK = "#1E293B"
STEEL = "#1F4E79"       # Primary accent (PauliTrace)
TEAL = "#2B6E6E"        # Secondary accent (Plug-in / TFIM / fixed-L)
BRICK = "#A64438"       # Muted rust (Eagle / warning / GPU SV wall)
OCHRE = "#9C7133"       # Muted ochre (Calibrated DAG / HVA)
PLUM = "#665685"        # Muted slate-plum (AFTP-QAS / 2x4 grid)
SLATE = "#475569"       # Neutral dark gray
GRAY = "#64748B"        # Neutral mid gray
LGRAY = "#94A3B8"       # Neutral light gray
GRID = "#E2E8F0"        # Subtle dashed gridline

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.2,
    "axes.titlesize": 11.3,
    "axes.titleweight": "bold",
    "axes.titlepad": 7.0,
    "axes.labelsize": 10.4,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "xtick.labelsize": 9.4,
    "ytick.labelsize": 9.5,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "legend.fontsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, stem: str):
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", dpi=300)
    fig.savefig(png_p, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Saved {pdf_p.relative_to(REPO_ROOT)} & {png_p.relative_to(REPO_ROOT)}")


# =============================================================================
# FIG 2: (a) Ranking Across All 9 Simulated Benchmarks (Default MLP)
#        (b) Eagle 1D Heisenberg Energy vs. Ground-State Fidelity
#        (c) Seven-Pool Mean 5-Regressor Stability Matrix
# =============================================================================
def make_fig2_main_benchmarks():
    fig, axes = plt.subplots(
        1, 3, figsize=(11.2, 4.45),
        gridspec_kw={"width_ratios": [1.36, 1.00, 1.12]},
        constrained_layout=True,
    )
    fig.get_layout_engine().set(w_pad=0.14, wspace=0.06)

    # --- Panel (a): Standalone & Plug-in Spearman rho Across Nine Benchmarks ---
    ax = axes[0]
    p3 = STATS["ablations_and_stats"]["pools"]

    pools = [
        ("heron_1d_heis", "Heron 1D\nHeis (8q)", p3["heron_1d_heis"]["summary_mlp"]),
        ("eagle_1d_heis", "Eagle 1D\nHeis (8q)", p3["eagle_1d_heis"]["summary_mlp"]),
        ("eagle_1d_tfim", "Eagle 1D\nTFIM (8q)", p3["eagle_1d_tfim"]["summary_mlp"]),
        ("grid_2d_eagle", "Eagle 2×4\nGrid (8q)", UPG["grid_2d_eagle"]["summary_mlp"]),
        ("noiseless_1d_heis", "Noiseless\n1D (8q)", p3["noiseless_1d_heis"]["summary_mlp"]),
        ("brisbane_uneven_heis", "Bris. Uneven\n(18.7×, 8q)", p3["brisbane_uneven_heis"]["summary_mlp"]),
        ("torino_uneven_heis", "Torino Uneven\n(27.5×, 8q)", p3["torino_uneven_heis"]["summary_mlp"]),
        ("heis_12q", "Noiseless\n1D (12q)", UPG["heis_12q_3start"]["summary_mlp"]),
        ("heis_16q", "Noiseless\n1D (16q)", UPG["heis_16q_3start"]["summary_mlp"]),
    ]
    series = [
        ("Scalar_Moment", "Scalar moment (1d)", BRICK, "v", 38),
        ("Graph-Measure", "Graph-Measure", LGRAY, "s", 40),
        ("AFTP-QAS", "AFTP-QAS", PLUM, "D", 44),
        ("PauliTrace", "PauliTrace", STEEL, "o", 62),
        ("AFTP-QAS+PauliTrace", "PT + AFTP-QAS", TEAL, "P", 66),
    ]
    y_idx = np.arange(len(pools))[::-1]
    for row_i, (_, _, sm) in enumerate(pools):
        yi = y_idx[row_i]
        vals = [sm[s[0]]["rho_mean"] for s in series]
        ax.plot([min(vals), max(vals)], [yi, yi], color="#DCE4EE", lw=1.9, zorder=1)
        for key, lbl, col, mk, sz in series:
            v = sm[key]["rho_mean"]
            ax.scatter(
                v, yi, color=col, marker=mk, s=sz, edgecolor="white", lw=0.65,
                zorder=5 if key in ("PauliTrace", "AFTP-QAS+PauliTrace") else 3,
                label=lbl if row_i == 0 else None,
            )
        v_pt = sm["PauliTrace"]["rho_mean"]
        v_top = max(sm["AFTP-QAS+PauliTrace"]["rho_mean"], v_pt)
        ax.text(v_top + 0.015, yi, f"{v_pt:.3f}", va="center", ha="left", fontsize=8.1, color=STEEL, fontweight="bold")

    ax.set_yticks(y_idx)
    ax.set_yticklabels([p[1] for p in pools], fontsize=8.1, color=INK)
    ax.set_ylim(-2.25, 8.65)
    ax.set_xlim(0.10, 0.99)
    ax.set_xlabel(r"Held-Out Spearman $\rho$")
    ax.set_title("(a) Ranking Across Nine Benchmarks")
    ax.grid(axis="x", zorder=0)
    ax.legend(
        loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor=GRID,
        framealpha=0.95, fontsize=7.8, columnspacing=0.6, handletextpad=0.25,
    )

    # --- Panel (b): Eagle 1D Heis Energy vs Ground-State Fidelity ---
    ax = axes[1]
    sm_e = AUDIT["benchmarks"]["eagle_1d_heis"]["summary_mlp"]
    sm_e_st = STATS["ablations_and_stats"]["pools"]["eagle_1d_heis"]["summary_mlp"]
    pts = [
        ("Scalar_Moment", "Scalar moment", BRICK, "v", (8, -3), False),
        ("Random", "Random", LGRAY, "x", (7, -9), False),
        ("ESP_ALAP", "ESP", GRAY, "s", (7, 5), False),
        ("Haar_Expr", "Haar expr.", BRICK, "^", (7, -3), False),
        ("Graph-Measure", "Graph-Measure", SLATE, "s", (-78, -18), True),
        ("Gate_Counts", "Gate counts", GRAY, "^", (-72, 10), True),
        ("Hardware_DAG", "Calibrated DAG", OCHRE, "^", (-10, -25), True),
        ("AFTP-QAS", "AFTP-QAS", PLUM, "D", (-68, 12), True),
        ("PauliTrace_Noiseless", "PauliTrace (nl.)", "#5B84B1", "o", (-86, 1), True),
        ("PauliTrace", "PauliTrace", STEEL, "o", (-74, 15), True),
        ("AFTP-QAS+PauliTrace", "PT + AFTP-QAS", TEAL, "P", (-90, -15), True),
    ]
    for key, lbl, col, mk, (dx, dy), use_arrow in pts:
        if key == "Scalar_Moment":
            m_val, f_val = sm_e_st["Scalar_Moment"]["mean_sk"], 0.085
        else:
            m_val = sm_e[key]["mean_sk"]
            f_val = sm_e[key]["F_mean"]
        sz = 84 if key == "PauliTrace" else (72 if key == "AFTP-QAS+PauliTrace" else 44)
        if mk == "x":
            ax.scatter(m_val, f_val, color=col, marker=mk, s=sz, lw=1.7, zorder=3)
        else:
            ax.scatter(
                m_val, f_val, color=col, marker=mk, s=sz, edgecolor="white", lw=0.75,
                zorder=5 if key == "PauliTrace" else 3,
            )
        is_hi = key in ("PauliTrace", "Scalar_Moment", "Haar_Expr", "AFTP-QAS+PauliTrace")
        ap = dict(arrowstyle="-", color="#94A3B8", lw=0.6, shrinkA=1, shrinkB=3) if use_arrow else None
        ax.annotate(
            lbl, (m_val, f_val), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="bold" if is_hi else "normal",
            color=col if is_hi else INK, arrowprops=ap,
        )

    ax.set_xlim(4.95, 10.05)
    ax.set_ylim(0.055, 0.372)
    ax.set_xlabel(r"Held-Out Top-$k$ Mean $-E$ ($k=10$)")
    ax.set_ylabel(r"Mean Ground-State Fidelity $F$")
    ax.set_title("(b) Eagle 1D Energy vs. Fidelity")
    ax.grid(True, zorder=0)

    # --- Panel (c): Seven-Pool Mean 5-Regressor Matrix ---
    ax = axes[2]
    b7 = [
        "heron_1d_heis", "eagle_1d_heis", "eagle_1d_tfim", "grid_2d_eagle",
        "noiseless_1d_heis", "brisbane_uneven_heis", "torino_uneven_heis",
    ]
    regs = ["MLP_CV", "RidgeCV", "RF", "SVR", "GBDT"]
    reg_lbls = ["MLP*", "Ridge", "RF", "SVR", "GBDT"]
    rows = [
        ("Graph-Measure", "Graph-Measure"),
        ("Gate_Counts", "Gate counts"),
        ("Hardware_DAG", "Calibrated DAG"),
        ("AFTP-QAS", "AFTP-QAS"),
        ("PauliTrace_Noiseless", "PauliTrace (nl.)"),
        ("PauliTrace", "PauliTrace"),
        ("Haar_Expr+PauliTrace", "PT + Haar expr."),
        ("AFTP-QAS+PauliTrace", "PT + AFTP-QAS"),
    ]

    def _reg_val(bk, r, k):
        src = UPG["grid_2d_eagle"] if bk == "grid_2d_eagle" else AUDIT["benchmarks"][bk]
        return src["five_regressor_matrix"][r][k]["rho_mean"]

    mat = np.array([
        [np.mean([_reg_val(bk, r, k) for bk in b7]) for r in regs]
        for k, _ in rows
    ])
    im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0.56, vmax=0.85)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            tc = "white" if val > 0.725 else INK
            fw = "bold" if i in (5, 6, 7) or j == 0 else "normal"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.8, color=tc, fontweight=fw)

    ax.set_xticks(np.arange(-0.5, len(regs), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.9)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.add_patch(patches.Rectangle((-0.48, -0.48), 0.96, len(rows) - 0.04, fill=False, edgecolor=INK, lw=1.35, zorder=6))
    ax.axhline(4.5, color=INK, lw=1.0, ls="--", zorder=6)

    ax.set_xticks(range(len(regs)))
    ax.set_xticklabels(reg_lbls, fontsize=8.8)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lbl for _, lbl in rows], fontsize=8.6)
    for idx_t in (5, 6, 7):
        ax.get_yticklabels()[idx_t].set_fontweight("bold")
        ax.get_yticklabels()[idx_t].set_color(INK)
    ax.set_xlabel("Regressor (*default)")
    ax.set_title(r"(c) Seven-Pool Mean $\rho$ (5 Regressors)")
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(SLATE)
        ax.spines[sp].set_linewidth(0.75)

    cbar = fig.colorbar(im, ax=ax, fraction=0.048, pad=0.04)
    cbar.ax.tick_params(labelsize=8.2)
    cbar.outline.set_linewidth(0.6)
    cbar.outline.set_edgecolor(SLATE)

    save_fig(fig, "fig2_main_benchmarks")


# =============================================================================
# FIG 3: (a) Uniform vs. Uneven IBM & Live Quafu Baihua 156q QPU
#        (b) Large-Qubit Scaling Accuracy & Extraction Speedup (n = 8 -> 12 -> 16)
#        (c) Structured HEA / HVA Depth Trade-Offs (Eagle 1D & 2x4 Grid)
# =============================================================================
def make_fig3_noise_scaling_ansatz():
    fig, axes = plt.subplots(
        1, 3, figsize=(11.2, 3.85),
        gridspec_kw={"width_ratios": [1.34, 1.08, 1.04]},
        constrained_layout=True,
    )
    fig.get_layout_engine().set(w_pad=0.14, wspace=0.06)

    # --- Panel (a): Uniform vs. Uneven IBM + Live Quafu Baihua QPU ---
    ax = axes[0]
    chains = [
        ("heron_1d_heis", "Fez\n(1.7×)"),
        ("eagle_1d_heis", "Bris.\n(1.3×)"),
        ("torino_uneven_heis", "Torino\n(27.5×)"),
        ("brisbane_uneven_heis", "Bris.\n(18.7×)"),
        ("baihua_live", "Baihua*\n(Live 4.9×)"),
    ]
    x = np.arange(len(chains))
    w = 0.20

    def get_m(k, method):
        if k == "baihua_live":
            return BAIHUA[method]["mlp_rho_mean"]
        return STATS["ablations_and_stats"]["pools"][k]["summary_mlp"][method]["rho_mean"]

    vals_dag = [get_m(k, "Hardware_DAG") for k, _ in chains]
    vals_aftp = [get_m(k, "AFTP-QAS") for k, _ in chains]
    vals_pti = [get_m(k, "PauliTrace_Noiseless") for k, _ in chains]
    vals_pt = [get_m(k, "PauliTrace") for k, _ in chains]

    ax.bar(x - 1.5 * w, vals_dag, width=w, color="#CBD5E1", edgecolor=SLATE, lw=0.65, label="Calibrated DAG", zorder=3)
    ax.bar(x - 0.5 * w, vals_aftp, width=w, color=PLUM, edgecolor=INK, lw=0.55, alpha=0.88, label="AFTP-QAS", zorder=3)
    ax.bar(x + 0.5 * w, vals_pti, width=w, color="#8FB0CE", edgecolor=STEEL, lw=0.65, label="PauliTrace (noiseless)", zorder=3)
    ax.bar(x + 1.5 * w, vals_pt, width=w, color=STEEL, edgecolor=INK, lw=0.65, label="PauliTrace (calibrated)", zorder=3)

    ax.axvline(1.5, color=SLATE, ls=":", lw=0.95, zorder=2)
    ax.axvline(3.5, color=TEAL, ls="--", lw=1.0, zorder=2)
    ax.text(0.5, 0.858, "Uniform", ha="center", va="bottom", fontsize=8.0, color=SLATE, fontweight="bold")
    ax.text(2.5, 0.858, "Uneven IBM", ha="center", va="bottom", fontsize=8.0, color=BRICK, fontweight="bold")
    ax.text(4.0, 0.858, "Live QPU", ha="center", va="bottom", fontsize=8.0, color=TEAL, fontweight="bold")

    for idx_h, col_txt in [(2, BRICK), (3, BRICK), (4, TEAL)]:
        delta = vals_pt[idx_h] - vals_pti[idx_h]
        ax.text(
            x[idx_h] + 1.5 * w, vals_pt[idx_h] + 0.008, f"+{delta:.3f}",
            ha="center", va="bottom", fontsize=7.9, color=col_txt, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([c[1] for c in chains], fontsize=8.5)
    ax.set_ylim(0.52, 0.96)
    ax.set_xlabel("Processor Subchain (2q Error Spread; *5-fold CV)")
    ax.set_ylabel(r"Held-Out Spearman $\rho$")
    ax.set_title("(a) Uniform, Uneven IBM & Live QPU")
    ax.grid(axis="y", zorder=0)
    ax.legend(
        loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor=GRID,
        framealpha=0.95, fontsize=6.9, columnspacing=0.45, handletextpad=0.22,
    )

    # --- Panel (b): Large-Qubit Scaling Accuracy & Extraction Speedup ---
    ax = axes[1]
    ns = [8, 12, 16]
    b_nl8 = STATS["ablations_and_stats"]["pools"]["noiseless_1d_heis"]["summary_mlp"]
    b_12 = UPG["heis_12q_3start"]["summary_mlp"]
    b_16 = UPG["heis_16q_3start"]["summary_mlp"]

    def get_arr(k):
        return [b_nl8[k]["rho_mean"], b_12[k]["rho_mean"], b_16[k]["rho_mean"]]

    ax.plot(ns, get_arr("Scalar_Moment"), ":v", color=BRICK, lw=1.5, ms=5.0, label="Scalar moment (1d)")
    ax.plot(ns, get_arr("Graph-Measure"), "--s", color=GRAY, lw=1.5, ms=4.8, label="Graph-Measure")
    ax.plot(ns, get_arr("AFTP-QAS"), "-D", color=PLUM, lw=1.6, ms=5.0, label="AFTP-QAS (GPU)")
    ax.plot(ns, get_arr("PauliTrace"), "-o", color=STEEL, lw=1.9, ms=5.8, label="PauliTrace (CPU)")
    ax.plot(ns, get_arr("AFTP-QAS+PauliTrace"), "-P", color=TEAL, lw=1.7, ms=5.8, label="PauliTrace + AFTP-QAS")

    sp8 = AUDIT["benchmarks"]["eagle_1d_heis"]["sv_grad_time_s"] / AUDIT["benchmarks"]["eagle_1d_heis"]["paulitrace_pool_time_s"]
    sp12 = SCALE["heis_12q"]["cpu_vs_gpu_speedup"]
    sp16 = SCALE["heis_16q"]["cpu_vs_gpu_speedup"]
    y_pt = get_arr("PauliTrace")
    ax.text(8.1, 0.845, f"{sp8:.1f}×", fontsize=8.0, color=STEEL, fontweight="bold", ha="center")
    ax.text(11.9, 0.885, f"{sp12:.1f}×", fontsize=8.0, color=STEEL, fontweight="bold", ha="center")
    ax.annotate(
        f"{sp16:.0f}× extract\n(1.98× e2e)", xy=(16, y_pt[2]), xytext=(12.2, 0.928),
        fontsize=7.9, color=STEEL, fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.8),
    )

    ax.set_xticks(ns)
    ax.set_xticklabels([r"$n=8$" + "\n($2^8$)", r"$n=12$" + "\n($2^{12}$)", r"$n=16$" + "\n($2^{16}$)"], fontsize=8.9)
    ax.set_xlim(7.0, 17.0)
    ax.set_ylim(0.16, 1.02)
    ax.set_xlabel("System Size & Hilbert Dimension")
    ax.set_ylabel(r"Held-Out Spearman $\rho$")
    ax.set_title(r"(b) Scaling Accuracy ($n = 8 \to 16$)")
    ax.grid(True, zorder=0)
    ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor=GRID,
        framealpha=0.95, fontsize=7.5, labelspacing=0.24,
    )

    # --- Panel (c): Structured Ansatz Depth Trade-Offs ---
    ax = axes[2]
    b_eag = AUDIT["benchmarks"]["eagle_1d_heis"]
    b_2d = UPG["grid_2d_eagle"]
    layers_hea = [1, 2, 3, 4]
    layers_hva = [0, 1, 2, 3, 4]
    e0_1d = abs(b_eag["exact"]["E0"])
    e0_2d = abs(b_2d["exact"]["E0"])

    hea_1d = [b_eag["hea_refs"][f"{L}L"]["best_neg_e"] / e0_1d * 100 for L in layers_hea]
    hva_1d = [b_eag["hva_refs"][f"{L}L"]["best_neg_e"] / e0_1d * 100 for L in layers_hva]
    pt_1d = b_eag["summary_mlp"]["PauliTrace"]["best_sk"] / e0_1d * 100

    hea_2d = [b_2d["hea_refs"][f"{L}L"]["best_neg_e"] / e0_2d * 100 for L in layers_hea]
    hva_2d = [b_2d["hva_refs"][f"{L}L"]["best_neg_e"] / e0_2d * 100 for L in layers_hva]
    pt_2d = b_2d["summary_mlp"]["PauliTrace"]["best_sk"] / e0_2d * 100

    ax.plot(layers_hea, hea_1d, "-o", color=BRICK, lw=1.6, ms=4.8, label="Eagle 1D HEA")
    ax.plot(layers_hva, hva_1d, "--s", color=OCHRE, lw=1.5, ms=4.6, label="Eagle 1D HVA")
    ax.axhline(pt_1d, color=BRICK, ls=":", lw=1.7, label=f"Eagle 1D PT ({pt_1d:.1f}%)")

    ax.plot(layers_hea, hea_2d, "-^", color=STEEL, lw=1.6, ms=5.0, label="Eagle 2×4 HEA")
    ax.plot(layers_hva, hva_2d, "--D", color=TEAL, lw=1.5, ms=4.5, label="Eagle 2×4 HVA")
    ax.axhline(pt_2d, color=STEEL, ls="-.", lw=1.7, label=f"Eagle 2×4 PT ({pt_2d:.1f}%)")

    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["0L", "1L", "2L", "3L", "4L"])
    ax.set_ylim(51, 90)
    ax.set_xlabel("Structured Ansatz Depth")
    ax.set_ylabel(r"Recovered Energy ($-E/|E_0|$, %)")
    ax.set_title("(c) Prescreening vs. HEA & HVA")
    ax.grid(True, zorder=0)
    ax.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=GRID,
        framealpha=0.95, fontsize=6.6, handlelength=1.4, columnspacing=0.5, labelspacing=0.20,
    )

    save_fig(fig, "fig3_noise_scaling_ansatz")


# =============================================================================
# FIG 4: (a) Leave-One-Feature-Out Attribution
#        (b) Beam-Width Convergence Across n = 8, 12, 16
#        (c) Measured CPU PauliTrace (n = 4..100) vs. GPU SV+grad
# =============================================================================
def make_fig4_diagnostics_scaling():
    fig, axes = plt.subplots(
        1, 3, figsize=(10.8, 3.75),
        gridspec_kw={"width_ratios": [1.18, 1.06, 1.08]},
        constrained_layout=True,
    )
    fig.get_layout_engine().set(w_pad=0.14, wspace=0.06)

    # --- Panel (a): LOO Drop Impact on Spearman rho (> 0 helps) ---
    ax = axes[0]
    feat_keys = ["log_V_diag", "H_pauli", "log_S_surv", "w_pauli", "M_eff"]
    feat_lbls = [
        r"$\log V_{\mathrm{diag}}$", r"$H_{\mathrm{Pauli}}$", r"$\log S_{\mathrm{surv}}$",
        r"$\bar{w}_{\mathrm{Pauli}}$", r"$M_{\mathrm{eff}}$",
    ]
    regimes = [
        ("noiseless_1d_heis", "Noiseless 1D", "#94A3B8"),
        ("eagle_1d_heis", "Eagle 1D Heis", STEEL),
        ("grid_2d_eagle", "Eagle 2×4 Grid", PLUM),
        ("brisbane_uneven_heis", "Bris. Uneven", BRICK),
        ("torino_uneven_heis", "Torino Uneven", TEAL),
    ]
    y = np.arange(len(feat_keys))[::-1]
    bh = 0.145
    for r_i, (rk, rlbl, col) in enumerate(regimes):
        loo_d = UPG["grid_2d_eagle"]["loo_paulitrace_5d"] if rk == "grid_2d_eagle" else AUDIT["benchmarks"][rk]["loo_helps_pos"]
        vals = [loo_d[fk]["delta_rho_helps_pos"] for fk in feat_keys]
        offs = (r_i - 2) * bh
        ax.barh(y + offs, vals, height=bh, color=col, edgecolor="none", label=rlbl, zorder=3)
    ax.axvline(0.0, color=INK, lw=0.85, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels(feat_lbls, fontsize=10.2)
    ax.set_xlim(-0.008, 0.118)
    ax.set_xticks([0.00, 0.03, 0.06, 0.09])
    ax.set_xlabel(r"$\Delta_{\mathrm{LOO}}\,\rho$ ($> 0$ helps)")
    ax.set_title("(a) Leave-One-Feature-Out")
    ax.grid(axis="x", zorder=0)
    ax.legend(
        loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, facecolor="white",
        edgecolor=GRID, framealpha=0.95, fontsize=7.6, labelspacing=0.22,
    )

    # --- Panel (b): Beam Truncation Convergence across n = 8, 12, 16 ---
    ax = axes[1]
    ks8 = [32, 64, 128, 256, 512]
    ks_big = [64, 128, 256, 512]
    benches_8 = [
        ("eagle_1d_tfim", "Eagle TFIM (8q)", TEAL, "o"),
        ("eagle_1d_heis", "Eagle Heis (8q)", BRICK, "s"),
        ("grid_2d_eagle", "Eagle 2×4 (8q)", PLUM, "D"),
    ]
    for bk, lbl, col, mk in benches_8:
        b_src = UPG["grid_2d_eagle"]["beam_convergence_mlp"] if bk == "grid_2d_eagle" else AUDIT["beam_convergence_mlp"][bk]
        rhos = [b_src[str(k)]["mlp_rho"] for k in ks8]
        ax.plot(ks8, rhos, f"-{mk}", color=col, lw=1.6, ms=4.8, label=lbl)
    r12 = [UPG["heis_12q_3start"]["beam_convergence_mlp"][str(k)]["mlp_rho"] for k in ks_big]
    r16 = [UPG["heis_16q_3start"]["beam_convergence_mlp"][str(k)]["mlp_rho"] for k in ks_big]
    ax.plot(ks_big, r12, "--^", color=OCHRE, lw=1.6, ms=5.0, label="1D Heis (12q)")
    ax.plot(ks_big, r16, "--*", color=STEEL, lw=1.7, ms=6.5, label="1D Heis (16q)")

    ax.axvline(256, color=SLATE, ls="--", lw=1.0)
    ax.text(282, 0.770, "Default\n" + r"$K_{\mathrm{b}}=256$", fontsize=7.9, color=SLATE, fontweight="bold", ha="left", va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks8)
    ax.set_xticklabels([str(k) for k in ks8])
    ax.set_ylim(0.595, 0.905)
    ax.set_xlabel(r"Beam Width $K_{\mathrm{beam}}$")
    ax.set_ylabel(r"Held-Out Spearman $\rho$")
    ax.set_title("(b) Beam-Width Convergence")
    ax.grid(True, zorder=0)
    ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor=GRID,
        framealpha=0.95, fontsize=7.4, labelspacing=0.20,
    )

    # --- Panel (c): Measured CPU PauliTrace (4..100q) vs. GPU SV+grad ---
    ax = axes[2]
    sc = AUDIT["scaling"]
    ns = [int(k) for k in sc["fixed_L120_ms"].keys()]
    t_fix = [sc["fixed_L120_ms"][str(n)] for n in ns]
    t_lin = [sc["linear_L10n_ms"][str(n)] for n in ns]

    gpu_ns = [8, 12, 16]
    gpu_ms = [
        AUDIT["benchmarks"]["eagle_1d_heis"]["sv_grad_time_s"] * 1000.0 / 800.0,
        SCALE["heis_12q"]["sv_grad_ms_per_circuit"],
        SCALE["heis_16q"]["sv_grad_ms_per_circuit"],
    ]

    ax.plot(gpu_ns, gpu_ms, "-^", color=BRICK, lw=1.8, ms=5.5, label="GPU SV+grad (RTX 5090)")
    ax.plot(ns, t_lin, "-o", color=STEEL, lw=1.7, ms=4.8, label=r"PauliTrace CPU ($L=10n$)")
    ax.plot(ns, t_fix, "--s", color=TEAL, lw=1.7, ms=4.6, label=r"PauliTrace CPU ($L=120$)")

    ax.set_yscale("log")
    ax.set_xlim(0, 108)
    ax.set_ylim(1.8, 2200)
    ax.annotate(
        f"{gpu_ms[-1]:.0f} ms\n(n=16, 181×)", xy=(16, gpu_ms[-1]), xytext=(34, 650),
        fontsize=8.2, color=BRICK, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=BRICK, lw=0.85),
    )
    ax.annotate(
        f"{t_lin[-1]:.1f} ms\n(L=1,000)", xy=(100, t_lin[-1]), xytext=(52, 240),
        fontsize=8.1, color=STEEL, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.85),
    )
    ax.annotate(
        f"{t_fix[-1]:.1f} ms", xy=(100, t_fix[-1]), xytext=(68, 36.0),
        fontsize=8.1, color=TEAL, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85),
    )

    ax.set_xlabel(r"Number of Qubits $n$")
    ax.set_ylabel("Extraction Time (ms / circuit, log)")
    ax.set_title("(c) Extraction Latency")
    ax.grid(True, zorder=0)
    ax.legend(
        loc="lower left", bbox_to_anchor=(0.01, 0.01), frameon=True, facecolor="white",
        edgecolor=GRID, framealpha=0.95, fontsize=7.5, labelspacing=0.22,
    )

    save_fig(fig, "fig4_diagnostics_scaling")


if __name__ == "__main__":
    make_fig2_main_benchmarks()
    make_fig3_noise_scaling_ansatz()
    make_fig4_diagnostics_scaling()
    print("All Physical Review Applied figures (Figs. 2-4) generated cleanly.")
