#!/usr/bin/env python3
"""
Reproduce and verify every quantitative table (Tables IV-IX) and physical
sanity check (Qiskit Aer cross-check, 40-circuit Monte Carlo truncation check,
and live Quafu Baihua SPAM decoding) reported in the Physical Review Applied
manuscript directly from data/.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from paulitrace import PAULITRACE_5D_KEYS, build_hamiltonian_paulis, chain_edges, extract_paulitrace_descriptors
from paulitrace.baihua_hardware import build_baihua_noise_param, decode_heisenberg_energies

RES_DIR = REPO_ROOT / "data" / "results"


def main():
    audit = json.loads((RES_DIR / "benchmarks_8q_summary.json").read_text(encoding="utf-8"))
    scale = json.loads((RES_DIR / "scaling_12q_16q_timing.json").read_text(encoding="utf-8"))
    upg = json.loads((RES_DIR / "scaling_3restart_and_grid.json").read_text(encoding="utf-8"))
    stats = json.loads((RES_DIR / "ablations_and_stats.json").read_text(encoding="utf-8"))
    iso = json.loads((RES_DIR / "truncation_mc_and_baihua_cv.json").read_text(encoding="utf-8"))
    aer = json.loads((RES_DIR / "aer_crosscheck_summary.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # Verification Checks (Section II.C & Section IV.A)
    # ------------------------------------------------------------------
    print("=== PHYSICAL VERIFICATION CHECKS ===")
    h_aer = aer["heron_1d_heis"]["part_a_exact_aer"]
    e_aer = aer["eagle_1d_heis"]["part_a_exact_aer"]
    print(f"Qiskit Aer density-matrix cross-check (0 SWAPs):")
    print(f"  Heron 1D Heis (n={h_aer['n_circuits']}): MAE = {h_aer['native_gpu_vs_aer_mae']:.2e}, max = {h_aer['native_gpu_vs_aer_max']:.2e}")
    print(f"  Eagle 1D Heis (n={e_aer['n_circuits']}): MAE = {e_aer['native_gpu_vs_aer_mae']:.2e}, max = {e_aer['native_gpu_vs_aer_max']:.2e}")
    mc = iso["mc40_n8"]
    print("40-circuit n=8 Monte Carlo truncation audit (16,384 samples/circuit):")
    for k in ("64", "128", "256", "512", "1024", "4096"):
        c = mc[k]
        print(f"  K_beam={int(k):4d}: med_pruned={c['med_pruned_pct']:5.2f}% | mean_bias={c['mean_bias_pct']:+6.2f}% | spearman_vs_mc={c['spearman_vs_mc']:.4f}")

    # ------------------------------------------------------------------
    # Table IV: Three Uniform 1D 8-Qubit Benchmarks
    # ------------------------------------------------------------------
    print("\n=== TABLE IV: UNIFORM 1D 8-QUBIT CALIBRATED BENCHMARKS (DEFAULT MLP) ===")
    p3 = stats["ablations_and_stats"]["pools"]
    rows_iv = [
        ("Random", "Random"),
        ("Scalar_Moment", "Scalar moment (1d)"),
        ("Gate_Counts", "Gate counts (2d)"),
        ("Graph-Measure", "Graph-Measure (9d)"),
        ("Hardware_DAG", "Calibrated DAG (8d)"),
        ("Haar_Expr", "Haar expr. (1d)"),
        ("AFTP-QAS", "AFTP-QAS (6d)"),
        ("PauliTrace_Noiseless", "PauliTrace (nl., 5d)"),
        ("PauliTrace", "PauliTrace (5d)"),
        ("AFTP-QAS+PauliTrace", "PT + AFTP-QAS (11d)"),
    ]
    print(f"{'Method':24s} | {'Heron Heis (rho / Top-k)':24s} | {'Eagle Heis (rho / Top-k)':24s} | {'Eagle TFIM (rho / Top-k)':24s}")
    print("-" * 104)
    for k, lbl in rows_iv:
        cells = []
        for pk in ("heron_1d_heis", "eagle_1d_heis", "eagle_1d_tfim"):
            sm = audit["benchmarks"][pk]["summary_mlp"]
            d = p3[pk]["summary_mlp"][k] if k == "Scalar_Moment" else sm[k]
            cells.append(f"{d['rho_mean']:.3f} / {d['mean_sk']:5.2f} (max {d['best_sk']:5.2f})")
        print(f"{lbl:24s} | {cells[0]:24s} | {cells[1]:24s} | {cells[2]:24s}")

    # ------------------------------------------------------------------
    # Table V: Eagle 2x4 Grid & Noiseless 1D Control
    # ------------------------------------------------------------------
    print("\n=== TABLE V: EAGLE 2x4 PLANAR GRID & NOISELESS 1D CONTROL (8q) ===")
    g2d = upg["grid_2d_eagle"]["summary_mlp"]
    nl8 = audit["benchmarks"]["noiseless_1d_heis"]["summary_mlp"]
    nl8_p3 = p3["noiseless_1d_heis"]["summary_mlp"]
    print(f"{'Method':24s} | {'Eagle 2x4 Grid (rho / Top-k)':28s} | {'Noiseless 1D (rho / Top-k)':28s}")
    print("-" * 86)
    for k, lbl in rows_iv:
        d1 = g2d[k]
        d2 = nl8_p3[k] if k == "Scalar_Moment" else nl8[k]
        print(f"{lbl:24s} | {d1['rho_mean']:.3f} / {d1['mean_sk']:5.2f} (max {d1['best_sk']:5.2f})   | {d2['rho_mean']:.3f} / {d2['mean_sk']:5.2f} (max {d2['best_sk']:5.2f})")

    # ------------------------------------------------------------------
    # Table VI: Spatially Uneven IBM Subchains (Brisbane 18.7x, Torino 27.5x)
    # ------------------------------------------------------------------
    print("\n=== TABLE VI: SPATIALLY UNEVEN IBM SUBCHAINS (8q) ===")
    print(f"{'Method':24s} | {'Brisbane 18.7x (rho / Top-k)':28s} | {'Torino 27.5x (rho / Top-k)':28s}")
    print("-" * 86)
    for k, lbl in rows_iv:
        d1 = p3["brisbane_uneven_heis"]["summary_mlp"][k] if k == "Scalar_Moment" else audit["benchmarks"]["brisbane_uneven_heis"]["summary_mlp"][k]
        d2 = p3["torino_uneven_heis"]["summary_mlp"][k] if k == "Scalar_Moment" else audit["benchmarks"]["torino_uneven_heis"]["summary_mlp"][k]
        print(f"{lbl:24s} | {d1['rho_mean']:.3f} / {d1['mean_sk']:5.2f} (max {d1['best_sk']:5.2f})   | {d2['rho_mean']:.3f} / {d2['mean_sk']:5.2f} (max {d2['best_sk']:5.2f})")
    nb_b = p3["brisbane_uneven_heis"]["nadeau_bengio"]["PT5_vs_PauliTrace_Noiseless"]["rho"]
    nb_t = p3["torino_uneven_heis"]["nadeau_bengio"]["PT5_vs_PauliTrace_Noiseless"]["rho"]
    print(f"Calibrated vs noiseless p_NB: Brisbane delta={nb_b['mean_diff']:+.4f} (p_NB={nb_b['p_nb']}), Torino delta={nb_t['mean_diff']:+.4f} (p_NB={nb_t['p_nb']})")

    # ------------------------------------------------------------------
    # Table VII: Live Quafu Baihua 156-Qubit Superconducting QPU (39 circuits)
    # ------------------------------------------------------------------
    print("\n=== TABLE VII: LIVE QUAFU BAIHUA 156-QUBIT PROCESSOR (39 CIRCUITS, 10x5-FOLD CV) ===")
    plan = json.loads((REPO_ROOT / "data" / "hardware" / "baihua_8q_circuits_and_calib.json").read_text(encoding="utf-8"))
    counts = json.loads((REPO_ROOT / "data" / "hardware" / "baihua_8q_raw_counts.json").read_text(encoding="utf-8"))
    decoded = decode_heisenberg_energies(plan["n_circuits"], counts["results"], n_qubits=8)
    np_baihua = build_baihua_noise_param(plan["baihua_calib"])
    ham_8 = build_hamiltonian_paulis("heisenberg", chain_edges(8), 8)
    pts_live = [
        extract_paulitrace_descriptors(plan["circuits"][ci]["decs"], 8, ham_8, np_baihua, noisy=True, max_terms=256)
        for ci in decoded["valid_indices"]
    ]
    r_live_s = float(spearmanr([p["log_S_surv"] for p in pts_live], decoded["neg_energy_mitigated"]).statistic)
    print(f"Live raw-count check: {len(decoded['valid_indices'])} valid circuits, univariate rho(log S_surv, -E_mit) = {r_live_s:+.4f}")

    bh_mit = iso["baihua_iso_readout"]["cv"]["spam_mitigated"]["summary"]
    bh_raw = iso["baihua_iso_readout"]["cv"]["raw_unmitigated"]["summary"]
    print(f"{'Method':26s} | {'Mitigated MLP rho (Top-5)':25s} | {'Mitigated Ridge rho':19s} | {'Raw MLP rho':11s}")
    print("-" * 90)
    for k, lbl in [
        ("Scalar_Moment", "Scalar moment (1d)"),
        ("Gate_Counts", "Gate counts (2d)"),
        ("Graph-Measure", "Graph-Measure (9d)"),
        ("Hardware_DAG", "Calibrated DAG (8d)"),
        ("AFTP-QAS", "AFTP-QAS (6d)"),
        ("PauliTrace_Noiseless", "PauliTrace (nl., 5d)"),
        ("PauliTrace_TFIM_mismatch", "PauliTrace (TFIM H)"),
        ("PauliTrace_RandH_mismatch", "PauliTrace (Random H)"),
        ("PauliTrace_wo_Meff", "PauliTrace w/o M_eff"),
        ("PauliTrace", "PauliTrace (5d)"),
        ("AFTP-QAS+PauliTrace", "PT + AFTP-QAS (11d)"),
    ]:
        dm, dr = bh_mit[k], bh_raw[k]
        print(f"{lbl:26s} | {dm['mlp_rho_mean']:.3f} +/- {dm['mlp_rho_std']:.3f} ({dm['mlp_top5_mean']:5.2f}) | {dm['ridge_rho_mean']:19.3f} | {dr['mlp_rho_mean']:11.3f}")

    # ------------------------------------------------------------------
    # Table VIII: Large-Qubit Noiseless Scaling (12q & 16q, 3-Restart)
    # ------------------------------------------------------------------
    print("\n=== TABLE VIII: LARGE-QUBIT SCALING (n = 12 & n = 16, 3-RESTART LABELS) ===")
    s12, s16 = upg["heis_12q_3start"]["summary_mlp"], upg["heis_16q_3start"]["summary_mlp"]
    print(f"CPU vs GPU extraction speedup: n=12 -> {scale['heis_12q']['cpu_vs_gpu_speedup']:.1f}x, n=16 -> {scale['heis_16q']['cpu_vs_gpu_speedup']:.1f}x")
    print(f"{'Method':24s} | {'12q (rho / Top-k / max)':26s} | {'16q (rho / Top-k / max)':26s}")
    print("-" * 82)
    for k, lbl in [
        ("Random", "Random"),
        ("Scalar_Moment", "Scalar moment (1d)"),
        ("Gate_Counts", "Gate counts (2d)"),
        ("Graph-Measure", "Graph-Measure (9d)"),
        ("Hardware_DAG", "Circuit DAG (5d)"),
        ("AFTP-QAS", "AFTP-QAS (6d)"),
        ("PauliTrace", "PauliTrace (5d)"),
        ("Haar_Expr+PauliTrace", "PT + Haar expr. (6d)"),
        ("AFTP-QAS+PauliTrace", "PT + AFTP-QAS (11d)"),
    ]:
        d12, d16 = s12[k], s16[k]
        print(f"{lbl:24s} | {d12['rho_mean']:.3f} / {d12['mean_sk']:5.2f} / {d12['best_sk']:5.2f}      | {d16['rho_mean']:.3f} / {d16['mean_sk']:5.2f} / {d16['best_sk']:5.2f}")

    # ------------------------------------------------------------------
    # Table IX: Mechanism Ablations & Label-Budget Curves
    # ------------------------------------------------------------------
    print("\n=== TABLE IX: MECHANISM ABLATIONS (HELD-OUT SPEARMAN RHO, N_train = 100) ===")
    ab_pools = [
        ("Heron 1D", p3["heron_1d_heis"]["summary_mlp"]),
        ("Eagle 1D", p3["eagle_1d_heis"]["summary_mlp"]),
        ("Eagle TFIM", p3["eagle_1d_tfim"]["summary_mlp"]),
        ("Eagle 2x4", upg["grid_2d_eagle"]["summary_mlp"]),
        ("Bris. Un.", p3["brisbane_uneven_heis"]["summary_mlp"]),
        ("16q Chain", upg["heis_16q_3start"]["summary_mlp"]),
    ]
    hdr = f"{'Ablation Variant':28s} | " + " | ".join(f"{n:9s}" for n, _ in ab_pools)
    print(hdr)
    print("-" * len(hdr))
    for k, lbl in [
        ("Scalar_Moment", "Scalar moment (1d)"),
        ("Gate_Counts+Scalar_Moment", "Gate counts + log V_diag"),
        ("PauliTrace_H_mismatch_swap", "PauliTrace (Swapped H)"),
        ("PauliTrace_H_mismatch_rand", "PauliTrace (Random H)"),
        ("PauliTrace_wo_Meff", "PauliTrace w/o M_eff (4d)"),
        ("PauliTrace", "PauliTrace (full, 5d)"),
    ]:
        vals = " | ".join(f"{sm[k]['rho_mean']:9.3f}" for _, sm in ab_pools)
        print(f"{lbl:28s} | {vals}")


if __name__ == "__main__":
    main()
