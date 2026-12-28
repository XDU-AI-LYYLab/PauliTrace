#!/usr/bin/env python3
"""
Fresh End-to-End Prescreening Audit from Raw Benchmark Pools and Live Baihua Counts.

Re-extracts PauliTrace (5d) descriptors directly from the raw circuit gate lists in
data/benchmarks/ and data/hardware/, runs the 20-split regularized MLP evaluation
(and 10x5-fold CV on live Baihua hardware), and reports Nadeau-Bengio paired tests.

Usage examples:
  python3 scripts/run_prescreening_audit.py --pools heron_1d_heis baihua_live
  python3 scripts/run_prescreening_audit.py --pools all --n-splits 20
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from paulitrace import (
    PAULITRACE_5D_KEYS,
    build_hamiltonian_paulis,
    build_random_pauli_hamiltonian,
    chain_edges,
    deserialize_noise_param,
    extract_hardware_dag_descriptors,
    extract_paulitrace_descriptors,
)
from paulitrace.baihua_hardware import build_baihua_noise_param, decode_heisenberg_energies
from paulitrace.evaluation import make_regressor, nadeau_bengio_test, paired_bootstrap_ci

POOL_SPECS = {
    "heron_1d_heis": ("heron_1d_heis_8q.json", "heisenberg", "tfim", True, "neg_energy"),
    "eagle_1d_heis": ("eagle_1d_heis_8q.json", "heisenberg", "tfim", True, "neg_energy"),
    "eagle_1d_tfim": ("eagle_1d_tfim_8q.json", "tfim", "heisenberg", True, "neg_energy"),
    "eagle_2x4_grid": ("eagle_2x4_grid_heis_8q.json", "heisenberg", "tfim", True, "neg_energy"),
    "noiseless_1d_heis": ("eagle_1d_heis_8q.json", "heisenberg", "tfim", False, "neg_energy_noiseless"),
    "brisbane_uneven_heis": ("brisbane_uneven_heis_8q.json", "heisenberg", "tfim", True, "neg_energy"),
    "torino_uneven_heis": ("torino_uneven_heis_8q.json", "heisenberg", "tfim", True, "neg_energy"),
}


def audit_simulated_pool(pool_key: str, n_splits: int = 20, n_train: int = 100, k_sel: int = 10, max_terms: int = 256):
    fname, h_match, h_swap, use_noise, y_key = POOL_SPECS[pool_key]
    raw = json.loads((REPO_ROOT / "data" / "benchmarks" / fname).read_text(encoding="utf-8"))
    recs = raw["records"]
    n_pool = len(recs)
    edges = [tuple(e) for e in raw["edges"]]
    noise_cfg = deserialize_noise_param(raw["noise_param"]) if use_noise else None

    ham_m = build_hamiltonian_paulis(h_match, edges, 8)
    ham_s = build_hamiltonian_paulis(h_swap, edges, 8)
    ham_r = build_random_pauli_hamiltonian(8, len(ham_m), seed=2026)

    t0 = time.perf_counter()
    pt_m = [extract_paulitrace_descriptors(r["decs"], 8, ham_m, noise_cfg, noisy=use_noise, max_terms=max_terms) for r in recs]
    pt_ms = (time.perf_counter() - t0) * 1000.0 / n_pool
    pt_nl = [extract_paulitrace_descriptors(r["decs"], 8, ham_m, None, noisy=False, max_terms=max_terms) for r in recs]
    pt_sw = [extract_paulitrace_descriptors(r["decs"], 8, ham_s, noise_cfg, noisy=use_noise, max_terms=max_terms) for r in recs]
    pt_rn = [extract_paulitrace_descriptors(r["decs"], 8, ham_r, noise_cfg, noisy=use_noise, max_terms=max_terms) for r in recs]

    y = np.array([r[y_key] for r in recs], dtype=np.float64)

    X_map = {
        "Scalar_Moment": np.array([[p["log_V_diag"]] for p in pt_m], dtype=np.float64),
        "Gate_Counts": np.array([[r["feats"]["M_param"], r["feats"]["N_ent"]] for r in recs], dtype=np.float64),
        "Graph-Measure": np.array([list(r["gm"]) for r in recs], dtype=np.float64),
        "Hardware_DAG": np.array([
            [r["feats"][k] for k in ("M_param", "N_ent", "R_red", "L_mean", "JSD_hw", "C_gate", "L_idle", "tau_rel")]
            for r in recs
        ], dtype=np.float64),
        "AFTP-QAS": np.array([
            [r["expressibility"], r["trainability"], r["snip"], r["feats"]["L_mean"], r["feats"]["width"], r["feats"]["N_ent"]]
            for r in recs
        ], dtype=np.float64),
        "PauliTrace_H_swap": np.array([[p[k] for k in PAULITRACE_5D_KEYS] for p in pt_sw], dtype=np.float64),
        "PauliTrace_H_rand": np.array([[p[k] for k in PAULITRACE_5D_KEYS] for p in pt_rn], dtype=np.float64),
        "PauliTrace_Noiseless": np.array([[p[k] for k in PAULITRACE_5D_KEYS] for p in pt_nl], dtype=np.float64),
        "PauliTrace_wo_Meff": np.array([[p[k] for k in PAULITRACE_5D_KEYS[:4]] for p in pt_m], dtype=np.float64),
        "PauliTrace": np.array([[p[k] for k in PAULITRACE_5D_KEYS] for p in pt_m], dtype=np.float64),
    }
    X_map["AFTP-QAS+PauliTrace"] = np.hstack([X_map["AFTP-QAS"], X_map["PauliTrace"]])

    splits = [
        (np.random.default_rng(202600 + sp).permutation(n_pool)[:n_train],
         np.random.default_rng(202600 + sp).permutation(n_pool)[n_train:])
        for sp in range(n_splits)
    ]

    per_s = {}
    for name, X in X_map.items():
        rhos, means = [], []
        for tr, te in splits:
            mdl = make_regressor("MLP_CV", n_jobs=1)
            mdl.fit(X[tr], y[tr])
            preds = mdl.predict(X[te])
            rhos.append(float(spearmanr(preds, y[te]).statistic))
            means.append(float(np.mean(y[te][np.argsort(preds)[-k_sel:]])))
        per_s[name] = {"rho": rhos, "mean": means}

    print(f"\n=== [{pool_key}] (N={n_pool}, N_train={n_train}, {n_splits} splits, PauliTrace={pt_ms:.2f} ms/circ) ===")
    for name, vals in per_s.items():
        print(f"  {name:24s} | rho = {np.mean(vals['rho']):.3f} +/- {np.std(vals['rho'], ddof=1):.3f} | Top-{k_sel} -E = {np.mean(vals['mean']):5.2f}")
    nb_nl = nadeau_bengio_test(per_s["PauliTrace"]["rho"], per_s["PauliTrace_Noiseless"]["rho"], n_train, n_pool - n_train)
    nb_sw = nadeau_bengio_test(per_s["PauliTrace"]["rho"], per_s["PauliTrace_H_swap"]["rho"], n_train, n_pool - n_train)
    print(f"  p_NB (PT vs Noiseless) = {nb_nl['p_nb']} (delta={nb_nl['mean_diff']:+.4f}) | p_NB (PT vs Swapped H) = {nb_sw['p_nb']} (delta={nb_sw['mean_diff']:+.4f})")


def audit_baihua_live(n_repeats: int = 10, max_terms: int = 256):
    plan = json.loads((REPO_ROOT / "data" / "hardware" / "baihua_8q_circuits_and_calib.json").read_text(encoding="utf-8"))
    counts = json.loads((REPO_ROOT / "data" / "hardware" / "baihua_8q_raw_counts.json").read_text(encoding="utf-8"))
    decoded = decode_heisenberg_energies(plan["n_circuits"], counts["results"], n_qubits=8)
    valid_idx = decoded["valid_indices"]
    y_mit = decoded["neg_energy_mitigated"]

    np_baihua = build_baihua_noise_param(plan["baihua_calib"])
    edges = chain_edges(8)
    ham_h = build_hamiltonian_paulis("heisenberg", edges, 8)
    ham_t = build_hamiltonian_paulis("tfim", edges, 8)

    circuits = [plan["circuits"][ci] for ci in valid_idx]
    pt_cal = [extract_paulitrace_descriptors(c["decs"], 8, ham_h, np_baihua, noisy=True, max_terms=max_terms) for c in circuits]
    pt_nl = [extract_paulitrace_descriptors(c["decs"], 8, ham_h, None, noisy=False, max_terms=max_terms) for c in circuits]
    pt_tf = [extract_paulitrace_descriptors(c["decs"], 8, ham_t, np_baihua, noisy=True, max_terms=max_terms) for c in circuits]
    dag8 = [extract_hardware_dag_descriptors(c["decs"], 8, edges, np_baihua)[1] for c in circuits]

    X_hw = {
        "Scalar_Moment": np.array([[p["log_V_diag"]] for p in pt_cal], dtype=np.float64),
        "Gate_Counts": np.array([[c["n_params"], c["n_ent"]] for c in circuits], dtype=np.float64),
        "Graph-Measure": np.array([c["gm"] for c in circuits], dtype=np.float64),
        "Hardware_DAG": np.array([[f[k] for k in ("M_param", "N_ent", "R_red", "L_mean", "JSD_hw", "C_gate", "L_idle", "tau_rel")] for f in dag8], dtype=np.float64),
        "AFTP-QAS": np.array([[c["expressibility"], c["trainability"], c["snip"], c["L_mean"], c["width"], c["n_ent"]] for c in circuits], dtype=np.float64),
        "PauliTrace_TFIM": np.array([[p[k] for k in PAULITRACE_5D_KEYS] for p in pt_tf], dtype=np.float64),
        "PauliTrace_Noiseless": np.array([[p[k] for k in PAULITRACE_5D_KEYS] for p in pt_nl], dtype=np.float64),
        "PauliTrace": np.array([[p[k] for k in PAULITRACE_5D_KEYS] for p in pt_cal], dtype=np.float64),
    }

    print(f"\n=== [baihua_live] (Quafu Baihua 156q, N={len(valid_idx)} circuits, {n_repeats}x5-fold CV, MLP) ===")
    oof_store = {}
    for name, X in X_hw.items():
        rep_rhos, rep_top5 = [], []
        oof_sum = np.zeros(len(y_mit))
        for rep in range(n_repeats):
            kf = KFold(n_splits=5, shuffle=True, random_state=9000 + rep)
            oof = np.zeros(len(y_mit))
            for tr, te in kf.split(X):
                mdl = make_regressor("MLP_CV", n_jobs=1)
                mdl.fit(X[tr], y_mit[tr])
                oof[te] = mdl.predict(X[te])
            oof_sum += oof / n_repeats
            rep_rhos.append(float(spearmanr(oof, y_mit).statistic))
            rep_top5.append(float(np.mean(y_mit[np.argsort(oof)[-5:]])))
        oof_store[name] = oof_sum
        ci = paired_bootstrap_ci(y_mit, oof_sum)
        print(f"  {name:24s} | rho = {np.mean(rep_rhos):.3f} +/- {np.std(rep_rhos, ddof=1):.3f} (95% CI {ci}) | Top-5 -E = {np.mean(rep_top5):5.2f}")
    d_ci = paired_bootstrap_ci(y_mit, oof_store["PauliTrace"], oof_store["PauliTrace_Noiseless"])
    print(f"  Paired bootstrap 95% CI (PauliTrace - Noiseless): {d_ci}")


def main():
    ap = argparse.ArgumentParser(description="Run fresh PauliTrace prescreening audits from raw data.")
    ap.add_argument(
        "--pools",
        nargs="+",
        default=["heron_1d_heis", "baihua_live"],
        help="Pool names (or 'all'). Choices: " + ", ".join(list(POOL_SPECS) + ["baihua_live", "all"]),
    )
    ap.add_argument("--n-splits", type=int, default=20, help="Number of paired train/test splits (default: 20).")
    ap.add_argument("--max-terms", type=int, default=256, help="Top-K_beam width (default: 256).")
    args = ap.parse_args()

    targets = list(POOL_SPECS) + ["baihua_live"] if "all" in args.pools else args.pools
    for tgt in targets:
        if tgt == "baihua_live":
            audit_baihua_live(max_terms=args.max_terms)
        elif tgt in POOL_SPECS:
            audit_simulated_pool(tgt, n_splits=args.n_splits, max_terms=args.max_terms)
        else:
            raise ValueError(f"Unknown pool: {tgt}")


if __name__ == "__main__":
    main()
