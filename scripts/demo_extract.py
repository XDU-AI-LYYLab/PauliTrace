#!/usr/bin/env python3
"""
Fast standalone CPU smoke test for PauliTrace.

1. Extracts the five canonical PauliTrace descriptors on sample 8-qubit circuits
   from the calibrated IBM Heron benchmark pool and reports extraction latency.
2. Decodes live 156-qubit Quafu Baihua measurement counts directly from raw
   2,048-shot bitstring histograms and verifies zero-training Spearman correlation
   of calibrated PauliTrace descriptors against SPAM-mitigated hardware energies.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from paulitrace import (
    PAULITRACE_5D_KEYS,
    build_hamiltonian_paulis,
    chain_edges,
    deserialize_noise_param,
    extract_paulitrace_descriptors,
)
from paulitrace.baihua_hardware import build_baihua_noise_param, decode_heisenberg_energies


def main():
    # 1. Sample descriptor extraction on IBM Heron 1D Heisenberg (8q)
    heron_path = REPO_ROOT / "data" / "benchmarks" / "heron_1d_heis_8q.json"
    heron = json.loads(heron_path.read_text(encoding="utf-8"))
    noise_cfg = deserialize_noise_param(heron["noise_param"])
    edges = [tuple(e) for e in heron["edges"]]
    ham_heis = build_hamiltonian_paulis("heisenberg", edges, n_qubits=8)

    sample = heron["records"][:50]
    t0 = time.perf_counter()
    descs = [
        extract_paulitrace_descriptors(r["decs"], 8, ham_heis, noise_cfg, noisy=True, max_terms=256)
        for r in sample
    ]
    ms_per_circ = (time.perf_counter() - t0) * 1000.0 / len(sample)

    print("=== PauliTrace CPU Smoke Test (IBM Heron 1D Heisenberg, n = 8) ===")
    print(f"Extracted {len(sample)} circuits on CPU in {ms_per_circ:.2f} ms/circuit (K_beam = 256).")
    print("First circuit descriptors:")
    for k in PAULITRACE_5D_KEYS:
        print(f"  {k:12s} = {descs[0][k]:+.6f}")

    # 2. Live Quafu Baihua decoding + calibrated descriptor check
    plan = json.loads((REPO_ROOT / "data" / "hardware" / "baihua_8q_circuits_and_calib.json").read_text(encoding="utf-8"))
    counts = json.loads((REPO_ROOT / "data" / "hardware" / "baihua_8q_raw_counts.json").read_text(encoding="utf-8"))
    decoded = decode_heisenberg_energies(plan["n_circuits"], counts["results"], n_qubits=8)
    valid_idx = decoded["valid_indices"]
    y_mit = decoded["neg_energy_mitigated"]

    np_baihua = build_baihua_noise_param(plan["baihua_calib"])
    ham_8 = build_hamiltonian_paulis("heisenberg", chain_edges(8), n_qubits=8)
    pt_cal = [
        extract_paulitrace_descriptors(plan["circuits"][ci]["decs"], 8, ham_8, np_baihua, noisy=True, max_terms=256)
        for ci in valid_idx
    ]
    pt_nl = [
        extract_paulitrace_descriptors(plan["circuits"][ci]["decs"], 8, ham_8, None, noisy=False, max_terms=256)
        for ci in valid_idx
    ]

    print(f"\n=== Live Quafu Baihua QPU Decoding ({len(valid_idx)} complete circuits, 2,048 shots/basis) ===")
    print(f"SPAM calibration scales : {[round(s, 3) for s in decoded['spam_scales']]}")
    print(f"Mitigated -E range      : [{y_mit.min():.3f}, {y_mit.max():.3f}]")
    print("Zero-training univariate Spearman rho against live SPAM-mitigated hardware energies:")
    for k in PAULITRACE_5D_KEYS:
        r_cal = float(spearmanr([p[k] for p in pt_cal], y_mit).statistic)
        r_nl = float(spearmanr([p[k] for p in pt_nl], y_mit).statistic)
        print(f"  {k:12s} : calibrated = {r_cal:+.4f}   |   noiseless = {r_nl:+.4f}")


if __name__ == "__main__":
    main()
