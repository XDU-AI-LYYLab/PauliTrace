#!/usr/bin/env python3
"""
CPU Extraction Latency Scaling Benchmark (n = 4 to 100 Qubits)
and Optional GPU Matrix-Free 1D Heisenberg VQE Runner (n = 12, 16).

Default CPU mode runs in a few seconds on any laptop without PyTorch and
reproduces the polynomial CPU scaling curves in Fig. 4(c).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from paulitrace import build_hamiltonian_paulis, chain_edges, extract_paulitrace_descriptors


def sample_random_chain_circuit(n_qubits: int, n_params: int, n_ent: int, seed: int):
    rng = np.random.default_rng(seed)
    edges = chain_edges(n_qubits)
    tags = [0] * n_params + [1] * n_ent
    rng.shuffle(tags)
    decs, pidx = [], 0
    g1 = ("RX", "RY", "RZ")
    for tag in tags:
        if tag == 0:
            decs.append({"gate": g1[int(rng.integers(0, 3))], "wires": [int(rng.integers(0, n_qubits))], "param_idx": pidx})
            pidx += 1
        else:
            u, v = edges[int(rng.integers(0, len(edges)))]
            decs.append({"gate": "CZ", "wires": [u, v]})
    return decs


def make_uniform_heron_noise(n_qubits: int):
    edges = chain_edges(n_qubits)
    return {
        "type": "advanced",
        "mode": "ALAP",
        "T1": {q: 150e-6 for q in range(n_qubits)},
        "T2": {q: 130e-6 for q in range(n_qubits)},
        "t_1q": {q: 24e-9 for q in range(n_qubits)},
        "t_2q": {e: 84e-9 for e in edges},
        "p_single": {q: 2.5e-4 for q in range(n_qubits)},
        "p_double": {e: 3.0e-3 for e in edges},
        "p_measure": {q: 0.015 for q in range(n_qubits)},
        "rb_includes_thermal": True,
    }


def benchmark_cpu_latency(qubit_counts, n_circuits: int = 10, max_terms: int = 256):
    print(f"=== PauliTrace CPU Latency Benchmark (K_beam={max_terms}, {n_circuits} circuits/point) ===")
    print(f"{'n_qubits':>8s} | {'Fixed L=120 (ms/circ)':>22s} | {'Linear L=10n (ms/circ)':>22s}")
    print("-" * 60)
    for n in qubit_counts:
        edges = chain_edges(n)
        ham = build_hamiltonian_paulis("heisenberg", edges, n)
        noise = make_uniform_heron_noise(n)

        # Fixed circuit size L = 120 (72 1q + 48 2q)
        circs_fix = [sample_random_chain_circuit(n, 72, 48, seed=1000 * n + i) for i in range(n_circuits)]
        t0 = time.perf_counter()
        for decs in circs_fix:
            extract_paulitrace_descriptors(decs, n, ham, noise, noisy=True, max_terms=max_terms)
        ms_fix = (time.perf_counter() - t0) * 1000.0 / n_circuits

        # Linear circuit size L = 10n (6n 1q + 4n 2q)
        circs_lin = [sample_random_chain_circuit(n, 6 * n, 4 * n, seed=2000 * n + i) for i in range(n_circuits)]
        t0 = time.perf_counter()
        for decs in circs_lin:
            extract_paulitrace_descriptors(decs, n, ham, noise, noisy=True, max_terms=max_terms)
        ms_lin = (time.perf_counter() - t0) * 1000.0 / n_circuits

        print(f"{n:8d} | {ms_fix:22.2f} | {ms_lin:22.2f}")


def run_gpu_vqe_demo(n_qubits: int = 12):
    import torch
    from paulitrace.simulators import (
        compute_expressibility_sv_gpu,
        compute_grad_proxies_sv_gpu,
        exact_heisenberg_ground_energy,
        optimize_vqe_sv,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    e0, e1 = exact_heisenberg_ground_energy(n_qubits)
    decs = sample_random_chain_circuit(n_qubits, 3 * n_qubits, 2 * n_qubits, seed=42)
    t0 = time.perf_counter()
    best_e, neg_e = optimize_vqe_sv(decs, n_qubits, device, seed=101, max_steps=120)
    t_vqe = time.perf_counter() - t0
    t0 = time.perf_counter()
    expr = compute_expressibility_sv_gpu(decs, n_qubits, device, n_pairs=500)
    tr, snip = compute_grad_proxies_sv_gpu(decs, n_qubits, device, n_samples=16)
    t_sv = time.perf_counter() - t0
    print(f"\n[Matrix-Free Statevector VQE Demo on {device}, n={n_qubits}]")
    print(f"  Exact E0 = {e0:.4f}, E1 = {e1:.4f} | VQE -E = {neg_e:.4f} ({t_vqe:.2f}s)")
    print(f"  SV+grad proxies: E_Haar = {expr:.4f}, Var(grad) = {tr:.4f}, SNIP = {snip:.4f} ({t_sv:.2f}s)")


def main():
    ap = argparse.ArgumentParser(description="Benchmark PauliTrace CPU scaling (n=4..100) and optional VQE engine.")
    ap.add_argument("--qubits", type=int, nargs="+", default=[4, 8, 16, 32, 64, 100])
    ap.add_argument("--n-circuits", type=int, default=8)
    ap.add_argument("--max-terms", type=int, default=256)
    ap.add_argument("--vqe-demo", action="store_true", help="Also run a single matrix-free PyTorch VQE circuit.")
    ap.add_argument("--vqe-qubits", type=int, default=12)
    args = ap.parse_args()

    benchmark_cpu_latency(args.qubits, n_circuits=args.n_circuits, max_terms=args.max_terms)
    if args.vqe_demo:
        run_gpu_vqe_demo(n_qubits=args.vqe_qubits)


if __name__ == "__main__":
    main()
