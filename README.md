# PauliTrace: Hamiltonian- and Hardware-Aware Backward Pauli Propagation for Quantum Architecture Prescreening

Official code and benchmark data release accompanying the manuscript:

> **Hamiltonian- and Hardware-Aware Backward Pauli Propagation for Quantum Architecture Prescreening**

PauliTrace computes analytical second-moment backward Pauli propagation in the Heisenberg picture from a sparse target Hamiltonian $H = \sum_m c_m P_m$ through a hardware-native superconducting circuit and its calibrated as-late-as-possible (ALAP) pulse schedule. A single polynomial-time $O(L K_{\text{beam}})$ CPU pass (with zero $O(2^n)$ statevector simulation) extracts five scale-invariant physical descriptors:

1. $\log(\epsilon + S_{\text{surv}})$ (`log_S_surv`): surviving traceless Pauli weight at $t = 0$,
2. $\log(\epsilon + V_{\text{diag}})$ (`log_V_diag`): surviving diagonal $\{I, Z\}^n \setminus \{I^{\otimes n}\}$ weight accessible from $|0\rangle^{\otimes n}$,
3. $H_{\text{Pauli}}$ (`H_pauli`): Shannon entropy (bits) of the surviving Pauli distribution,
4. $\bar{w}_{\text{Pauli}}$ (`w_pauli`): weight-averaged Pauli support weight,
5. $M_{\text{eff}}$ (`M_eff`): count of active anti-commuting trainable parameters in the backward lightcone.

---

## Repository Structure

```text
paulitrace_release/
├── paulitrace/                        # Core Python package (CPU-only; PyTorch optional)
│   ├── __init__.py
│   ├── extractor.py                   # Core PauliTrace backward propagator & 5D descriptors
│   ├── hamiltonians.py                # Sparse Pauli Hamiltonians (Heisenberg, TFIM, random control)
│   ├── native_schedule.py             # Superconducting native timing, ALAP scheduling, Calibrated DAG & Graph-Measure
│   ├── evaluation.py                  # Default MLP, 5 regressors, Nadeau-Bengio p_NB, paired bootstrap CIs
│   ├── simulators.py                  # Optional PyTorch density-matrix & matrix-free statevector VQE engines
│   └── baihua_hardware.py             # Zero-SWAP Quafu Baihua native CZ compiler & SPAM readout decoder
├── scripts/
│   ├── demo_extract.py                # Fast (<1 s) CPU smoke test + live Baihua decoding verification
│   ├── reproduce_tables.py            # Reproduces Tables IV-IX & physical checks directly from data/
│   ├── reproduce_figures.py           # Regenerates publication vector figures (Figs. 2-4)
│   ├── run_prescreening_audit.py      # Re-runs fresh PauliTrace extraction & 20-split / 10x5-fold audits from raw data
│   └── run_scaling_benchmark.py       # Re-runs CPU latency benchmark (n = 4..100) + optional VQE runner
├── data/
│   ├── benchmarks/                    # Six raw 8-qubit simulated VQE pools (gate lists, noise profiles, labels)
│   ├── hardware/                      # Live 156-qubit Quafu Baihua circuits, calibration & raw 2,048-shot counts
│   └── results/                       # Aggregated benchmark, 12q/16q scaling, ablation, MC & Aer verification JSONs
├── figures/
│   └── fig1_framework.tex             # Pure vector TikZ source for Fig. 1 (Figs. 2-4 written here)
├── requirements.txt
└── LICENSE
```

---

## Quickstart

Install the lightweight CPU dependencies (Python $\ge 3.10$):

```bash
pip install -r requirements.txt
```

> **Note:** Core PauliTrace extraction (`paulitrace.extractor`), table reproduction, figure generation, and live *Quafu Baihua* decoding run purely on CPU without PyTorch or Qiskit. PyTorch is only needed if you invoke `paulitrace.simulators` to train new ground-truth VQE labels.

### 1. Instant CPU Smoke Test (< 1 s)

Extract PauliTrace descriptors on 50 IBM Heron circuits and verify zero-training live *Quafu Baihua* decoding from raw measurement counts:

```bash
python3 scripts/demo_extract.py
```

### 2. Reproduce All Manuscript Tables & Verification Checks

Print Tables IV–IX together with the Qiskit Aer density-matrix cross-check (MAE $2.54 \times 10^{-5}$ on Heron, $1.72 \times 10^{-5}$ on Eagle), the 40-circuit $n = 8$ Monte Carlo truncation check, and direct raw-count *Quafu Baihua* decoding:

```bash
python3 scripts/reproduce_tables.py
```

### 3. Regenerate Publication Figures (Figs. 2–4)

```bash
python3 scripts/reproduce_figures.py
```

This writes `fig2_main_benchmarks.{pdf,png}`, `fig3_noise_scaling_ansatz.{pdf,png}`, and `fig4_diagnostics_scaling.{pdf,png}` into `figures/`. The pure-vector TikZ source for Fig. 1 is provided in `figures/fig1_framework.tex` (`pdflatex figures/fig1_framework.tex`).

### 4. Re-Run Fresh Prescreening Audits from Raw Circuits

Re-extract PauliTrace features from raw gate lists and re-fit the regularized MLP across paired splits (or live *Quafu Baihua* 10×5-fold CV):

```bash
# Quick check on IBM Heron 1D Heisenberg + live Quafu Baihua QPU
python3 scripts/run_prescreening_audit.py --pools heron_1d_heis baihua_live

# Full audit across all packaged 8-qubit simulated pools and live Baihua hardware
python3 scripts/run_prescreening_audit.py --pools all --n-splits 20
```

### 5. Re-Run CPU Extraction Latency Scaling ($n = 4 \to 100$)

```bash
python3 scripts/run_scaling_benchmark.py --qubits 4 8 16 32 64 100
```

---

## Dataset Summary

| File | Benchmark / Artifact | Circuits | Notes |
| :--- | :--- | ---: | :--- |
| `data/benchmarks/heron_1d_heis_8q.json` | Uniform IBM Heron (`FakeFez`, CZ, 1D Heis) | 800 | Calibrated ALAP DM labels + HEA/HVA refs |
| `data/benchmarks/eagle_1d_heis_8q.json` | Uniform IBM Eagle (`FakeBrisbane`, ECR, 1D Heis) | 800 | Includes both calibrated & noiseless 1D labels |
| `data/benchmarks/eagle_1d_tfim_8q.json` | Uniform IBM Eagle (`FakeBrisbane`, ECR, 1D TFIM) | 600 | Transverse-field Ising control |
| `data/benchmarks/eagle_2x4_grid_heis_8q.json` | Uniform IBM Eagle 2×4 planar grid (ECR, Heis) | 600 | 2D cyclic topology + HEA/HVA refs |
| `data/benchmarks/brisbane_uneven_heis_8q.json` | Spatially uneven IBM Brisbane subchain (18.7×) | 600 | Heterogeneous 2q error spread |
| `data/benchmarks/torino_uneven_heis_8q.json` | Spatially uneven IBM Torino subchain (27.5×) | 600 | Heterogeneous 2q error spread |
| `data/hardware/baihua_8q_circuits_and_calib.json` | Live *Quafu Baihua* 156q QPU (4.9× spread) | 40 | Gate lists, baseline proxies, zero-SWAP QASM, live calibration |
| `data/hardware/baihua_8q_raw_counts.json` | Live *Quafu Baihua* raw measurement counts | 122 tasks | 3 Pauli bases × 40 circuits + 2 SPAM probes (2,048 shots/task; 39 complete circuits) |
| `data/results/*.json` | Aggregated 8q, 12q/16q 3-restart, ablation, MC & Aer summaries | — | Directly powers `reproduce_tables.py` and `reproduce_figures.py` |

All hardware job and task identifiers in `data/hardware/` and `data/results/` have been anonymized, and no API credentials are stored in this repository. Optional live cloud execution in `paulitrace/baihua_hardware.py` reads credentials exclusively from the `QUAFU_API_TOKEN` environment variable.

---

## License

Released under the [MIT License](LICENSE).
