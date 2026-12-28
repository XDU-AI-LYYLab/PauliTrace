"""
Zero-SWAP Native Compilation and SPAM Readout Decoding for the Live
156-Qubit Quafu Baihua Superconducting Processor.

All offline decoding and calibration routines run purely on local data with
no cloud dependency. Optional live QPU submission reads credentials solely
from the QUAFU_API_TOKEN environment variable when explicitly requested.
"""

import math
import os

import numpy as np


_MAT_I = np.eye(2, dtype=np.complex128)
_MAT_H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
_MAT_SDG = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)


def _mat_rx(t: float):
    return np.array([[math.cos(t / 2), -1j * math.sin(t / 2)], [-1j * math.sin(t / 2), math.cos(t / 2)]], dtype=np.complex128)


def _mat_ry(t: float):
    return np.array([[math.cos(t / 2), -math.sin(t / 2)], [math.sin(t / 2), math.cos(t / 2)]], dtype=np.complex128)


def _mat_rz(t: float):
    return np.array([[np.exp(-0.5j * t), 0.0], [0.0, np.exp(0.5j * t)]], dtype=np.complex128)


def _wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def su2_zyz(U: np.ndarray):
    """Exact ZYZ decomposition U ~ RZ(gamma) @ RY(beta) @ RZ(alpha) up to global phase."""
    det = np.linalg.det(U)
    V = U / np.sqrt(det)
    c = float(np.clip(abs(V[0, 0]), 0.0, 1.0))
    s = float(np.clip(abs(V[1, 0]), 0.0, 1.0))
    beta = 2.0 * math.atan2(s, c)
    if s < 1e-10:
        alpha = 0.0
        gamma = _wrap_pi(2.0 * float(np.angle(V[1, 1])))
    elif c < 1e-10:
        alpha = 0.0
        gamma = _wrap_pi(2.0 * float(np.angle(V[1, 0])))
    else:
        p00, p10 = float(np.angle(V[0, 0])), float(np.angle(V[1, 0]))
        alpha = _wrap_pi(-p00 - p10)
        gamma = _wrap_pi(p10 - p00)
    return alpha, beta, gamma


def compile_to_native_cz(decisions, params, n_qubits: int = 8, basis: str = "Z"):
    """
    Fuse single-qubit layers into native {RZ, RY} and emit zero-SWAP CZ chains
    with terminal Pauli measurement basis rotations (X -> H, Y -> H S^dag, Z -> I).
    """
    prim = []
    for a in decisions:
        g = a["gate"].upper()
        ws = [int(w) for w in a["wires"]]
        pidx = a.get("param_idx", None)
        th = float(params[pidx]) if pidx is not None else 0.0
        if g == "RX":
            prim.append(("1q", ws[0], _mat_rx(th)))
        elif g == "RY":
            prim.append(("1q", ws[0], _mat_ry(th)))
        elif g == "RZ":
            prim.append(("1q", ws[0], _mat_rz(th)))
        elif g == "CZ":
            prim.append(("cz", ws[0], ws[1]))
    for q in range(n_qubits):
        if basis == "X":
            prim.append(("1q", q, _MAT_H))
        elif basis == "Y":
            prim.append(("1q", q, _MAT_H @ _MAT_SDG))

    pending = [_MAT_I.copy() for _ in range(n_qubits)]
    emitted = [False] * n_qubits
    out = []
    for item in prim:
        if item[0] == "1q":
            pending[item[1]] = item[2] @ pending[item[1]]
        else:
            _, u, v = item
            for q in (u, v):
                a, b, g = su2_zyz(pending[q])
                if abs(b) < 1e-9:
                    pending[q] = _mat_rz(_wrap_pi(a + g))
                else:
                    if emitted[q] and abs(a) > 1e-9:
                        out.append(("rz", q, a))
                    out.append(("ry", q, b))
                    emitted[q] = True
                    pending[q] = _mat_rz(g)
            out.append(("cz", u, v))
    for q in range(n_qubits):
        a, b, _ = su2_zyz(pending[q])
        if abs(b) >= 1e-9:
            if emitted[q] and abs(a) > 1e-9:
                out.append(("rz", q, a))
            out.append(("ry", q, b))
    return out


def to_openqasm2(ops, phys_qubits, qreg_size: int = 156) -> str:
    """Serialize native {rz, ry, cz} operations onto physical qubits with zero SWAPs."""
    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{qreg_size}];",
        f"creg c[{len(phys_qubits)}];",
    ]
    for op in ops:
        if op[0] == "rz":
            lines.append(f"rz({op[2]:.10f}) q[{phys_qubits[op[1]]}];")
        elif op[0] == "ry":
            lines.append(f"ry({op[2]:.10f}) q[{phys_qubits[op[1]]}];")
        elif op[0] == "cz":
            lines.append(f"cz q[{phys_qubits[op[1]]}],q[{phys_qubits[op[2]]}];")
    for i, pq in enumerate(phys_qubits):
        lines.append(f"measure q[{pq}] -> c[{i}];")
    return "\n".join(lines) + "\n"


def build_baihua_noise_param(baihua_calib: dict) -> dict:
    """Convert live Quafu Baihua chain calibration into a PauliTrace noise dictionary."""
    t1 = {int(k): float(v) for k, v in baihua_calib["t1"].items()}
    t2 = {int(k): float(v) for k, v in baihua_calib["t2"].items()}
    ro = {int(k): float(v) for k, v in baihua_calib["ro"].items()}
    n_qubits = len(t1)
    p_double, t_2q = {}, {}
    for ek, err in baihua_calib["cz_err"].items():
        u, v = (int(x) for x in ek.split("-"))
        p_double[(u, v)] = float(err)
        p_double[(v, u)] = float(err)
        t_2q[(u, v)] = 60e-9
        t_2q[(v, u)] = 60e-9
    return {
        "type": "advanced",
        "mode": "ALAP",
        "T1": t1,
        "T2": t2,
        "t_1q": {q: 30e-9 for q in range(n_qubits)},
        "t_2q": t_2q,
        "p_single": {q: 1.5e-3 for q in range(n_qubits)},
        "p_double": p_double,
        "p_measure": ro,
        "rb_includes_thermal": True,
    }


def decode_heisenberg_energies(n_circuits: int, results: list, n_qubits: int = 8):
    """
    Decode raw and factorized SPAM-mitigated 1D Heisenberg negated energies (-E)
    directly from live Quafu Baihua bitstring count histograms.

    Expects `results` to hold 3 * n_circuits basis tasks (X, Y, Z per circuit)
    followed by 2 SPAM calibration probes (|0...0> and |1...1>).
    """
    valid_idx = [
        ci for ci in range(n_circuits)
        if results[3 * ci].get("counts")
        and results[3 * ci + 1].get("counts")
        and results[3 * ci + 2].get("counts")
    ]
    c0 = results[-2]["counts"]
    c1 = results[-1]["counts"]

    def _p1(counts, q):
        tot = sum(counts.values()) or 1
        return sum(v for bs, v in counts.items() if bs[n_qubits - 1 - q] == "1") / tot

    scales = [max(0.4, _p1(c1, q) - _p1(c0, q)) for q in range(n_qubits)]
    neg_e_raw, neg_e_mit = [], []
    for ci in valid_idx:
        e_raw, e_mit = 0.0, 0.0
        for bi in range(3):
            cnts = results[3 * ci + bi]["counts"]
            tot = sum(cnts.values()) or 1
            for b in range(n_qubits - 1):
                p0, p1 = n_qubits - 1 - b, n_qubits - 2 - b
                zz = sum((1.0 if bs[p0] == bs[p1] else -1.0) * v for bs, v in cnts.items()) / tot
                e_raw += zz
                e_mit += zz / (scales[b] * scales[b + 1])
        neg_e_raw.append(float(-e_raw))
        neg_e_mit.append(float(-e_mit))

    return {
        "valid_indices": valid_idx,
        "spam_scales": scales,
        "neg_energy_raw": np.array(neg_e_raw, dtype=np.float64),
        "neg_energy_mitigated": np.array(neg_e_mit, dtype=np.float64),
    }


def submit_to_quafu(qasms: list, target: str = "Baihua", shots: int = 2048, job_name: str = "paulitrace_heis8q"):
    """
    Optional helper for submitting compiled zero-SWAP QASM circuits to Quafu.
    Requires the user's own `quafu` SDK installation and QUAFU_API_TOKEN env var.
    """
    token = os.environ.get("QUAFU_API_TOKEN")
    if not token:
        raise RuntimeError("Set the QUAFU_API_TOKEN environment variable before submitting live hardware jobs.")
    import quafu  # Optional runtime import

    client = quafu.Client(base_url="https://quafu.com.cn", api_token=token)
    return client.submit(qasms, target=target, shots=shots, compiler="none", name=job_name)
