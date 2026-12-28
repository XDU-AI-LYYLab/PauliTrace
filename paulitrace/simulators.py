"""
Differentiable PyTorch Simulation Engines for Ground-Truth VQE Labeling
and Statevector/Gradient Baseline Computation.

Requires PyTorch (optional dependency; not required by paulitrace.extractor).
Provides:
  1. CompiledNativeCircuit: Exact native-pulse superconducting Kraus density-matrix
     simulator matching Qiskit Aer (optimization_level=0, scheduling_method="alap")
     to MAE <= 2.54e-5 on IBM Heron and <= 1.72e-5 on IBM Eagle.
  2. Matrix-free PyTorch statevector engine for 1D Heisenberg VQE up to n = 16+
     qubits using H_Heis = sum_i (2 SWAP_{i,i+1} - I).
  3. Batched GPU Haar expressibility, gradient-variance trainability, and SNIP
     extractors for AFTP-QAS and Haar-expressibility baselines.
"""

import math
from collections import defaultdict

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
import torch

from paulitrace.native_schedule import (
    analyze_native_timing,
    exact_thermal_damping_params,
    lookup_edge,
    lookup_qubit,
    rb_error_to_residual_pl_depol,
)


# =============================================================================
# 1. Differentiable Native-Pulse Density-Matrix Kraus Simulator
# =============================================================================

def _apply_1q_unitary(rho, U, q, n_qubits):
    d = 1 << n_qubits
    left = 1 << q
    right = 1 << (n_qubits - 1 - q)
    u00, u01, u10, u11 = U[0, 0], U[0, 1], U[1, 0], U[1, 1]
    r = rho.reshape(left, 2, right * d)
    r0, r1 = r[:, 0, :], r[:, 1, :]
    n0 = u00 * r0 + u01 * r1
    n1 = u10 * r0 + u11 * r1
    rho = torch.stack((n0, n1), dim=1).reshape(d, left, 2, right)
    c0, c1 = rho[:, :, 0, :], rho[:, :, 1, :]
    m0 = u00.conj() * c0 + u01.conj() * c1
    m1 = u10.conj() * c0 + u11.conj() * c1
    return torch.stack((m0, m1), dim=2).reshape(d, d)


def _apply_1q_rz(rho, theta, q, n_qubits):
    d = 1 << n_qubits
    left = 1 << q
    right = 1 << (n_qubits - 1 - q)
    c = torch.cos(theta)
    s = torch.sin(theta)
    em = torch.complex(c, -s)
    ep = torch.complex(c, s)
    r = rho.reshape(left, 2, right, left, 2, right)
    r00 = r[:, 0, :, :, 0, :]
    r01 = r[:, 0, :, :, 1, :] * em
    r10 = r[:, 1, :, :, 0, :] * ep
    r11 = r[:, 1, :, :, 1, :]
    row0 = torch.stack((r00, r01), dim=3)
    row1 = torch.stack((r10, r11), dim=3)
    return torch.stack((row0, row1), dim=1).reshape(d, d)


def _apply_1q_therm_depol(rho, p_amp, p_phi, p_pl, q, n_qubits):
    if p_amp <= 0.0 and p_phi <= 0.0 and p_pl <= 0.0:
        return rho
    d = 1 << n_qubits
    left = 1 << q
    right = 1 << (n_qubits - 1 - q)
    r = rho.reshape(left, 2, right, left, 2, right)
    r00 = r[:, 0, :, :, 0, :]
    r01 = r[:, 0, :, :, 1, :]
    r10 = r[:, 1, :, :, 0, :]
    r11 = r[:, 1, :, :, 1, :]
    if p_amp > 0.0 or p_phi > 0.0:
        damp = math.sqrt(max(0.0, (1.0 - p_amp) * (1.0 - p_phi)))
        t00 = r00 + p_amp * r11
        t11 = (1.0 - p_amp) * r11
        t01 = damp * r01
        t10 = damp * r10
    else:
        t00, t01, t10, t11 = r00, r01, r10, r11
    if p_pl > 0.0:
        lam = (4.0 / 3.0) * p_pl
        c = 1.0 - lam
        half = 0.5 * lam
        tr_q = t00 + t11
        n00 = c * t00 + half * tr_q
        n11 = c * t11 + half * tr_q
        n01 = c * t01
        n10 = c * t10
    else:
        n00, n01, n10, n11 = t00, t01, t10, t11
    row0 = torch.stack((n00, n01), dim=3)
    row1 = torch.stack((n10, n11), dim=3)
    return torch.stack((row0, row1), dim=1).reshape(d, d)


def _apply_1q_thermal(rho, p_amp, p_phi, q, n_qubits):
    if p_amp <= 0.0 and p_phi <= 0.0:
        return rho
    lead = rho.shape[:-2]
    d = 1 << n_qubits
    left = 1 << q
    right = 1 << (n_qubits - 1 - q)
    r = rho.reshape(*lead, left, 2, right, left, 2, right)
    r00 = r[..., 0, :, :, 0, :]
    r01 = r[..., 0, :, :, 1, :]
    r10 = r[..., 1, :, :, 0, :]
    r11 = r[..., 1, :, :, 1, :]
    damp = math.sqrt(max(0.0, (1.0 - p_amp) * (1.0 - p_phi)))
    n00 = r00 + p_amp * r11
    n11 = (1.0 - p_amp) * r11
    n01 = damp * r01
    n10 = damp * r10
    row0 = torch.stack([n00, n01], dim=-2)
    row1 = torch.stack([n10, n11], dim=-2)
    return torch.stack([row0, row1], dim=-5).reshape(*lead, d, d)


def _apply_1q_bitflip(rho, p, q, n_qubits):
    if p <= 0.0:
        return rho
    lead = rho.shape[:-2]
    d = 1 << n_qubits
    left = 1 << q
    right = 1 << (n_qubits - 1 - q)
    r = rho.reshape(*lead, left, 2, right, left, 2, right)
    r00 = r[..., 0, :, :, 0, :]
    r01 = r[..., 0, :, :, 1, :]
    r10 = r[..., 1, :, :, 0, :]
    r11 = r[..., 1, :, :, 1, :]
    c = 1.0 - p
    n00 = c * r00 + p * r11
    n11 = p * r00 + c * r11
    n01 = c * r01 + p * r10
    n10 = p * r01 + c * r10
    row0 = torch.stack([n00, n01], dim=-2)
    row1 = torch.stack([n10, n11], dim=-2)
    return torch.stack([row0, row1], dim=-5).reshape(*lead, d, d)


def _apply_2q_depol(rho, p_pl, q0, q1, n_qubits):
    if p_pl <= 0.0:
        return rho
    lam = (16.0 / 15.0) * p_pl
    a, b = (q0, q1) if q0 < q1 else (q1, q0)
    lead = rho.shape[:-2]
    d = 1 << n_qubits
    l1 = 1 << a
    l2 = 1 << (b - a - 1)
    l3 = 1 << (n_qubits - 1 - b)
    r = rho.reshape(*lead, l1, 2, l2, 2, l3, l1, 2, l2, 2, l3)
    tr2 = (
        r[..., 0, :, 0, :, :, 0, :, 0, :]
        + r[..., 0, :, 1, :, :, 0, :, 1, :]
        + r[..., 1, :, 0, :, :, 1, :, 0, :]
        + r[..., 1, :, 1, :, :, 1, :, 1, :]
    )
    delta_a = torch.eye(2, dtype=rho.dtype, device=rho.device).reshape(1, 2, 1, 1, 1, 1, 2, 1, 1, 1)
    delta_b = torch.eye(2, dtype=rho.dtype, device=rho.device).reshape(1, 1, 1, 2, 1, 1, 1, 1, 2, 1)
    tr2_exp = tr2.reshape(*lead, l1, 1, l2, 1, l3, l1, 1, l2, 1, l3)
    out = (1.0 - lam) * r + (0.25 * lam) * (tr2_exp * (delta_a * delta_b))
    return out.reshape(*lead, d, d)


def _apply_2q_unitary(rho, U4, q0, q1, n_qubits):
    lead = rho.shape[:-2]
    d = 1 << n_qubits
    if q0 < q1:
        a, b = q0, q1
        U = U4.reshape(2, 2, 2, 2)
    else:
        a, b = q1, q0
        U = U4.reshape(2, 2, 2, 2).permute(1, 0, 3, 2).contiguous()
    l1 = 1 << a
    l2 = 1 << (b - a - 1)
    l3 = 1 << (n_qubits - 1 - b)
    r = rho.reshape(*lead, l1, 2, l2, 2, l3, d)
    r = torch.einsum("pqij,...xiyjzk->...xpyqzk", U, r)
    rho = r.reshape(*lead, d, d)
    r = rho.reshape(*lead, d, l1, 2, l2, 2, l3)
    r = torch.einsum("pqij,...dxiyjz->...dxpyqz", U.conj(), r)
    return r.reshape(*lead, d, d)


def _ecr_matrix(dtype, device):
    inv_s2 = 1.0 / math.sqrt(2.0)
    return torch.tensor(
        [
            [0.0, 0.0, inv_s2, 1j * inv_s2],
            [0.0, 0.0, 1j * inv_s2, inv_s2],
            [inv_s2, -1j * inv_s2, 0.0, 0.0],
            [-1j * inv_s2, inv_s2, 0.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )


def _sx_matrix(dtype, device):
    return 0.5 * torch.tensor(
        [[1.0 + 1.0j, 1.0 - 1.0j], [1.0 - 1.0j, 1.0 + 1.0j]],
        dtype=dtype,
        device=device,
    )


def _rz_fixed_matrix(angle: float, dtype, device):
    c = math.cos(0.5 * angle)
    s = math.sin(0.5 * angle)
    return torch.tensor([[complex(c, -s), 0.0j], [0.0j, complex(c, s)]], dtype=dtype, device=device)


def _rz_param_matrix(theta):
    half = 0.5 * theta
    c = torch.cos(half)
    s = torch.sin(half)
    z = torch.zeros_like(c)
    row0 = torch.stack([torch.complex(c, -s), torch.complex(z, z)], dim=-1)
    row1 = torch.stack([torch.complex(z, z), torch.complex(c, s)], dim=-1)
    return torch.stack([row0, row1], dim=-2)


class CompiledNativeCircuit:
    """Differentiable native-pulse PyTorch Kraus density-matrix simulator."""

    def __init__(self, decisions, n_qubits: int, noise_param=None, device="cuda", dtype=torch.complex64):
        self.n_qubits = int(n_qubits)
        self.d = 1 << self.n_qubits
        self.device = torch.device(device)
        self.cdtype = dtype
        self.rdtype = torch.float64 if dtype == torch.complex128 else torch.float32
        self.num_params = 1 + max([a["param_idx"] for a in decisions if a.get("param_idx") is not None], default=-1)

        self._sx_mat = _sx_matrix(self.cdtype, self.device)
        self._rz_pi2 = _rz_fixed_matrix(0.5 * math.pi, self.cdtype, self.device)
        self._rz_pi = _rz_fixed_matrix(math.pi, self.cdtype, self.device)
        self._rx_u1 = self._sx_mat @ self._rz_pi2
        self._rx_u2_left = self._rz_pi2 @ self._sx_mat
        self._ry_u2_left = self._rz_pi @ self._sx_mat
        self._ecr_mat = None
        self._cz_masks = {}
        self._cnot_perms = {}

        for act in decisions:
            g = act["gate"].upper()
            w = tuple(int(x) for x in act["wires"])
            if g == "ECR" and self._ecr_mat is None:
                self._ecr_mat = _ecr_matrix(self.cdtype, self.device)
            elif g == "CZ" and w not in self._cz_masks:
                a, b = w
                bit_a = 1 << (self.n_qubits - 1 - a)
                bit_b = 1 << (self.n_qubits - 1 - b)
                sgn = torch.tensor(
                    [-1.0 if ((s & bit_a) and (s & bit_b)) else 1.0 for s in range(self.d)],
                    dtype=self.rdtype,
                    device=self.device,
                )
                self._cz_masks[w] = torch.outer(sgn, sgn)
            elif g == "CNOT" and w not in self._cnot_perms:
                c, t = w
                bit_c = 1 << (self.n_qubits - 1 - c)
                bit_t = 1 << (self.n_qubits - 1 - t)
                perm = [s ^ bit_t if (s & bit_c) else s for s in range(self.d)]
                self._cnot_perms[w] = torch.tensor(perm, dtype=torch.long, device=self.device)

        self.ops = []
        self.readout_bitflips = []
        noisy = noise_param is not None and noise_param.get("type", "none") != "none"
        if not noisy:
            for act in decisions:
                self._append_native_gate_ops(act, sx_noise=None)
            return

        T1 = noise_param["T1"]
        T2 = noise_param["T2"]
        t_1q = noise_param["t_1q"]
        t_2q = noise_param["t_2q"]
        p_1q = noise_param["p_single"]
        p_2q = noise_param["p_double"]
        p_ro = noise_param.get("p_measure", 0.0)
        rb_inc = bool(noise_param.get("rb_includes_thermal", True))

        tstats = analyze_native_timing(decisions, self.n_qubits, t_1q, t_2q, mode=noise_param.get("mode", "ALAP"))
        forward_starts = tstats["forward_starts"]
        timing_trace = tstats["timing_trace"]
        t_total = tstats["total_circuit_duration"]

        sx_noise_map = {}
        for q in range(self.n_qubits):
            t1 = lookup_qubit(T1, q, 100e-6)
            t2 = lookup_qubit(T2, q, 100e-6)
            dur_sx = lookup_qubit(t_1q, q, 24e-9)
            err_sx = lookup_qubit(p_1q, q, 0.0)
            p_dep = rb_error_to_residual_pl_depol(err_sx, dur_sx, [t1], [t2], rb_inc)
            pa, pp = exact_thermal_damping_params(dur_sx, t1, t2)
            sx_noise_map[q] = (p_dep, pa, pp)

        fwd_clocks = defaultdict(float)
        activated = {w: False for w in range(self.n_qubits)}
        for i, (act, op) in enumerate(zip(decisions, timing_trace)):
            wires = op["wires"]
            dur = op["duration"]
            st = forward_starts[i]
            for w in wires:
                idle = st - fwd_clocks[w]
                if idle > 1e-12 and activated[w]:
                    pa, pp = exact_thermal_damping_params(
                        idle, lookup_qubit(T1, w, 100e-6), lookup_qubit(T2, w, 100e-6)
                    )
                    if pa > 0.0 or pp > 0.0:
                        self.ops.append(("THERM1", w, pa, pp))
                fwd_clocks[w] = st + dur
                if dur > 0.0:
                    activated[w] = True

            if len(wires) == 1:
                self._append_native_gate_ops(act, sx_noise=sx_noise_map[wires[0]])
            else:
                self._append_native_gate_ops(act, sx_noise=None)
                w0, w1 = wires[0], wires[1]
                t1s = [lookup_qubit(T1, w0, 100e-6), lookup_qubit(T1, w1, 100e-6)]
                t2s = [lookup_qubit(T2, w0, 100e-6), lookup_qubit(T2, w1, 100e-6)]
                raw_err = lookup_edge(p_2q, wires, 0.0)
                p_dep = rb_error_to_residual_pl_depol(raw_err, dur, t1s, t2s, rb_inc)
                for w, t1, t2 in zip([w0, w1], t1s, t2s):
                    pa, pp = exact_thermal_damping_params(dur, t1, t2)
                    if pa > 0.0 or pp > 0.0:
                        self.ops.append(("THERM1", w, pa, pp))
                if p_dep > 0.0:
                    self.ops.append(("DEPOL2", w0, w1, p_dep))

        for w in range(self.n_qubits):
            idle = t_total - fwd_clocks[w]
            if idle > 1e-12 and activated[w]:
                pa, pp = exact_thermal_damping_params(
                    idle, lookup_qubit(T1, w, 100e-6), lookup_qubit(T2, w, 100e-6)
                )
                if pa > 0.0 or pp > 0.0:
                    self.ops.append(("THERM1", w, pa, pp))

        for w in range(self.n_qubits):
            pm = lookup_qubit(p_ro, w, 0.0)
            if pm > 0.0:
                self.readout_bitflips.append((w, pm))

    def _append_native_gate_ops(self, act, sx_noise):
        g = act["gate"].upper()
        ws = [int(w) for w in act["wires"]]
        if g == "RZ":
            self.ops.append(("RZ_P", ws[0], int(act["param_idx"])))
        elif g == "RX":
            q, pidx = ws[0], int(act["param_idx"])
            self.ops.append(("RX_P1", q))
            if sx_noise is not None and any(v > 0.0 for v in sx_noise):
                self.ops.append(("SXN", q, sx_noise[1], sx_noise[2], sx_noise[0]))
            self.ops.append(("RX_P2", q, pidx))
            if sx_noise is not None and any(v > 0.0 for v in sx_noise):
                self.ops.append(("SXN", q, sx_noise[1], sx_noise[2], sx_noise[0]))
        elif g == "RY":
            q, pidx = ws[0], int(act["param_idx"])
            self.ops.append(("SX", q))
            if sx_noise is not None and any(v > 0.0 for v in sx_noise):
                self.ops.append(("SXN", q, sx_noise[1], sx_noise[2], sx_noise[0]))
            self.ops.append(("RY_P2", q, pidx))
            if sx_noise is not None and any(v > 0.0 for v in sx_noise):
                self.ops.append(("SXN", q, sx_noise[1], sx_noise[2], sx_noise[0]))
        elif g in ("CZ", "ECR", "CNOT"):
            self.ops.append((g, (ws[0], ws[1])))
        else:
            raise ValueError(f"Unsupported gate: {g}")

    def run_density_matrix(self, params=None, apply_readout: bool = True):
        rho = torch.zeros((self.d, self.d), dtype=self.cdtype, device=self.device)
        rho[0, 0] = 1.0 + 0.0j
        for op in self.ops:
            kind = op[0]
            if kind == "RZ_P":
                rho = _apply_1q_rz(rho, params[op[2]], op[1], self.n_qubits)
            elif kind == "RX_P1":
                rho = _apply_1q_unitary(rho, self._rx_u1, op[1], self.n_qubits)
            elif kind == "SX":
                rho = _apply_1q_unitary(rho, self._sx_mat, op[1], self.n_qubits)
            elif kind == "RX_P2":
                rho = _apply_1q_unitary(rho, self._rx_u2_left @ _rz_param_matrix(params[op[2]] + math.pi), op[1], self.n_qubits)
            elif kind == "RY_P2":
                rho = _apply_1q_unitary(rho, self._ry_u2_left @ _rz_param_matrix(params[op[2]] + math.pi), op[1], self.n_qubits)
            elif kind == "SXN":
                rho = _apply_1q_therm_depol(rho, op[2], op[3], op[4], op[1], self.n_qubits)
            elif kind == "CZ":
                rho = rho * self._cz_masks[op[1]]
            elif kind == "ECR":
                rho = _apply_2q_unitary(rho, self._ecr_mat, op[1][0], op[1][1], self.n_qubits)
            elif kind == "CNOT":
                perm = self._cnot_perms[op[1]]
                rho = rho.index_select(-2, perm).index_select(-1, perm)
            elif kind == "THERM1":
                rho = _apply_1q_thermal(rho, op[2], op[3], op[1], self.n_qubits)
            elif kind == "DEPOL2":
                rho = _apply_2q_depol(rho, op[3], op[1], op[2], self.n_qubits)
        if apply_readout and self.readout_bitflips:
            for q, pm in self.readout_bitflips:
                rho = _apply_1q_bitflip(rho, pm, q, self.n_qubits)
        return rho


# =============================================================================
# 2. Matrix-Free Statevector Engine (1D Heisenberg up to n = 16+ Qubits)
# =============================================================================

def exact_heisenberg_ground_energy(n_qubits: int):
    """Exact ground-state and first-excited energies of an open 1D Heisenberg chain."""
    dim = 1 << n_qubits

    def matvec(v):
        v = v.reshape([2] * n_qubits)
        out = np.zeros_like(v)
        for i in range(n_qubits - 1):
            left = 1 << i
            right = 1 << (n_qubits - 2 - i)
            vr = v.reshape(left, 4, right)
            res = np.empty_like(vr)
            res[:, 0, :] = vr[:, 0, :]
            res[:, 3, :] = vr[:, 3, :]
            res[:, 1, :] = 2.0 * vr[:, 2, :] - vr[:, 1, :]
            res[:, 2, :] = 2.0 * vr[:, 1, :] - vr[:, 2, :]
            out += res.reshape([2] * n_qubits)
        return out.reshape(dim)

    op = LinearOperator((dim, dim), matvec=matvec, dtype=np.float64)
    evals, _ = eigsh(op, k=2, which="SA", tol=1e-6)
    evals = np.sort(evals)
    return float(evals[0]), float(evals[1])


def heisenberg_energy_sv_torch(psi: torch.Tensor, n_qubits: int) -> torch.Tensor:
    """Matrix-free <psi | H_Heis | psi> using X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1} = 2 SWAP - I."""
    lead = psi.shape[:-1]
    energy = torch.zeros(lead, dtype=psi.real.dtype, device=psi.device)
    for i in range(n_qubits - 1):
        left = 1 << i
        right = 1 << (n_qubits - 2 - i)
        vr = psi.reshape(*lead, left, 4, right)
        a00, a01, a10, a11 = vr[..., 0, :], vr[..., 1, :], vr[..., 2, :], vr[..., 3, :]
        p00 = a00.real * a00.real + a00.imag * a00.imag
        p11 = a11.real * a11.real + a11.imag * a11.imag
        p01 = a01.real * a01.real + a01.imag * a01.imag
        p10 = a10.real * a10.real + a10.imag * a10.imag
        cross = 4.0 * (a01.real * a10.real + a01.imag * a10.imag)
        energy = energy + (p00 + p11 - p01 - p10 + cross).sum(dim=(-2, -1))
    return energy


def apply_circuit_sv(decisions, params: torch.Tensor, n_qubits: int, batch_size: int = None) -> torch.Tensor:
    """Differentiable PyTorch statevector execution for {RX, RY, RZ, CZ} circuits."""
    device = params.device
    cdtype = torch.complex64 if params.dtype == torch.float32 else torch.complex128
    dim = 1 << n_qubits

    if batch_size is None:
        psi = torch.zeros(dim, dtype=cdtype, device=device)
        psi[0] = 1.0
        lead = ()
    else:
        psi = torch.zeros((batch_size, dim), dtype=cdtype, device=device)
        psi[:, 0] = 1.0
        lead = (batch_size,)

    for act in decisions:
        g = act["gate"].upper()
        ws = act["wires"]
        if len(ws) == 1:
            q = ws[0]
            pidx = act["param_idx"]
            theta = params[pidx] if batch_size is None else params[:, pidx]
            half = 0.5 * theta
            c, s = torch.cos(half), torch.sin(half)
            left = 1 << q
            right = 1 << (n_qubits - 1 - q)
            vr = psi.reshape(*lead, left, 2, right)
            v0, v1 = vr[..., 0, :], vr[..., 1, :]
            if batch_size is not None:
                c = c.view(batch_size, 1, 1)
                s = s.view(batch_size, 1, 1)
            if g == "RX":
                nv0 = c * v0 - 1j * s * v1
                nv1 = -1j * s * v0 + c * v1
            elif g == "RY":
                nv0 = c * v0 - s * v1
                nv1 = s * v0 + c * v1
            elif g == "RZ":
                nv0 = torch.complex(c, -s) * v0
                nv1 = torch.complex(c, s) * v1
            else:
                raise ValueError(f"Unsupported 1q gate: {g}")
            psi = torch.stack([nv0, nv1], dim=-2).reshape(*lead, dim)
        elif g == "CZ":
            u, v = sorted((ws[0], ws[1]))
            if v == u + 1:
                left = 1 << u
                right = 1 << (n_qubits - 2 - u)
                vr = psi.reshape(*lead, left, 4, right)
                psi = torch.cat([vr[..., :3, :], -vr[..., 3:4, :]], dim=-2).reshape(*lead, dim)
            else:
                l1 = 1 << u
                mid = 1 << (v - u - 1)
                r1 = 1 << (n_qubits - 1 - v)
                vr = psi.reshape(*lead, l1, 2, mid, 2, r1).clone()
                vr[..., 1, :, 1, :] = -vr[..., 1, :, 1, :]
                psi = vr.reshape(*lead, dim)
        else:
            raise ValueError(f"Unsupported 2q gate: {g}")
    return psi


def optimize_vqe_sv(decisions, n_qubits: int, device, seed: int, max_steps: int = 200, lr: float = 0.08):
    """Adam optimization of a noiseless 1D Heisenberg circuit using matrix-free statevector backpropagation."""
    m = sum(1 for a in decisions if len(a["wires"]) == 1)
    rng = np.random.default_rng(seed)
    init = rng.uniform(0.0, 2.0 * math.pi, size=m).astype(np.float32)
    params = torch.tensor(init, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([params], lr=lr)
    best_e = float("inf")
    stagnant = 0
    for step in range(max_steps):
        opt.zero_grad(set_to_none=True)
        psi = apply_circuit_sv(decisions, params, n_qubits)
        e = heisenberg_energy_sv_torch(psi, n_qubits)
        e.backward()
        opt.step()
        ev = float(e.item())
        if ev < best_e - 1e-4:
            best_e = ev
            stagnant = 0
        else:
            stagnant += 1
        if step >= 90 and stagnant >= 25:
            break
    return float(best_e), float(-best_e)


@torch.no_grad()
def compute_expressibility_sv_gpu(decisions, n_qubits: int, device, n_pairs: int = 2000, seed: int = 12345):
    """Haar expressibility KL divergence (Sim et al., 2019) via chunked statevector sampling."""
    m = sum(1 for a in decisions if len(a["wires"]) == 1)
    dim = 1 << n_qubits
    rng = np.random.default_rng(seed)
    chunk = 250 if n_qubits >= 15 else 500
    fids, done = [], 0
    while done < n_pairs:
        b = min(chunk, n_pairs - done)
        th1 = torch.tensor(rng.uniform(0.0, 2.0 * math.pi, size=(b, m)), dtype=torch.float32, device=device)
        th2 = torch.tensor(rng.uniform(0.0, 2.0 * math.pi, size=(b, m)), dtype=torch.float32, device=device)
        psi1 = apply_circuit_sv(decisions, th1, n_qubits, batch_size=b)
        psi2 = apply_circuit_sv(decisions, th2, n_qubits, batch_size=b)
        ovl = (psi1.conj() * psi2).sum(dim=-1)
        fids.append((ovl.real * ovl.real + ovl.imag * ovl.imag).clamp(0.0, 1.0).cpu().numpy())
        done += b
    fids = np.concatenate(fids)
    edges = np.linspace(0.0, 1.0, 76)
    hist, _ = np.histogram(fids, bins=edges)
    p = hist.astype(np.float64) / float(n_pairs)
    a, b_hi = edges[:-1], edges[1:]
    q = np.exp((dim - 1) * np.log1p(-a)) - np.where(b_hi >= 1.0, 0.0, np.exp((dim - 1) * np.log1p(-b_hi)))
    q = np.maximum(q, 1e-18)
    q = q / q.sum()
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


def compute_grad_proxies_sv_gpu(decisions, n_qubits: int, device, n_samples: int = 20, seed: int = 54321):
    """Batched gradient-variance trainability and SNIP at random parameter initialization."""
    m = sum(1 for a in decisions if len(a["wires"]) == 1)
    rng = np.random.default_rng(seed)
    th_np = rng.uniform(0.0, 2.0 * math.pi, size=(n_samples, m)).astype(np.float32)
    th = torch.tensor(th_np, dtype=torch.float32, device=device, requires_grad=True)
    psi = apply_circuit_sv(decisions, th, n_qubits, batch_size=n_samples)
    e = heisenberg_energy_sv_torch(psi, n_qubits)
    grads = torch.autograd.grad(e.sum(), th)[0].detach().cpu().numpy().astype(np.float64)
    trainability = float(np.mean(np.var(grads, axis=0)))
    snip = float(np.mean(np.sum(np.abs(grads * th_np), axis=1)))
    return trainability, snip
