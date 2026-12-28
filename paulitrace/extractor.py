"""
PauliTrace: Hamiltonian- and Hardware-Aware Backward Pauli Propagation.

Computes analytical second-moment backward Pauli propagation (Heisenberg picture)
from a sparse target Hamiltonian H = sum_m c_m P_m through a hardware-native
superconducting circuit and its calibrated ALAP pulse schedule, with deterministic
Top-K_beam pruning (default K_beam = 256).

Key properties:
  - Polynomial O(L * K_beam) runtime on a single CPU core; zero O(2^n) statevector
    simulation (bitmask integers support arbitrary qubit counts n).
  - Exact native superconducting pulse semantics for IBM Heron ({SX, RZ, CZ}),
    IBM Eagle ({SX, RZ, ECR}), and Quafu Baihua ({RY, RZ, CZ}).
  - Extracts five scale-invariant descriptors from a single backward pass:
      1. log_S_surv : log(eps + S_surv), total surviving traceless Pauli weight at t = 0
      2. log_V_diag : log(eps + V_diag), surviving diagonal {I, Z}^n minus {I^n} weight at t = 0
      3. H_pauli    : Shannon entropy (bits) of the normalized surviving Pauli distribution
      4. w_pauli    : weight-averaged Pauli support weight at t = 0
      5. M_eff      : count of active anti-commuting trainable parameters in the lightcone
"""

import math
from collections import defaultdict

import numpy as np

from paulitrace.native_schedule import (
    analyze_native_timing,
    exact_thermal_damping_params,
    lookup_edge,
    lookup_qubit,
    rb_error_to_residual_pl_depol,
)


# Canonical 5-dimensional PauliTrace descriptor keys (matching Table II of the paper)
PAULITRACE_5D_KEYS = (
    "log_S_surv",
    "log_V_diag",
    "H_pauli",
    "w_pauli",
    "M_eff",
)


# =============================================================================
# 1. Exact Clifford Adjoint Pauli Conjugation Tables
# =============================================================================
# 2-bit single-qubit Pauli code: I=0 (0,0), X=1 (1,0), Z=2 (0,1), Y=3 (1,1).

def _build_ecr_pauli_table():
    """Derive exact 16-entry adjoint map P -> ECR^dag P ECR from the 4x4 ECR matrix."""
    i2 = np.eye(2, dtype=np.complex128)
    x2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    paulis = {0: i2, 1: x2, 2: z2, 3: y2}
    inv_s2 = 1.0 / math.sqrt(2.0)
    ecr = np.array(
        [
            [0.0, 0.0, inv_s2, 1.0j * inv_s2],
            [0.0, 0.0, 1.0j * inv_s2, inv_s2],
            [inv_s2, -1.0j * inv_s2, 0.0, 0.0],
            [-1.0j * inv_s2, inv_s2, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )
    ecr_dag = ecr.conj().T
    table = {}
    for cu in range(4):
        for cv in range(4):
            p_mat = np.kron(paulis[cu], paulis[cv])
            q_mat = ecr_dag @ p_mat @ ecr
            found = None
            for ou in range(4):
                for ov in range(4):
                    r_mat = np.kron(paulis[ou], paulis[ov])
                    if abs(np.trace(q_mat @ r_mat)) / 4.0 > 0.999:
                        found = (ou, ov)
                        break
                if found is not None:
                    break
            assert found is not None, f"ECR Clifford check failed on {(cu, cv)}"
            table[(cu, cv)] = found
    return table


_ECR_TABLE = _build_ecr_pauli_table()
# SX^dag P SX: X -> X, Y -> Z, Z -> -Y
_SX_DAG_MAP = {0: 0, 1: 1, 2: 3, 3: 2}
# RZ(pi/2)^dag P RZ(pi/2): X -> Y, Y -> -X, Z -> Z
_RZ_PI2_DAG_MAP = {0: 0, 1: 3, 2: 2, 3: 1}


# =============================================================================
# 2. Backward Adjoint Propagation Primitives
# =============================================================================

def _prune_top_k(weights: dict, max_terms: int, pruned_acc: list):
    if len(weights) <= max_terms:
        return weights
    sorted_items = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    kept = dict(sorted_items[:max_terms])
    pruned_acc[0] += sum(v for _, v in sorted_items[max_terms:])
    return kept


def _apply_1q_clifford_map(weights: dict, q: int, code_map: dict):
    bq = 1 << q
    out = {}
    for (xm, zm), w in weights.items():
        code = (1 if (xm & bq) else 0) | (2 if (zm & bq) else 0)
        if code == 0:
            key = (xm, zm)
        else:
            nc = code_map[code]
            nxm = (xm | bq) if (nc & 1) else (xm & ~bq)
            nzm = (zm | bq) if (nc & 2) else (zm & ~bq)
            key = (nxm, nzm)
        out[key] = out.get(key, 0.0) + w
    return out


def _apply_1q_therm_depol_adj(weights: dict, q: int, p_amp: float, p_phi: float, p_pl: float, id_drift_acc: list):
    """
    Backward adjoint of thermal relaxation followed by single-qubit depolarizing:
      - X, Y scale by (1 - p_amp)(1 - p_phi)(1 - lam_1)^2
      - Z splits non-unitally into (1 - p_amp)^2 (1 - lam_1)^2 Z + p_amp^2 (1 - lam_1)^2 I
    """
    if p_amp <= 0.0 and p_phi <= 0.0 and p_pl <= 0.0:
        return weights
    bq = 1 << q
    lam1 = (4.0 / 3.0) * p_pl
    dep_sq = (1.0 - lam1) ** 2
    xy_sq = max(0.0, (1.0 - p_amp) * (1.0 - p_phi)) * dep_sq
    z_keep_sq = ((1.0 - p_amp) ** 2) * dep_sq
    z_to_i_sq = (p_amp ** 2) * dep_sq

    out = {}
    for (xm, zm), w in weights.items():
        has_x = bool(xm & bq)
        has_z = bool(zm & bq)
        if not has_x and not has_z:
            out[(xm, zm)] = out.get((xm, zm), 0.0) + w
        elif has_x:
            nw = w * xy_sq
            if nw > 1e-18:
                out[(xm, zm)] = out.get((xm, zm), 0.0) + nw
        else:
            nw_z = w * z_keep_sq
            if nw_z > 1e-18:
                out[(xm, zm)] = out.get((xm, zm), 0.0) + nw_z
            if z_to_i_sq > 0.0:
                nw_i = w * z_to_i_sq
                nzm = zm & ~bq
                if xm == 0 and nzm == 0:
                    id_drift_acc[0] += nw_i
                elif nw_i > 1e-18:
                    out[(xm, nzm)] = out.get((xm, nzm), 0.0) + nw_i
    return out


def _apply_2q_depol_adj(weights: dict, u: int, v: int, p_pl2: float):
    if p_pl2 <= 0.0:
        return weights
    mask = (1 << u) | (1 << v)
    lam2 = (16.0 / 15.0) * p_pl2
    f2 = (1.0 - lam2) ** 2
    out = {}
    for (xm, zm), w in weights.items():
        if (xm & mask) or (zm & mask):
            nw = w * f2
            if nw > 1e-18:
                out[(xm, zm)] = out.get((xm, zm), 0.0) + nw
        else:
            out[(xm, zm)] = out.get((xm, zm), 0.0) + w
    return out


def _apply_rz_random_angle_adj(weights: dict, q: int):
    """
    Analytical second-moment adjoint of RZ(theta) under uniform theta in [0, 2*pi):
      - I, Z on q commute (pass through unchanged)
      - X, Y on q anti-commute (1/2 stays X/Y, 1/2 branches to Y/X)
    """
    bq = 1 << q
    out = {}
    act_w = 0.0
    for (xm, zm), w in weights.items():
        if xm & bq:
            act_w += w
            hw = 0.5 * w
            out[(xm, zm)] = out.get((xm, zm), 0.0) + hw
            k2 = (xm, zm ^ bq)
            out[k2] = out.get(k2, 0.0) + hw
        else:
            out[(xm, zm)] = out.get((xm, zm), 0.0) + w
    return out, act_w


def _apply_cz_adj(weights: dict, u: int, v: int):
    bu, bv = 1 << u, 1 << v
    out = {}
    for (xm, zm), w in weights.items():
        nzm = zm
        if xm & bu:
            nzm ^= bv
        if xm & bv:
            nzm ^= bu
        out[(xm, nzm)] = out.get((xm, nzm), 0.0) + w
    return out


def _apply_ecr_adj(weights: dict, u: int, v: int):
    bu, bv = 1 << u, 1 << v
    out = {}
    for (xm, zm), w in weights.items():
        cu = (1 if (xm & bu) else 0) | (2 if (zm & bu) else 0)
        cv = (1 if (xm & bv) else 0) | (2 if (zm & bv) else 0)
        if cu == 0 and cv == 0:
            key = (xm, zm)
        else:
            ou, ov = _ECR_TABLE[(cu, cv)]
            nxm = (xm | bu) if (ou & 1) else (xm & ~bu)
            nzm = (zm | bu) if (ou & 2) else (zm & ~bu)
            nxm = (nxm | bv) if (ov & 1) else (nxm & ~bv)
            nzm = (nzm | bv) if (ov & 2) else (nzm & ~bv)
            key = (nxm, nzm)
        out[key] = out.get(key, 0.0) + w
    return out


def _apply_cnot_adj(weights: dict, c: int, t: int):
    bc, bt = 1 << c, 1 << t
    out = {}
    for (xm, zm), w in weights.items():
        nxm = xm ^ bt if (xm & bc) else xm
        nzm = zm ^ bc if (zm & bt) else zm
        out[(nxm, nzm)] = out.get((nxm, nzm), 0.0) + w
    return out


# =============================================================================
# 3. Public PauliTrace Descriptor Extractor
# =============================================================================

def extract_paulitrace_descriptors(
    decisions,
    n_qubits: int,
    ham_paulis,
    noise_param=None,
    noisy: bool = True,
    max_terms: int = 256,
    max_weight: int = None,
    isotropic_readout: bool = True,
):
    """
    Run deterministic backward Pauli second-moment propagation (PauliTrace)
    over a hardware-native circuit and return the five core descriptors plus
    internal diagnostic quantities.

    Parameters
    ----------
    decisions : list of dict
        Gate sequence [{"gate": ..., "wires": [...], "param_idx": ...}, ...].
    n_qubits : int
        Number of qubits.
    ham_paulis : list of (coeff, x_mask, z_mask)
        Sparse Pauli representation of the target Hamiltonian H.
    noise_param : dict or None
        Calibrated superconducting hardware noise parameters (T1, T2, t_1q, t_2q,
        p_single, p_double, p_measure). Ignored when noisy=False.
    noisy : bool, default=True
        If True, include calibrated native pulse noise, ALAP idle relaxation,
        and readout attenuation. If False, run PauliTrace (noiseless).
    max_terms : int, default=256
        Top-K_beam pruning cap applied after each branching RZ rotation.
    max_weight : int or None, default=None
        Optional hard Pauli-weight cutoff (disabled when None).
    isotropic_readout : bool, default=True
        Apply symmetric readout attenuation (1 - 2*p_ro)^2 to all non-identity
        Paulis {X, Y, Z} at t = T_total (basis-rotated Pauli measurements).

    Returns
    -------
    dict
        Dictionary containing the five canonical descriptors in PAULITRACE_5D_KEYS
        ("log_S_surv", "log_V_diag", "H_pauli", "w_pauli", "M_eff") along with
        raw survival fractions (S_surv, V_diag, mu_T1, S_phys, w_pruned).
    """
    weights = {}
    h_norm_sq = 0.0
    for c, xm, zm in ham_paulis:
        c2 = float(c) ** 2
        h_norm_sq += c2
        weights[(int(xm), int(zm))] = weights.get((int(xm), int(zm)), 0.0) + c2
    h_norm_sq = max(h_norm_sq, 1e-12)
    id_drift_acc = [0.0]
    pruned_acc = [0.0]

    use_noise = bool(noisy and noise_param is not None and noise_param.get("type", "none") != "none")

    forward_events = []
    if use_noise:
        T1 = noise_param["T1"]
        T2 = noise_param["T2"]
        t_1q = noise_param["t_1q"]
        t_2q = noise_param["t_2q"]
        p_1q = noise_param["p_single"]
        p_2q = noise_param["p_double"]
        p_ro = noise_param.get("p_measure", 0.0)
        rb_inc = bool(noise_param.get("rb_includes_thermal", True))

        tstats = analyze_native_timing(decisions, n_qubits, t_1q, t_2q, mode=noise_param.get("mode", "ALAP"))
        forward_starts = tstats["forward_starts"]
        timing_trace = tstats["timing_trace"]
        t_total = tstats["total_circuit_duration"]

        sx_noise_map = {}
        for q in range(n_qubits):
            t1 = lookup_qubit(T1, q, 100e-6)
            t2 = lookup_qubit(T2, q, 100e-6)
            dur_sx = lookup_qubit(t_1q, q, 24e-9)
            err_sx = lookup_qubit(p_1q, q, 0.0)
            p_dep = rb_error_to_residual_pl_depol(err_sx, dur_sx, [t1], [t2], rb_inc)
            pa, pp = exact_thermal_damping_params(dur_sx, t1, t2)
            sx_noise_map[q] = (pa, pp, p_dep)

        fwd_clocks = defaultdict(float)
        activated = {w: False for w in range(n_qubits)}
        for i, (act, op) in enumerate(zip(decisions, timing_trace)):
            ws = op["wires"]
            dur = op["duration"]
            st = forward_starts[i]
            for w in ws:
                idle = st - fwd_clocks[w]
                if idle > 1e-12 and activated[w]:
                    pa, pp = exact_thermal_damping_params(
                        idle, lookup_qubit(T1, w, 100e-6), lookup_qubit(T2, w, 100e-6)
                    )
                    if pa > 0.0 or pp > 0.0:
                        forward_events.append(("THERM1", w, pa, pp, 0.0))
                fwd_clocks[w] = st + dur
                if dur > 0.0:
                    activated[w] = True

            g = op["gate"]
            if len(ws) == 1:
                q = ws[0]
                pidx = int(act["param_idx"])
                pa, pp, p_dep = sx_noise_map[q]
                if g == "RZ":
                    forward_events.append(("RZ_P", q, pidx))
                elif g == "RX":
                    forward_events.append(("RZ_PI2", q))
                    forward_events.append(("SX", q))
                    forward_events.append(("THERM1", q, pa, pp, p_dep))
                    forward_events.append(("RZ_P", q, pidx))
                    forward_events.append(("SX", q))
                    forward_events.append(("THERM1", q, pa, pp, p_dep))
                    forward_events.append(("RZ_PI2", q))
                elif g == "RY":
                    forward_events.append(("SX", q))
                    forward_events.append(("THERM1", q, pa, pp, p_dep))
                    forward_events.append(("RZ_P", q, pidx))
                    forward_events.append(("SX", q))
                    forward_events.append(("THERM1", q, pa, pp, p_dep))
            else:
                u, v = ws[0], ws[1]
                forward_events.append((g, u, v))
                t1u, t1v = lookup_qubit(T1, u, 100e-6), lookup_qubit(T1, v, 100e-6)
                t2u, t2v = lookup_qubit(T2, u, 100e-6), lookup_qubit(T2, v, 100e-6)
                raw_err = lookup_edge(p_2q, ws, 0.0)
                p_dep2 = rb_error_to_residual_pl_depol(raw_err, dur, [t1u, t1v], [t2u, t2v], rb_inc)
                pau, ppu = exact_thermal_damping_params(dur, t1u, t2u)
                pav, ppv = exact_thermal_damping_params(dur, t1v, t2v)
                if pau > 0.0 or ppu > 0.0:
                    forward_events.append(("THERM1", u, pau, ppu, 0.0))
                if pav > 0.0 or ppv > 0.0:
                    forward_events.append(("THERM1", v, pav, ppv, 0.0))
                if p_dep2 > 0.0:
                    forward_events.append(("DEPOL2", u, v, p_dep2))

        for w in range(n_qubits):
            idle = t_total - fwd_clocks[w]
            if idle > 1e-12 and activated[w]:
                pa, pp = exact_thermal_damping_params(
                    idle, lookup_qubit(T1, w, 100e-6), lookup_qubit(T2, w, 100e-6)
                )
                if pa > 0.0 or pp > 0.0:
                    forward_events.append(("THERM1", w, pa, pp, 0.0))

        # Measurement readout attenuation at t = T_total
        for q in range(n_qubits):
            pm = lookup_qubit(p_ro, q, 0.0)
            if pm > 0.0:
                bq = 1 << q
                f_ro = (1.0 - 2.0 * pm) ** 2
                if isotropic_readout:
                    weights = {
                        (xm, zm): (w * f_ro if ((xm | zm) & bq) else w)
                        for (xm, zm), w in weights.items()
                    }
                else:
                    weights = {
                        (xm, zm): (w * f_ro if (zm & bq) else w)
                        for (xm, zm), w in weights.items()
                    }
    else:
        for act in decisions:
            g = act["gate"].upper()
            ws = [int(w) for w in act["wires"]]
            if len(ws) == 1:
                q = ws[0]
                pidx = int(act["param_idx"])
                if g == "RZ":
                    forward_events.append(("RZ_P", q, pidx))
                elif g == "RX":
                    forward_events.append(("RZ_PI2", q))
                    forward_events.append(("SX", q))
                    forward_events.append(("RZ_P", q, pidx))
                    forward_events.append(("SX", q))
                    forward_events.append(("RZ_PI2", q))
                elif g == "RY":
                    forward_events.append(("SX", q))
                    forward_events.append(("RZ_P", q, pidx))
                    forward_events.append(("SX", q))
            else:
                forward_events.append((g, ws[0], ws[1]))

    # Walk strictly backward from t = T_total to t = 0
    param_flow = defaultdict(float)
    for ev in reversed(forward_events):
        kind = ev[0]
        if kind == "RZ_P":
            weights, act_w = _apply_rz_random_angle_adj(weights, ev[1])
            param_flow[ev[2]] += act_w
            if max_weight is not None:
                kept_w = {}
                for k, v in weights.items():
                    if (k[0] | k[1]).bit_count() <= max_weight:
                        kept_w[k] = v
                    else:
                        pruned_acc[0] += v
                weights = kept_w
            if len(weights) > max_terms:
                weights = _prune_top_k(weights, max_terms, pruned_acc)
        elif kind == "SX":
            weights = _apply_1q_clifford_map(weights, ev[1], _SX_DAG_MAP)
        elif kind == "RZ_PI2":
            weights = _apply_1q_clifford_map(weights, ev[1], _RZ_PI2_DAG_MAP)
        elif kind == "CZ":
            weights = _apply_cz_adj(weights, ev[1], ev[2])
        elif kind == "ECR":
            weights = _apply_ecr_adj(weights, ev[1], ev[2])
        elif kind == "CNOT":
            weights = _apply_cnot_adj(weights, ev[1], ev[2])
        elif kind == "THERM1":
            weights = _apply_1q_therm_depol_adj(weights, ev[1], ev[2], ev[3], ev[4], id_drift_acc)
        elif kind == "DEPOL2":
            weights = _apply_2q_depol_adj(weights, ev[1], ev[2], ev[3])

    w_surv = 0.0
    w_diag = 0.0
    w_wt_sum = 0.0
    for (xm, zm), w in weights.items():
        if xm == 0 and zm == 0:
            id_drift_acc[0] += w
            continue
        w_surv += w
        if xm == 0:
            w_diag += w
        w_wt_sum += (xm | zm).bit_count() * w

    s_surv = float(w_surv / h_norm_sq)
    v_diag = float(w_diag / h_norm_sq)
    mu_t1 = float(id_drift_acc[0] / h_norm_sq)
    w_pruned_frac = float(pruned_acc[0] / h_norm_sq)
    s_phys = float(min(1.0, max(0.0, s_surv + w_pruned_frac + mu_t1)))

    if w_surv > 1e-18:
        h_pauli = 0.0
        for (xm, zm), w in weights.items():
            if (xm == 0 and zm == 0) or w <= 1e-18:
                continue
            p = w / w_surv
            h_pauli -= p * math.log2(p)
        w_pauli = float(w_wt_sum / w_surv)
    else:
        h_pauli = 0.0
        w_pauli = 0.0

    eff_thresh = 1e-9 * h_norm_sq
    m_eff = float(sum(1 for v in param_flow.values() if v > eff_thresh))

    eps = 1e-6
    return {
        "S_surv": s_surv,
        "V_diag": v_diag,
        "mu_T1": mu_t1,
        "S_phys": s_phys,
        "w_pruned": w_pruned_frac,
        "log_S_surv": float(math.log(eps + s_surv)),
        "log_V_diag": float(math.log(eps + v_diag)),
        "H_pauli": float(h_pauli),
        "w_pauli": w_pauli,
        "M_eff": m_eff,
    }


def extract_paulitrace_vector(
    decisions,
    n_qubits: int,
    ham_paulis,
    noise_param=None,
    noisy: bool = True,
    max_terms: int = 256,
    isotropic_readout: bool = True,
) -> np.ndarray:
    """Return the 5-dimensional PauliTrace feature vector as a float64 NumPy array."""
    d = extract_paulitrace_descriptors(
        decisions=decisions,
        n_qubits=n_qubits,
        ham_paulis=ham_paulis,
        noise_param=noise_param,
        noisy=noisy,
        max_terms=max_terms,
        isotropic_readout=isotropic_readout,
    )
    return np.array([d[k] for k in PAULITRACE_5D_KEYS], dtype=np.float64)
