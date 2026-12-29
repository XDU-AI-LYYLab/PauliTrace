"""
Superconducting native pulse scheduling, thermal/RB calibration conversion,
and linear-time classical circuit baselines (Calibrated DAG and Graph-Measure).

Pure Python + NumPy + NetworkX implementation (no PyTorch dependency).
"""

import math
from collections import defaultdict

import networkx as nx
import numpy as np


# =============================================================================
# 1. Thermal Relaxation & Residual Randomized-Benchmarking Noise Helpers
# =============================================================================

def exact_thermal_damping_params(duration: float, T1: float, T2: float):
    """
    Return exact amplitude-damping probability p_amp and pure-dephasing
    probability p_phi over a pulse or idle interval `duration`, clamping
    T2_eff = min(T2, 2 * T1).
    """
    if duration <= 0.0 or T1 <= 0.0 or T2 <= 0.0:
        return 0.0, 0.0
    t2_eff = min(float(T2), 2.0 * float(T1))
    p_amp = 1.0 - math.exp(-duration / float(T1))
    exp_phi = duration * (2.0 / t2_eff - 1.0 / float(T1))
    p_phi = 1.0 - math.exp(-max(0.0, exp_phi))
    return float(min(max(p_amp, 0.0), 1.0)), float(min(max(p_phi, 0.0), 1.0))


def thermal_entanglement_fidelity_1q(duration: float, T1: float, T2: float) -> float:
    """Single-qubit entanglement fidelity under thermal relaxation for `duration`."""
    if duration <= 0.0 or T1 <= 0.0 or T2 <= 0.0:
        return 1.0
    t2_eff = min(float(T2), 2.0 * float(T1))
    e1 = math.exp(-duration / float(T1))
    e2 = math.exp(-duration / t2_eff)
    return 0.25 * (1.0 + e1 + 2.0 * e2)


def rb_error_to_residual_pl_depol(
    rb_error: float,
    duration: float,
    T1_list,
    T2_list,
    rb_includes_thermal: bool = True,
) -> float:
    """
    Convert an RB average gate infidelity eps_g into a residual depolarizing
    parameter p_pl (related to Qiskit's depolarizing parameter lam by
    p_pl = lam * (d^2 - 1) / d^2) after subtracting gate-duration thermal
    relaxation so that gate errors are not double-counted.
    """
    n_q = len(T1_list)
    d_h = 1 << n_q
    eps = float(max(0.0, min(rb_error, (d_h - 1.0) / d_h)))
    if not rb_includes_thermal:
        f_e_tgt = ((d_h + 1.0) * (1.0 - eps) - 1.0) / d_h
        lam = max(0.0, min(1.0, (1.0 - f_e_tgt) / (1.0 - 1.0 / (d_h * d_h))))
        return float(lam * (d_h * d_h - 1.0) / (d_h * d_h))

    f_e_th = 1.0
    for t1, t2 in zip(T1_list, T2_list):
        f_e_th *= thermal_entanglement_fidelity_1q(duration, t1, t2)
    f_e_tgt = ((d_h + 1.0) * (1.0 - eps) - 1.0) / d_h
    denom = f_e_th - 1.0 / (d_h * d_h)
    if denom <= 1e-12 or f_e_th <= f_e_tgt:
        return 0.0
    lam = max(0.0, min(1.0, (f_e_th - f_e_tgt) / denom))
    return float(lam * (d_h * d_h - 1.0) / (d_h * d_h))


def lookup_qubit(param, w: int, default: float = 0.0) -> float:
    if isinstance(param, dict):
        return float(param.get(int(w), param.get(str(w), default)))
    return float(param)


def lookup_edge(param, wires, default: float = 0.0) -> float:
    if isinstance(param, dict):
        u, v = int(wires[0]), int(wires[1])
        for key in [(u, v), (v, u), f"{u},{v}", f"{v},{u}", f"{u}-{v}", f"{v}-{u}"]:
            if key in param:
                return float(param[key])
        return float(default)
    return float(param)


def deserialize_noise_param(noise_dict):
    """Convert JSON-serialized qubit/edge calibration dicts back to integer/tuple keys."""
    if noise_dict is None:
        return None
    out = dict(noise_dict)
    for k in ("T1", "T2", "t_1q", "p_single", "p_measure"):
        if k in out and isinstance(out[k], dict):
            out[k] = {int(a): float(b) for a, b in out[k].items()}
    for k in ("t_2q", "p_double"):
        if k in out and isinstance(out[k], dict):
            parsed = {}
            for edge_k, val in out[k].items():
                if isinstance(edge_k, str):
                    sep = "," if "," in edge_k else "-"
                    u, v = (int(x) for x in edge_k.split(sep))
                    parsed[(u, v)] = float(val)
                else:
                    parsed[tuple(int(x) for x in edge_k)] = float(val)
            out[k] = parsed
    return out


# =============================================================================
# 2. Native Pulse Duration & Two-Pass ALAP/ASAP Scheduler
# =============================================================================

def native_gate_duration(gate: str, wires, t_1q, t_2q) -> float:
    """
    Physical superconducting pulse duration:
      - RZ(theta): 0 ns (virtual Z frame update)
      - RX(theta), RY(theta): 2 * t_sx (two calibrated SX pulses)
      - Native 2q gate (CZ, ECR, CNOT): calibrated per-edge duration t_{2q,e}
    """
    g = gate.upper()
    if len(wires) == 1:
        if g == "RZ":
            return 0.0
        t_sx = lookup_qubit(t_1q, int(wires[0]), 24e-9)
        if g in ("RX", "RY"):
            return 2.0 * t_sx
        return t_sx
    return lookup_edge(t_2q, wires, 84e-9)


def analyze_native_timing(decisions, n_qubits: int, t_1q, t_2q, mode: str = "ALAP"):
    """
    O(L) two-pass ALAP/ASAP pulse scheduler over physical gate durations.
    Pre-activation idle time in |0> is excluded because amplitude and phase
    damping leave |0><0| invariant.
    """
    timing_trace = []
    for act in decisions:
        wires = [int(w) for w in act["wires"]]
        g = act["gate"].upper()
        dur = native_gate_duration(g, wires, t_1q, t_2q)
        timing_trace.append({"gate": g, "wires": wires, "duration": dur})

    forward_starts = []
    if mode.upper() == "ALAP":
        rev_clocks = defaultdict(float)
        alap_starts = []
        for op in reversed(timing_trace):
            sr = max([rev_clocks[w] for w in op["wires"]], default=0.0)
            er = sr + op["duration"]
            alap_starts.append(sr)
            for w in op["wires"]:
                rev_clocks[w] = er
        alap_starts.reverse()
        t_total = max(rev_clocks.values(), default=0.0)
        for i, op in enumerate(timing_trace):
            forward_starts.append(t_total - (alap_starts[i] + op["duration"]))
    else:
        fwd = defaultdict(float)
        for op in timing_trace:
            sf = max([fwd[w] for w in op["wires"]], default=0.0)
            forward_starts.append(sf)
            for w in op["wires"]:
                fwd[w] = sf + op["duration"]
        t_total = max(fwd.values(), default=0.0)

    fwd_clocks = defaultdict(float)
    activated = {w: False for w in range(n_qubits)}
    active_idle_by_qubit = {w: 0.0 for w in range(n_qubits)}
    active_idle_total = 0.0

    for i, op in enumerate(timing_trace):
        wires = op["wires"]
        dur = op["duration"]
        st = forward_starts[i]
        for w in wires:
            idle = st - fwd_clocks[w]
            if idle > 1e-12 and activated[w]:
                active_idle_by_qubit[w] += idle
                active_idle_total += idle
            fwd_clocks[w] = st + dur
            if dur > 0.0:
                activated[w] = True

    for w in range(n_qubits):
        idle = t_total - fwd_clocks[w]
        if idle > 1e-12 and activated[w]:
            active_idle_by_qubit[w] += idle
            active_idle_total += idle

    return {
        "total_circuit_duration": float(t_total),
        "active_idle_time_total": float(active_idle_total),
        "active_idle_by_qubit": active_idle_by_qubit,
        "forward_starts": forward_starts,
        "timing_trace": timing_trace,
    }


# =============================================================================
# 3. Classical Baseline Extractors (Calibrated DAG 8D & Graph-Measure 9D)
# =============================================================================

def extract_hardware_dag_descriptors(decisions, n_qubits: int, coupling_edges, noise_param: dict):
    """
    Extract the 8-dimensional Calibrated DAG baseline descriptors (plus auxiliary
    depth, width, ALAP ESP, and wire-sensitive Weisfeiler-Lehman hash):
      Structure (5d): M_param, N_ent, R_red, L_mean, JSD_hw
      Calibration (3d): C_gate, L_idle, tau_rel
    """
    n_ops = len(decisions)
    G = nx.DiGraph()
    G.add_node("src", gate="SRC", role="src", wires=())
    G.add_node("snk", gate="SNK", role="snk", wires=())
    last_on_wire = {q: "src" for q in range(n_qubits)}

    m_param = 0
    n_ent = 0
    red_count = 0
    edge_counts = defaultdict(int)
    undir_edges = sorted({(min(u, v), max(u, v)) for (u, v) in coupling_edges})
    last_node_info = {q: None for q in range(n_qubits)}

    for idx, act in enumerate(decisions):
        g = act["gate"].upper()
        ws = tuple(int(w) for w in act["wires"])
        nid = f"g{idx}"
        if len(ws) == 1:
            q = ws[0]
            m_param += 1
            prev = last_node_info[q]
            if prev is not None and prev[0] == g and prev[1] == ws:
                red_count += 1
            last_node_info[q] = (g, ws, idx)
            G.add_node(nid, gate=g, role="param", wires=ws)
            G.add_edge(last_on_wire[q], nid, role="single", wire=q)
            last_on_wire[q] = nid
        else:
            u, v = ws
            n_ent += 1
            e_key = (min(u, v), max(u, v))
            edge_counts[e_key] += 1
            pu = last_node_info[u]
            pv = last_node_info[v]
            if pu is not None and pv is not None and len(pu[1]) == 2 and pu[2] == pv[2]:
                prev_g, prev_ws, _ = pu
                if prev_g == g:
                    if g == "CZ" and set(prev_ws) == set(ws):
                        red_count += 1
                    elif g in ("CNOT", "ECR") and prev_ws == ws:
                        red_count += 1
            last_node_info[u] = (g, ws, idx)
            last_node_info[v] = (g, ws, idx)
            G.add_node(nid, gate=g, role="ent", wires=ws)
            if g == "CZ":
                G.add_edge(last_on_wire[u], nid, role="symmetric", wire=u)
                G.add_edge(last_on_wire[v], nid, role="symmetric", wire=v)
            else:
                G.add_edge(last_on_wire[u], nid, role="control", wire=u)
                G.add_edge(last_on_wire[v], nid, role="target", wire=v)
            last_on_wire[u] = nid
            last_on_wire[v] = nid

    for q in range(n_qubits):
        G.add_edge(last_on_wire[q], "snk", role="terminal", wire=q)

    topo = list(nx.topological_sort(G))
    dist = {u: 0 for u in topo}
    for u in topo:
        du = dist[u] + (0 if u in ("src", "snk") else 1)
        for v in G.successors(u):
            if du > dist[v]:
                dist[v] = du
    depth = int(dist["snk"])
    active_qubits = sum(1 for q in range(n_qubits) if last_on_wire[q] != "src")

    n_paths = {"snk": 1.0}
    s_paths = {"snk": 0.0}
    for u in reversed(topo):
        if u == "snk":
            continue
        succs = list(G.successors(u))
        n_u = sum(n_paths[v] for v in succs)
        add = 0.0 if u == "src" else 1.0
        s_u = sum(s_paths[v] + add * n_paths[v] for v in succs)
        n_paths[u] = n_u
        s_paths[u] = s_u
    l_mean = float(s_paths["src"] / max(n_paths["src"], 1.0))
    r_red = float(red_count / max(n_ops, 1))

    n_e = max(len(undir_edges), 1)
    if n_ent == 0:
        jsd_hw = 1.0
    else:
        p = np.array([edge_counts[e] / n_ent for e in undir_edges], dtype=np.float64)
        q_unif = np.full(n_e, 1.0 / n_e, dtype=np.float64)
        m_mix = 0.5 * (p + q_unif)
        kl_pm = float(np.sum(np.where(p > 0, p * np.log2(np.maximum(p, 1e-15) / m_mix), 0.0)))
        kl_qm = float(np.sum(q_unif * np.log2(q_unif / m_mix)))
        jsd_hw = float(0.5 * (kl_pm + kl_qm))

    tstats = analyze_native_timing(decisions, n_qubits, noise_param["t_1q"], noise_param["t_2q"], mode="ALAP")
    T1 = noise_param["T1"]
    T2 = noise_param["T2"]
    p_1q = noise_param["p_single"]
    p_2q = noise_param["p_double"]

    t2_eff_map = {q: min(lookup_qubit(T2, q, 100e-6), 2.0 * lookup_qubit(T1, q, 100e-6)) for q in range(n_qubits)}
    mean_t2 = float(np.mean(list(t2_eff_map.values())))

    c_gate = 0.0
    log_esp_gate = 0.0
    for act in decisions:
        g = act["gate"].upper()
        ws = [int(w) for w in act["wires"]]
        if len(ws) == 1:
            if g == "RZ":
                err = 0.0
            elif g in ("RX", "RY"):
                e_sx = lookup_qubit(p_1q, ws[0], 0.0)
                err = 2.0 * e_sx
                log_esp_gate += 2.0 * math.log(max(1e-9, 1.0 - e_sx))
            else:
                err = lookup_qubit(p_1q, ws[0], 0.0)
                log_esp_gate += math.log(max(1e-9, 1.0 - err))
        else:
            err = lookup_edge(p_2q, ws, 0.0)
            log_esp_gate += math.log(max(1e-9, 1.0 - err))
        c_gate += err

    l_idle = float(sum(tstats["active_idle_by_qubit"][q] / t2_eff_map[q] for q in range(n_qubits)))
    tau_rel = float(tstats["total_circuit_duration"] / mean_t2)
    esp_alap = float(math.exp(log_esp_gate - l_idle))

    for _, data in G.nodes(data=True):
        data["wl_label"] = f"{data.get('gate')}_{data.get('role')}_{data.get('wires')}"
    fp = nx.weisfeiler_lehman_graph_hash(G, node_attr="wl_label", edge_attr="role", iterations=3)

    feats = {
        "M_param": float(m_param),
        "N_ent": float(n_ent),
        "R_red": float(r_red),
        "L_mean": float(l_mean),
        "JSD_hw": float(jsd_hw),
        "C_gate": float(c_gate),
        "L_idle": float(l_idle),
        "tau_rel": float(tau_rel),
        "depth": float(depth),
        "width": float(active_qubits),
        "T_total": float(tstats["total_circuit_duration"]),
        "T_idle": float(tstats["active_idle_time_total"]),
        "esp_alap": float(esp_alap),
    }
    return fp, feats, G


def compute_graph_measure(G: nx.DiGraph):
    """Nine static undirected DAG graph descriptors (He et al., Adv. Quantum Technol. 2024)."""
    U = G.to_undirected()
    n = U.number_of_nodes()
    m = U.number_of_edges()
    if n <= 2:
        return [0.0] * 9
    degs = [d for _, d in U.degree()]
    avg_deg = float(np.mean(degs))
    density = float(nx.density(U))
    clustering = float(nx.average_clustering(U))
    transitivity = float(nx.transitivity(U))
    try:
        assort = float(nx.degree_assortativity_coefficient(U))
        if not np.isfinite(assort):
            assort = 0.0
    except Exception:
        assort = 0.0
    try:
        if nx.is_connected(U):
            asp = float(nx.average_shortest_path_length(U))
        else:
            comp = U.subgraph(max(nx.connected_components(U), key=len))
            asp = float(nx.average_shortest_path_length(comp))
    except Exception:
        asp = 0.0
    eff = float(nx.global_efficiency(U))
    return [float(n), float(m), avg_deg, density, clustering, transitivity, assort, asp, eff]
