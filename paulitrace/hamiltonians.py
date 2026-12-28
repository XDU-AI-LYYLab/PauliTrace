"""
Sparse Pauli Hamiltonian builders and standard coupling topologies.

Each Hamiltonian is represented as a list of (coeff, x_mask, z_mask) tuples,
where bit q of x_mask and z_mask encodes the single-qubit Pauli on qubit q:
  (0, 0) -> I,  (1, 0) -> X,  (0, 1) -> Z,  (1, 1) -> Y.
"""

import numpy as np


def chain_edges(n_qubits: int):
    """Return undirected nearest-neighbor edges for an open 1D chain."""
    return [(i, i + 1) for i in range(int(n_qubits) - 1)]


def grid_2x4_edges():
    """Return the 10 undirected edges of a 2 x 4 planar superconducting grid."""
    return [
        (0, 1), (1, 2), (2, 3),
        (4, 5), (5, 6), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]


def build_hamiltonian_paulis(kind: str, edges, n_qubits: int):
    """
    Build sparse O(n) Pauli decompositions for spin-1/2 benchmark Hamiltonians.

    Parameters
    ----------
    kind : str
        "heisenberg" for H = sum_{(u,v) in E} (X_u X_v + Y_u Y_v + Z_u Z_v),
        or "tfim" for H = -sum_{(u,v) in E} Z_u Z_v - sum_q X_q.
    edges : iterable of (int, int)
        Undirected interaction edges.
    n_qubits : int
        Number of qubits.

    Returns
    -------
    list of (float, int, int)
        List of (coefficient, x_mask, z_mask) tuples.
    """
    kind_l = kind.lower()
    terms = []
    if kind_l == "heisenberg":
        for u, v in edges:
            bu, bv = 1 << int(u), 1 << int(v)
            terms.append((1.0, bu | bv, 0))          # X_u X_v
            terms.append((1.0, bu | bv, bu | bv))    # Y_u Y_v
            terms.append((1.0, 0, bu | bv))          # Z_u Z_v
    elif kind_l == "tfim":
        for u, v in edges:
            bu, bv = 1 << int(u), 1 << int(v)
            terms.append((-1.0, 0, bu | bv))         # -Z_u Z_v
        for q in range(int(n_qubits)):
            terms.append((-1.0, 1 << q, 0))          # -X_q
    else:
        raise ValueError(f"Unsupported Hamiltonian kind: {kind}")
    return terms


def build_random_pauli_hamiltonian(n_qubits: int, n_terms: int, seed: int = 2026):
    """
    Construct a mismatched random 2-local Pauli control Hamiltonian with n_terms
    distinct unit-weight terms for Hamiltonian-specificity ablations.
    """
    rng = np.random.default_rng(seed)
    terms = []
    used = set()
    single_paulis = [(1, 0), (0, 1), (1, 1)]
    while len(terms) < int(n_terms):
        u, v = rng.choice(int(n_qubits), size=2, replace=False)
        u, v = int(min(u, v)), int(max(u, v))
        p1 = single_paulis[int(rng.integers(0, 3))]
        p2 = single_paulis[int(rng.integers(0, 3))]
        key = (u, p1, v, p2)
        if key in used:
            continue
        used.add(key)
        xm = (p1[0] << u) | (p2[0] << v)
        zm = (p1[1] << u) | (p2[1] << v)
        terms.append((1.0, xm, zm))
    return terms
