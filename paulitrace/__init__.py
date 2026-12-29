"""
PauliTrace: Hamiltonian- and Hardware-Aware Backward Pauli Propagation
for Quantum Architecture Prescreening.
"""

from paulitrace.hamiltonians import (
    build_hamiltonian_paulis,
    build_random_pauli_hamiltonian,
    chain_edges,
    grid_2x4_edges,
)
from paulitrace.native_schedule import (
    analyze_native_timing,
    compute_graph_measure,
    deserialize_noise_param,
    exact_thermal_damping_params,
    extract_hardware_dag_descriptors,
    native_gate_duration,
    rb_error_to_residual_pl_depol,
)
from paulitrace.extractor import (
    PAULITRACE_5D_KEYS,
    extract_paulitrace_descriptors,
    extract_paulitrace_vector,
)

__all__ = [
    "PAULITRACE_5D_KEYS",
    "analyze_native_timing",
    "build_hamiltonian_paulis",
    "build_random_pauli_hamiltonian",
    "chain_edges",
    "compute_graph_measure",
    "deserialize_noise_param",
    "exact_thermal_damping_params",
    "extract_hardware_dag_descriptors",
    "extract_paulitrace_descriptors",
    "extract_paulitrace_vector",
    "grid_2x4_edges",
    "native_gate_duration",
    "rb_error_to_residual_pl_depol",
]
