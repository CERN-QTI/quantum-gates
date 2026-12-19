import warnings

from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Clbit, Qubit
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

from src.quantum_gates.qiskit_provider import NoisyGatesBackend, NoisyGatesProvider


def test_process_layout_no_qiskit_deprecation_warnings():
    """NoisyGatesBackend.process_layout should use public CircuitInstruction APIs without warnings."""
    backend = NoisyGatesBackend(device=FakeBrisbane())
    circ = QuantumCircuit(3, 2)
    circ.h(0)
    circ.cx(0, 1)
    circ.delay(10, 2)
    circ.barrier()
    circ.measure([0, 1], [0, 1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        used_q, measure_qc, n_qubit = backend.process_layout(circ)

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == [], f"Unexpected DeprecationWarning(s): {[str(w.message) for w in dep_warnings]}"
    assert used_q == [0, 1]
    assert measure_qc == [(0, 0), (1, 1)]
    assert n_qubit == 2


def test_process_layout_multi_register_resolves_flat_indices():
    """process_layout should resolve circuit-wide flat bit indices across multiple registers."""
    backend = NoisyGatesBackend(device=FakeBrisbane())
    q0 = QuantumRegister(1, "q0")
    q1 = QuantumRegister(2, "q1")
    c0 = ClassicalRegister(1, "c0")
    c1 = ClassicalRegister(2, "c1")
    circ = QuantumCircuit(q0, q1, c0, c1)
    circ.h(q0[0])
    circ.cx(q0[0], q1[1])
    circ.measure(q1[1], c1[1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        used_q, measure_qc, n_qubit = backend.process_layout(circ)

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == []
    assert used_q == [0, 2]
    assert measure_qc == [(2, 2)]
    assert n_qubit == 2


def test_process_layout_standalone_bits_without_registers():
    """process_layout should work when bits are not attached to a named register."""
    backend = NoisyGatesBackend(device=FakeBrisbane())
    q0, q1 = Qubit(), Qubit()
    c0, c1 = Clbit(), Clbit()
    circ = QuantumCircuit([q0, q1, c0, c1])
    circ.x(q0)
    circ.cx(q0, q1)
    circ.measure(q1, c1)

    used_q, measure_qc, n_qubit = backend.process_layout(circ)

    assert used_q == [0, 1]
    assert measure_qc == [(1, 1)]
    assert n_qubit == 2


def test_ng_backend_run_offline_no_deprecation_warnings():
    """End-to-end offline FakeBackend run should emit no Qiskit DeprecationWarnings."""
    provider = NoisyGatesProvider()
    ng_backend = provider.get_ibm_backend("fake_brisbane")

    circ = QuantumCircuit(2, 2)
    circ.h(0)
    circ.cx(0, 1)
    circ.barrier()
    circ.measure([0, 1], [0, 1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        t_circ = ng_backend.ng_transpile(circ, init_layout=[0, 1], seed=42)
        counts = ng_backend.run(t_circ, shots=100).result().get_counts()

    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep_warnings == [], f"Unexpected DeprecationWarning(s): {[str(w.message) for w in dep_warnings]}"
    assert abs(sum(counts.values()) - 1.0) < 1e-5
    assert counts.get("00", 0.0) + counts.get("11", 0.0) > 0.85
