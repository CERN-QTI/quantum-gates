import os

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from src.quantum_gates.circuits import BinaryCircuit, EfficientCircuit
from src.quantum_gates.gates import NoiseFreeGates
from src.quantum_gates.simulators import MrAndersonSimulator, _apply_gates_on_circuit
from src.quantum_gates.utilities import compute_born_probabilities, post_process_split, pretty_print_data
from src.quantum_gates._utility.simulations_utility import (
    apply_phase_corrections,
    apply_phase_to_qubit,
    collapse_statevector,
    permute_back,
    permute_to_adjacent,
)
from tests.helpers.paths import helper_path


location = helper_path("result_samples")


def test_apply_phase_to_qubit_raises_on_real_array():
    """Passing a real-valued array raises TypeError."""
    # Arrange
    psi = np.array([1.0, 0.0])

    # Act & Assert
    with pytest.raises(TypeError, match="Psi must be a complex array"):
        apply_phase_to_qubit(psi, qubit=0, dim=2, n=1, phase=np.pi / 4)


def test_apply_phase_to_qubit_zero_phase_is_identity():
    """Applying phase=0 leaves the statevector unchanged."""
    # Arrange
    psi = np.array([0.5, 0.5j, -0.5, -0.5j])
    expected = psi.copy()

    # Act
    result = apply_phase_to_qubit(psi.copy(), qubit=0, dim=4, n=2, phase=0.0)

    # Assert
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_apply_phase_to_qubit_zero_state_unaffected():
    """Applying any phase when qubit is always |0> leaves statevector unchanged."""
    # Arrange
    psi = np.array([1.0 + 0j, 0.0, 0.0, 0.0])
    expected = psi.copy()

    # Act
    result = apply_phase_to_qubit(psi.copy(), qubit=0, dim=4, n=2, phase=np.pi / 3)

    # Assert
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_apply_phase_to_qubit_one_state():
    """Applying phase to |1> single-qubit state multiplies amplitude by exp(i*phase)."""
    # Arrange
    phase = np.pi / 4
    psi = np.array([0.0 + 0j, 1.0 + 0j])
    expected = np.array([0.0, np.exp(1j * phase)])

    # Act
    result = apply_phase_to_qubit(psi.copy(), qubit=0, dim=2, n=1, phase=phase)

    # Assert
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_apply_phase_to_qubit_superposition():
    """Applying phase pi to qubit in |+> state gives |-> state."""
    # Arrange
    psi = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)
    expected = np.array([1 / np.sqrt(2), -1 / np.sqrt(2)])

    # Act
    result = apply_phase_to_qubit(psi.copy(), qubit=0, dim=2, n=1, phase=np.pi)

    # Assert
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_apply_phase_to_qubit_two_qubits_targets_correct_qubit():
    """For 2 qubits, phase is applied only to amplitudes where the target qubit is |1>."""
    # Arrange
    psi = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    phase = np.pi / 2

    # Act, Assert
    result = apply_phase_to_qubit(psi.copy(), qubit=0, dim=4, n=2, phase=phase)
    expected = np.array(
        [0.5, 0.5, 0.5 * np.exp(1j * phase), 0.5 * np.exp(1j * phase)]
    )
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."

    # Act, Assert
    result = apply_phase_to_qubit(psi.copy(), qubit=1, dim=4, n=2, phase=phase)
    expected = np.array(
        [0.5, 0.5 * np.exp(1j * phase), 0.5, 0.5 * np.exp(1j * phase)]
    )
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_apply_phase_to_qubit_2pi_is_identity():
    """Applying phase 2*pi is equivalent to identity up to floating point."""
    # Arrange
    psi = np.array([0.6, 0.8j])

    # Act
    result = apply_phase_to_qubit(psi.copy(), qubit=0, dim=2, n=1, phase=2 * np.pi)

    # Assert
    assert np.allclose(result, psi), f"Expected {psi} but got {result}."


def test_apply_phase_corrections_no_phases_is_identity():
    """All-zero phases leave the statevector unchanged."""
    # Arrange
    psi = np.array([0.5, 0.5j, -0.5, -0.5j])
    expected = psi.copy()

    # Act
    result = apply_phase_corrections(psi, phases=[0.0, 0.0])

    # Assert
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_apply_phase_corrections_preserves_norm():
    """Phase corrections preserve the L2 norm of the statevector."""
    # Arrange
    psi = np.array([0.5 + 0.1j, 0.3 - 0.2j, 0.4 + 0.3j, 0.1 - 0.5j])
    psi /= np.linalg.norm(psi)
    phases = [np.pi / 3, 1.7]

    # Act
    result = apply_phase_corrections(psi, phases)

    # Assert
    assert abs(np.linalg.norm(result) - 1.0) < 1e-12, (
        f"Expected unit norm but got {np.linalg.norm(result)}"
    )


def test_apply_phase_corrections_single_qubit():
    """Single qubit in |1> with phase pi/4 gives exp(i*pi/4)."""
    # Arrange
    phase = np.pi / 4
    psi = np.array([0.0 + 0j, 1.0 + 0j])
    expected = np.array([0.0, np.exp(1j * phase)])

    # Act
    result = apply_phase_corrections(psi, phases=[phase])

    # Assert
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_apply_phase_corrections_multi_qubit_selective():
    """Phase on qubit 0 only; qubit 1 amplitudes are untouched."""
    # Arrange
    psi = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    phase = np.pi / 2

    # Act
    result = apply_phase_corrections(psi, phases=[phase, 0.0])

    # Assert
    expected = np.array(
        [0.5, 0.5, 0.5 * np.exp(1j * phase), 0.5 * np.exp(1j * phase)]
    )
    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_apply_phase_corrections_does_not_mutate_input():
    """The original statevector must not be modified."""
    # Arrange
    psi = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=complex)
    original = psi.copy()

    # Act
    apply_phase_corrections(psi, phases=[np.pi])

    # Assert
    assert np.array_equal(psi, original), "Input statevector was mutated."


def test_apply_phase_corrections_matches_manual_loop():
    """Cross-check: result must equal a manual apply_phase_to_qubit loop."""
    # Arrange
    rng = np.random.default_rng(42)
    psi = rng.random(8) + 1j * rng.random(8)
    psi /= np.linalg.norm(psi)
    phases = [0.5, -1.2, np.pi]

    # Act
    result = apply_phase_corrections(psi, phases)

    # Assert
    expected = psi.copy()
    dim = len(expected)
    n = 3
    for qubit in range(n):
        if phases[qubit] != 0:
            expected = apply_phase_to_qubit(
                expected, qubit, dim, n, phase=phases[qubit]
            )

    assert np.allclose(result, expected), f"Expected {expected} but got {result}."


def test_post_process_split_mean():
    # Arrange
    source_filenames = [f"{location}/file{i}.txt" for i in range(1, 5)]
    target_filenames = [f"{location}/target.txt"]

    # Act
    post_process_split(source_filenames, target_filenames, 4)
    mean_array = np.loadtxt(target_filenames[0])

    # Assert
    mean_expected = np.array([0.8, 0.05, 0.05, 0.1])
    assert all(
        abs(mean_array[i] - mean_expected[i]) < 1e-9
        for i in range(len(source_filenames))
    ), f"Expected {mean_expected} but found {mean_array}."

    for f in target_filenames:
        os.remove(f)


def test_born_probabilities_zero_state():
    # Arrange
    psi = np.array([1.0, 0.0], dtype=complex)

    # Act
    p0, p1 = compute_born_probabilities(psi, target_qubit=0, n=1)

    # Assert
    assert np.isclose(p0, 1.0)
    assert np.isclose(p1, 0.0)


def test_born_probabilities_one_state():
    # Arrange
    psi = np.array([0.0, 1.0], dtype=complex)

    # Act
    p0, p1 = compute_born_probabilities(psi, target_qubit=0, n=1)

    # Assert
    assert np.isclose(p0, 0.0)
    assert np.isclose(p1, 1.0)


def test_born_probabilities_superposition():
    # Arrange
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)

    # Act
    p0, p1 = compute_born_probabilities(psi, target_qubit=0, n=1)

    # Assert
    assert np.isclose(p0, 0.5)
    assert np.isclose(p1, 0.5)


def test_born_probabilities_sum_to_one_for_normalized_state():
    # Arrange
    rng = np.random.default_rng(0)
    psi = rng.random(2**3) + 1j * rng.random(2**3)
    psi /= np.linalg.norm(psi)

    # Act
    p0, p1 = compute_born_probabilities(psi, target_qubit=1, n=3)

    # Assert
    assert np.isclose(p0 + p1, 1.0)


def test_born_probabilities_sum_to_state_weight_for_unnormalized_state():
    # Arrange
    psi = np.array([np.sqrt(0.20), np.sqrt(0.05)], dtype=complex)

    # Act
    p0, p1 = compute_born_probabilities(psi, target_qubit=0, n=1)

    # Assert
    assert np.isclose(p0, 0.20)
    assert np.isclose(p1, 0.05)
    assert np.isclose(p0 + p1, np.vdot(psi, psi).real)


def test_born_probabilities_match_loop_implementation():
    # Arrange
    psi = np.random.rand(2**4) + 1j * np.random.rand(2**4)
    psi /= np.linalg.norm(psi)
    n = 4
    target = 2
    expected = [0.0, 0.0]

    for idx, amp in enumerate(psi):
        measured_bit = (idx >> (n - 1 - target)) & 1
        expected[measured_bit] += amp.real**2 + amp.imag**2

    # Act
    result = compute_born_probabilities(psi, target, n)

    # Assert
    assert np.allclose(result, expected)


def test_collapse_zeros_out_correct_amplitudes():
    psi = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)

    result = collapse_statevector(psi.copy(), target_qubit=0, outcome=0, n=1)

    assert result[1] == 0.0
    assert result[0] != 0.0


def test_collapse_to_one_zeros_correct_amplitudes():
    psi = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)

    result = collapse_statevector(psi.copy(), target_qubit=0, outcome=1, n=1)

    assert result[0] == 0.0
    assert result[1] != 0.0


def test_collapse_matches_old_loop():
    rng = np.random.default_rng(7)
    psi = rng.random(2**4) + 1j * rng.random(2**4)
    psi /= np.linalg.norm(psi)
    n, target, outcome = 4, 2, 0

    psi_old = psi.copy()
    mask_pos = n - 1 - target
    for idx in range(len(psi_old)):
        if ((idx >> mask_pos) & 1) != outcome:
            psi_old[idx] = 0.0

    psi_new = collapse_statevector(psi.copy(), target, outcome, n)

    np.testing.assert_array_almost_equal(psi_new, psi_old)


def test_collapse_preserves_correct_amplitudes():
    rng = np.random.default_rng(3)
    psi = rng.random(2**3) + 1j * rng.random(2**3)
    psi /= np.linalg.norm(psi)
    psi_original = psi.copy()

    result = collapse_statevector(psi.copy(), target_qubit=1, outcome=0, n=3)

    n, target = 3, 1
    for idx in range(len(result)):
        if ((idx >> (n - 1 - target)) & 1) == 0:
            assert result[idx] == psi_original[idx]


def computational_basis_state(index: int, n: int) -> np.ndarray:
    psi = np.zeros(2**n, dtype=complex)
    psi[index] = 1.0
    return psi


def test_permute_brings_qubits_to_front():
    n = 4
    rng = np.random.default_rng(42)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    _, perm = permute_to_adjacent(psi, q_ctr_v=0, q_trg_v=3, n=n)

    assert perm[0] == 0
    assert perm[1] == 3


def test_permute_consecutive_qubits_unchanged():
    n = 4
    rng = np.random.default_rng(0)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    psi_permuted, _ = permute_to_adjacent(psi, q_ctr_v=0, q_trg_v=1, n=n)

    np.testing.assert_array_almost_equal(psi_permuted, psi)


def test_permute_preserves_norm():
    n = 5
    rng = np.random.default_rng(7)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    psi_permuted, _ = permute_to_adjacent(psi, q_ctr_v=1, q_trg_v=4, n=n)

    assert np.isclose(np.linalg.norm(psi_permuted), 1.0)


def test_permute_preserves_all_amplitudes():
    n = 4
    rng = np.random.default_rng(3)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    psi_permuted, _ = permute_to_adjacent(psi, q_ctr_v=0, q_trg_v=3, n=n)

    np.testing.assert_array_almost_equal(
        np.sort(np.abs(psi_permuted)),
        np.sort(np.abs(psi)),
    )


def test_permute_perm_is_valid_permutation():
    n = 5
    rng = np.random.default_rng(1)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    _, perm = permute_to_adjacent(psi, q_ctr_v=2, q_trg_v=4, n=n)

    assert sorted(perm) == list(range(n))


def test_permute_back_inverts_permute_to_adjacent():
    n = 4
    rng = np.random.default_rng(42)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    psi_permuted, perm = permute_to_adjacent(psi, q_ctr_v=0, q_trg_v=3, n=n)
    psi_recovered = permute_back(psi_permuted, perm, n)

    np.testing.assert_array_almost_equal(psi_recovered, psi)


def test_permute_back_inverts_for_various_qubit_pairs():
    n = 5
    pairs = [(0, 2), (1, 4), (0, 4), (2, 3), (1, 3)]
    rng = np.random.default_rng(99)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    for q_ctr_v, q_trg_v in pairs:
        psi_permuted, perm = permute_to_adjacent(psi, q_ctr_v, q_trg_v, n)
        psi_recovered = permute_back(psi_permuted, perm, n)
        np.testing.assert_array_almost_equal(
            psi_recovered,
            psi,
            err_msg=f"Round trip failed for qubits ({q_ctr_v}, {q_trg_v})",
        )


def test_permute_back_preserves_norm():
    n = 4
    rng = np.random.default_rng(5)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    psi_permuted, perm = permute_to_adjacent(psi, q_ctr_v=1, q_trg_v=3, n=n)
    psi_recovered = permute_back(psi_permuted, perm, n)

    assert np.isclose(np.linalg.norm(psi_recovered), 1.0)


def test_permute_back_consecutive_qubits_unchanged():
    n = 4
    rng = np.random.default_rng(11)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    psi_permuted, perm = permute_to_adjacent(psi, q_ctr_v=0, q_trg_v=1, n=n)
    psi_recovered = permute_back(psi_permuted, perm, n)

    np.testing.assert_array_almost_equal(psi_recovered, psi)


def test_permute_back_large_statevector():
    n = 17
    rng = np.random.default_rng(0)
    psi = rng.random(2**n) + 1j * rng.random(2**n)
    psi /= np.linalg.norm(psi)

    psi_permuted, perm = permute_to_adjacent(psi, q_ctr_v=0, q_trg_v=16, n=n)
    psi_recovered = permute_back(psi_permuted, perm, n)

    np.testing.assert_array_almost_equal(psi_recovered, psi)


def test_pretty_print_data_with_and_without_circuit(capsys):
    """pretty_print_data should format flat indices when circ is passed and avoid _index without it."""
    q0 = QuantumRegister(1, "q0")
    q1 = QuantumRegister(1, "q1")
    c0 = ClassicalRegister(1, "c0")
    c1 = ClassicalRegister(1, "c1")
    qc = QuantumCircuit(q0, q1, c0, c1)
    qc.x(q1[0])
    qc.measure(q0[0], c1[0])
    qc.barrier(label="save_sv_0")
    qc.rz(0.1, q1[0])

    sim = MrAndersonSimulator(gates=NoiseFreeGates())
    _, data, _ = sim._preprocess_circuit(qc, n_qubit_used=2, used_logicals=[0, 1])

    pretty_print_data(data, circ=qc)
    out_with_circ = capsys.readouterr().out
    assert "Chunk 0: x[1]" in out_with_circ
    assert "Fancy 1: mid_measurement qubits=[0] clbits=[1]" in out_with_circ
    assert "Fancy 2: barrier qubits=['0', '1'] clbits=[]" in out_with_circ
    assert "Chunk 3: rz[1]" in out_with_circ

    pretty_print_data(data)
    out_without_circ = capsys.readouterr().out
    assert 'Chunk 0: x[<Qubit register=(1, "q1"), index=0>]' in out_without_circ
    assert "Fancy 1: mid_measurement qubits=[0] clbits=[1]" in out_without_circ
    assert (
        "Fancy 2: barrier qubits=['<Qubit register=(1, \"q0\"), index=0>', "
        "'<Qubit register=(1, \"q1\"), index=0>'] clbits=[]" in out_without_circ
    )
    assert 'Chunk 3: rz[<Qubit register=(1, "q1"), index=0>]' in out_without_circ

    # Exercise the else: branch with a raw CircuitInstruction containing a clbit too.
    measure_instr = qc.data[1]
    pretty_print_data([(measure_instr, 1)], circ=qc)
    assert "Fancy 0: measure qubits=['0'] clbits=['1']" in capsys.readouterr().out

    pretty_print_data([(measure_instr, 1)])
    assert (
        "Fancy 0: measure qubits=['<Qubit register=(1, \"q0\"), index=0>'] "
        "clbits=['<Clbit register=(1, \"c1\"), index=0>']" in capsys.readouterr().out
    )


@pytest.mark.parametrize("circuit_cls", [BinaryCircuit, EfficientCircuit])
def test_apply_gates_on_circuit_requires_t_qiskit_circ(circuit_cls):
    """_apply_gates_on_circuit requires t_qiskit_circ for non-empty chunks."""
    qc = QuantumCircuit(1)
    qc.x(0)
    data = list(qc.data)
    device_param = {
        "T1": [1e-4],
        "T2": [1e-4],
        "p": [0.0],
        "rout": [0.0],
        "p_int": [[0.0]],
        "t_int": [[0.0]],
        "tm": [0.0],
        "dt": [1e-9],
    }
    circ = circuit_cls(nqubit=1, depth=1, gates=NoiseFreeGates())

    with pytest.raises(ValueError, match="t_qiskit_circ must be provided"):
        _apply_gates_on_circuit(data, circ, device_param, qubit_layout=[0], t_qiskit_circ=None)

    _apply_gates_on_circuit([], circ, device_param, qubit_layout=[0], t_qiskit_circ=None)
    _apply_gates_on_circuit(data, circ, device_param, qubit_layout=[0], t_qiskit_circ=qc)
