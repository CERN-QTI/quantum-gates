"""Performs simulations with the Noisy quantum gates approach.
"""
import numpy as np
import copy
import inspect
from typing import List, Optional, Tuple
from collections import Counter

from qiskit import QuantumCircuit

from .._gates.gates import Gates, standard_gates
from .._simulation.circuit import EfficientCircuit, BinaryCircuit
from .._simulation.circuit import Circuit, StandardCircuit
from .._utility.simulations_utility import permute_to_adjacent, permute_back

class MrAndersonSimulator(object):
    """
    Simulates a noisy quantum circuit by extracting gate instructions from a
    transpiled Qiskit ``QuantumCircuit`` and executing them with a custom backend.

    Shots may be parallelized, though this typically introduces overhead.
    For large workloads, consider parallelizing multiple simulator calls instead
    via ``src.utility.simulation_utility.perform_parallel_simulation``.

    Args:
        gates (Union[Gates, ScaledNoiseGates, NoiseFreeGates]):
            Gate set to be used, including pulse/noise definitions.
        CircuitClass (Union[Circuit, EfficientCircuit]):
            Backend computation class.
        parallel (bool):
            Whether to execute shots in parallel (default: False).

    Note:
        Use ``BinaryCircuit`` for non-linear qubit topologies. When doing so,
        ensure device parameters include all qubits up to the maximum index.

    Example:
        .. code:: python

            sim = MrAndersonSimulator(
                gates=standard_gates,
                CircuitClass=EfficientCircuit,
                parallel=False
            )

            out = sim.run(
                t_qiskit_circ=...,
                psi0=...,
                shots=1000,
                device_param=...,
                nqubit=2
            )

            print(out["probs"])

        Example output structure:

        .. code-block:: text

            {
                "probs": {...},               # final probability distribution
                "results": [...],             # per-shot mid/final measurement data
                "num_clbits": int,            # number of classical bits
                "mid_counts": {...},          # Aer-style classical memory counts
                "mid_only_counts": {...},     # mid-circuit writes before final measurements
                "statevector_readout": [...]  # saved statevectors (if any)
            }

    Attributes:
        gates: Gate definitions including pulse/noise data.
        CircuitClass: Backend circuit evaluator.
        parallel: Whether shots run in parallel.
    """

    def __init__(self, gates: Gates=standard_gates, CircuitClass=BinaryCircuit, parallel: bool=False):
        self.gates = gates() if inspect.isclass(gates) else gates  # Contains the information about the pulses.
        self.CircuitClass = CircuitClass
        self.parallel = parallel
        
    
    def run(self,
        t_qiskit_circ: QuantumCircuit,
        psi0: np.array,
        shots: int,
        device_param: dict,
        nqubit: int,
        bit_flip_bool=True,) -> dict:
        """
        Execute a noisy simulation of a transpiled Qiskit circuit on the given
        device model, starting from state ``psi0`` and running ``shots`` realizations.

        Args:
            t_qiskit_circ (QuantumCircuit): Transpiled circuit to simulate.
            psi0 (np.ndarray): Initial state vector.
            shots (int): Number of realizations.
            device_param (dict): Noise/device configuration.
            nqubit (int): Number of qubits implied by ``psi0``.
            bit_flip_bool (bool): Apply bit-flip correction during measurement.

        Returns:
            dict containing:
                • **"probs"** – final measurement probabilities (big-endian).
                • **"results"** – per-shot mid/final measurement data.
                • **"num_clbits"** – number of classical bits in the circuit.
                • **"mid_counts"** – aggregated Aer-style classical memory bitstrings.
                • **"mid_only_counts"** – mid-circuit writes before final measurements.
                • **"statevector_readout"** – measured statevectors, from mid measure.
        """
        
        # Process layout circuit
        qubits_layout_t, q_meas_list, n_qubit_used = self._process_layout(t_qiskit_circ)
        
        # Get total classical bits (for Aer-style output)
        num_clbits = len(t_qiskit_circ.clbits)
        
        # Infer width from psi0 (must be power of two)
        nqubit = int(round(np.log2(psi0.size)))
        if 2**nqubit != psi0.size:
            raise ValueError(f"psi0 length {psi0.size} is not a power of two.")

        # Strong validation against the FULL layout (not the used subset)
        self._validate_input_of_run(t_qiskit_circ, psi0, shots, device_param, nqubit)
        
        # Optional: warn if there are idle qubits (kept in simulation; correct but may cost perf)
        if n_qubit_used < nqubit and hasattr(self, "_logger"):
            self._logger.warning(
                f"{nqubit - n_qubit_used} qubit(s) are idle (no operations). They will be simulated as idling qubits."
            )

        # Count rz gates, construct swap lookup, generate data (representation of circuit compatible with simulation)
        # Preprocess circuit with the ACTIVE layout; nqubit is the full simulated width
        n_rz, data, data_measure = self._preprocess_circuit(
            t_qiskit_circ, n_qubit_used, qubits_layout_t
        )

        # Read data and apply Noisy Quantum gates for many shots to get preliminary probabilities
        # Perform simulation (psi0 spans full width nqubit; active_layout routes gates)
        probs, all_results = self._perform_simulation(
            shots,
            data,
            n_rz,
            nqubit,
            device_param,
            psi0,
            qubits_layout_t,
            data_measure,
            bit_flip_bool,
            t_qiskit_circ=t_qiskit_circ,
        )

        # Normalize final probabilities
        reordered_arr = np.asarray(probs, dtype=float)
        total_prob = reordered_arr.sum()
        if total_prob <= 0.0:
            raise ValueError(f"Unphysical probability vector: sum={total_prob}.")
        final_arr = reordered_arr / total_prob
        
        # This keeps things correct whether 'probs' is over all qubits or only the used subset
        prob_width = int(round(np.log2(final_arr.size)))
        if 2**prob_width != final_arr.size:
            raise ValueError("Internal error: probability vector length is not a power of two.")

        # Produce final counts-style readout
        counts_ng = self._measurement(
            prob=final_arr,
            q_meas_list=data_measure,
            n_qubit=prob_width,
            qubits_layout=qubits_layout_t
        )
        
        # Build count bitstrings with chronological processing.
        combined_mid_strings = []
        combined_memory_strings = []
        statevector_readout = []

        for shot in all_results:
            # Initialize all clbits to '0' (Aer default for unused)
            clbit_values = ['0'] * num_clbits

            # Sort events by step in ascending order (chronological)
            sorted_events = sorted(shot["mid"], key=lambda x: x["step"])
            
            # Process events in chronological order (later measurements overwrite earlier ones)
            for event in sorted_events:
                for c, val in zip(event["clbits"], event["outcome"]):
                    clbit_values[c] = str(val)
                
            mid_bitstring = _format_classical_bitstring(clbit_values, t_qiskit_circ)
            combined_mid_strings.append(mid_bitstring)

            # Final measurements happen after the mid-circuit writes and should
            # overwrite the same classical memory, matching Qiskit's get_counts().
            memory_values = clbit_values.copy()
            if shot["final"]:
                for c, val in shot["final"].items():
                    memory_values[c] = str(val)

            combined_memory_strings.append(
                _format_classical_bitstring(memory_values, t_qiskit_circ)
            )

            # Collect barrier statevectors if any
            statevector_readout.append(shot["barrier_statevectors"])


        # Count occurrences
        mid_counts = Counter(combined_memory_strings)
        mid_only_counts = Counter(combined_mid_strings)

        return {
            "probs": counts_ng,
            "results": all_results, # Mid-circuit measurement results
            "num_clbits": num_clbits, # Number of classical bits in circuit
            "mid_counts": dict(mid_counts), # Aer-style classical memory counts
            "mid_only_counts": dict(mid_only_counts), # Mid-circuit writes before final measurements
            "statevector_readout": statevector_readout, # Saved statevectors if any
        }
    
    
    def _process_layout(self, circ: QuantumCircuit) -> Tuple[List[int], List[Tuple[int, int]], int]:
        """
        Returns:
            used_q: list of physical qubit indices actually used (unsorted is fine)
            measure_qc: list of (qubit_index, flat_classical_bit_index)
            n_qubit: number of used qubits
        """
        used = set()
        measure_qc: List[Tuple[int, int]] = []

        for instr in circ.data:
            name = instr.operation.name
            if name in {"delay", "barrier"}:
                continue

            # Record qubits touched by this instruction (any arity)
            for qb in instr.qubits:
                used.add(circ.find_bit(qb).index)

            # Record measurements with flat classical index across all cregs
            if name == "measure":
                q = circ.find_bit(instr.qubits[0]).index
                c_flat = circ.find_bit(instr.clbits[0]).index
                measure_qc.append((q, c_flat))

        used_q = list(used)
        n_qubit = len(used_q)
        return used_q, measure_qc, n_qubit
 
    
    def _validate_input_of_run(self, t_qiskit_circ, psi0, shots, device_param, nqubit):
        """ Performs sanity checks on the input of the run() method. Raises an Exception if any mistakes are found. """

        # Check types
        if not isinstance(t_qiskit_circ, QuantumCircuit):
            raise ValueError(f"Expected argument t_qiskit_circ to be of type QuantumCircuit, but found {type(t_qiskit_circ)}.")
        
        if not isinstance(shots, int):
            raise ValueError(f"Expected argument shots to be of type int, but found {type(shots)}.")
        if not isinstance(device_param, dict):
            raise ValueError(f"Expected argument device_param to be of type dict, but found {type(device_param)}.")
        if not isinstance(nqubit, int):
            raise ValueError(f"Expected argument nqubit to be of type int, but found {type(nqubit)}.")

        # Check values
        if shots < 1:
            raise ValueError(f"Expected positive number of shots but found {shots}.")

        # Cross check number of qubits
        # psi0 must match the number of used qubits
        if psi0.shape != (2**nqubit,):
            raise ValueError(f"psi0 shape {psi0.shape} is incompatible with nqubit={nqubit} (expected {(2**nqubit,)}).")

        return  

    
    def _preprocess_circuit(self, t_qiskit_circ, n_qubit_used: int, used_logicals) -> tuple:
        """ Preprocess QuantumCircuit.data:
        - Count number of RZ gates (n_rz).
        - Structure data into chunks split around 'fancy-gates':
        - bring the circuit in a format (data) that is compatible with the rest of the simulation.
        data = [ [ops until first fancy], fancy_gate, [ops until next fancy], fancy_gate, ... ]
        """
        # Initialize
        n_rz = 0
        data = []
        data_measure = []
        current_chunk = []

        raw_data = t_qiskit_circ.data
    
        used_set = set(used_logicals)

        # Loop through the raw data, circuit representation from Qiskit
        # Each op is a CircuitInstruction, each i is the compilation step
        for i, op in enumerate(raw_data):
            op_name = op.operation.name
            
            q_idx = [t_qiskit_circ.find_bit(q).index for q in op.qubits]
            if any(q not in used_set for q in q_idx): continue
            c_idx = [t_qiskit_circ.find_bit(c).index for c in op.clbits]

            # Process fancy gates, namely reset_qubits, mid_measurement, statevector_readout and conditional gates
            # MEASUREMENT
            if op_name == "measure":
                # Is this a mid measurement? (any quantum op after it)
                remaining_ops = raw_data[i+1:]
                has_future_quantum = any(
                    (future_op.operation.name not in {"measure", "barrier", "delay"}) 
                    for future_op in remaining_ops
                )
                
                if has_future_quantum:
                    # Mid-circuit, treat as fancy gate
                    if current_chunk:
                        data.append((current_chunk, 0))
                        current_chunk = []
                    # Instead of mutating, we store a tuple with a tag
                    data.append((
                        ("mid_measurement", {
                            "op": op,       # Keep original CircuitInstruction for debugging if you like
                            "q_idx": q_idx, # Flat qubit indices (aligned with op.qubits)
                            "c_idx": c_idx, # Flat clbit indices (aligned with op.clbits)
                        }),
                        1
                    ))

                else:
                    # Final measurement → store for later
                    data_measure.append((q_idx[0], c_idx[0]))

            # RESET
            elif op_name == "reset":
                
                if current_chunk:
                    data.append((current_chunk, 0))
                    current_chunk = []

                # Expand multi-qubit reset into separate entries.
                # Use the PHYSICAL/flat index from Qiskit (find_bit().index) for consistency.
                data.append((("reset_qubits", {"op": op, "q_idx": q_idx}), 1))
            
            elif op_name == "barrier":
                # Check if we have a save_statevector with this barrier label
                if op.label is not None and 'save' in op.label: # save statevector with barrier as FANCY GATE
                    if current_chunk:
                        data.append((current_chunk, 0))
                        current_chunk = []
                        
                    data.append((op, 1)) # keep the save_statevector operation as is
                    
                else: # Normal barrier, just skip
                    continue

            # Not yet implemented fancy gates
            elif op_name in ("if_else", "if_test", "control_flow", "switch_case"):
                raise NotImplementedError("if condition found in circuit, which is not implemented yet.")
            
            elif op_name == 'swap':
                raise NotImplementedError("swap operation found in circuit, which is not implemented yet.")

            elif op_name in ("statevector_readout", "save_statevector", "save_state"):
                raise NotImplementedError("Use barrier with label 'save' for statevector readout")

            elif op_name in ("while_loop", "for_loop", "loop"):
                raise NotImplementedError("loop operation found in circuit, which is not implemented yet.")
                
            # BARRIER / DELAY
            elif op_name == "barrier" or op_name == "delay":
                continue

            # Non-fancy gates appending to current chunk
            elif op_name == "rz":
                n_rz += 1  # track rz count
                current_chunk.append(op)  # Also keep the rz in the chunk
            else:
                # Normal operation (only if in layout)
                # Check if this is a non-consecutive two-qubit gate
                if len(q_idx) == 2:
                    if abs(q_idx[0] - q_idx[1]) != 1:
                        # Non-consecutive: flush current chunk first
                        if current_chunk:
                            data.append((current_chunk, 0))
                            current_chunk = []
                        # Flag as non-consecutive two-qubit gate
                        data.append((op, 2))
                        continue
                
                # Consecutive or single-qubit: normal path
                current_chunk.append(op)

        # Flush final chunk if non-empty
        if current_chunk:
            data.append((current_chunk,0))

        return n_rz, data, data_measure

    def _perform_simulation(self,
                            shots: int,
                            data: list,
                            n_rz: int,
                            nqubit: int,
                            device_param: dict,
                            psi0: np.array,
                            qubit_layout: list,
                            data_measure: list,
                            bit_flip_bool: bool,
                            t_qiskit_circ: Optional[QuantumCircuit] = None) -> np.array:
        """ Performs the simulation shots many times and returns the resulting probability distribution.
        """
        # Setup results
        r_sum = np.zeros(2**nqubit)
        r_square_sum = np.zeros(2**nqubit)

        # Constants
        total_ops = sum(len(chunk) for chunk, flag in data if flag == 0)
        depth = total_ops - n_rz + 1

        # Create list of args
        arg_list = [
            {
                "data": copy.deepcopy(data),
                "data_measure": copy.deepcopy(data_measure),   # <--- added
                "circ": self.CircuitClass(nqubit, depth, copy.deepcopy(self.gates)),
                "device_param": copy.deepcopy(device_param),
                "psi0": copy.deepcopy(psi0),
                "bit_flip_bool": bit_flip_bool,
                "num_qubit": nqubit,
                "qubit_layout": copy.deepcopy(qubit_layout),
                "t_qiskit_circ": t_qiskit_circ,
            } for i in range(shots)
        ]
        
        all_results = []  # Store mid-circuit measurement results if needed

        # Perform computation parallel or sequentual
        if self.parallel:
            import multiprocessing

            # Configure pool
            cpu_count = multiprocessing.cpu_count()
            print(f"Our CPU count is {cpu_count}")

            n_processes = max(int(0.8 * cpu_count), 2)
            print(f"Use 80% of the cores, so {n_processes} processes.")

            chunksize = max(1, int(shots / n_processes) + (1 if shots % n_processes > 0 else 0))
            print(f"As we perform {shots} shots, we use a chunksize of {chunksize}.")

            # Compute
            p = multiprocessing.Pool(n_processes)
            for results_mid_measure, shot_result, final_outcomes, barrier_statevectors in p.imap_unordered(func=_single_shot, iterable=arg_list, chunksize=chunksize):
                # Add shot
                r_sum += shot_result
                r_square_sum += np.square(shot_result)

                all_results.append({
                    "mid": results_mid_measure,
                    "final": final_outcomes,
                    "barrier_statevectors": barrier_statevectors
                })
            # Shut down pool
            p.close()
            p.join()

        else:
            for arg in arg_list:
                # Compute
                results_mid_measure, shot_result, final_outcomes, barrier_statevectors = _single_shot(arg)

                r_sum += shot_result
                r_square_sum += np.square(shot_result)

                all_results.append({
                    "mid": results_mid_measure,
                    "final": final_outcomes, 
                    "barrier_statevectors": barrier_statevectors
                })

        # Calculate result
        r_mean = r_sum / shots
        r_var = r_square_sum / shots - np.square(r_mean)
        
        return r_mean, all_results
    
    def _measurement(self, prob : np.array, q_meas_list : list, n_qubit: int, qubits_layout: list) -> dict: 
        """This function take in input the measured qubits and the classical bits to store the information regarding also the swapping and give in ouput the probabilities of the possible outcomes.

        Args:
            prob (np.array): probabilities after the application of all the gates 
            q_meas_list (list): list of tuples, where each tuples indicate the qubit measured and the corresponding classic bit 
            n_qubit (int): total number of qubits 
            qubit_layout(list): qubit layout after the transpilation 

        Returns:
            dict: the keys are the possible states and the value the probabilities of measurement each state.
        """
        # Build mapping: physical qubit label -> local index
        phys_to_local = {q: i for i, q in enumerate(qubits_layout)}

        # Map physical qubits to local indices
        qc_v = [(phys_to_local[t[0]], t[1]) for t in q_meas_list]
        q_meas = [x[0] for x in qc_v]  # Local qubit indices

        # Create the vector with the bit strings
        binary_vector = np.array([format(i, f'0{n_qubit}b') for i in np.arange(2**n_qubit)], dtype=str)

        # Create a list of strings with the only string measured
        res = []

        for binary_str in binary_vector:
            temp = [binary_str[i] for i in q_meas]
            res.append(''.join(temp)) 
        
        # Create a dictionary to store the probabilities of measure one of the possible state
        sums = {}
        for value, bit_string in zip(prob, res):
            if bit_string not in sums:
                sums[bit_string] = 0.0
            sums[bit_string] += value

        return sums


def _resolve_qubit_index(qubit, t_qiskit_circ: Optional[QuantumCircuit]) -> int:
    """Resolve the flat circuit index of a Qiskit qubit via ``find_bit()``."""
    if t_qiskit_circ is None:
        raise ValueError("t_qiskit_circ must be provided to resolve qubit indices.")
    return t_qiskit_circ.find_bit(qubit).index


def _apply_gates_on_circuit(
        data: list,
        circ: Circuit or StandardCircuit or EfficientCircuit or BinaryCircuit, # type: ignore
        device_param: dict,
        qubit_layout: list,
        t_qiskit_circ: Optional[QuantumCircuit] = None,
    ) -> None:
    """ Applies the operations specified in data on the circuit.

    The constants regarding the device and noise are passed in device_param.

    Args:
        data (list): List of circuit instructions as preprocessed by the simulator.
        circ (Union[Circuit, StandardCircuit, EfficientCircuit]): Performs the computations.
        device_param (dict): Lookup for the noise information.
        qubit_layout (list): Layout of the used qubit.
        t_qiskit_circ (QuantumCircuit | None): Source circuit used to resolve bit indices.
    """

    # Unpack dict
    T1, T2, p, rout, p_int, t_int, tm, dt = (
        device_param["T1"],
        device_param["T2"],
        device_param["p"],
        device_param["rout"],
        device_param["p_int"],
        device_param["t_int"],
        device_param["tm"],
        device_param["dt"][0]
    )
    nqubit = circ.nqubit

    # Application logic for BinaryCircuit
    if isinstance(circ, BinaryCircuit):
        # Validate that all physical qubit indices are present in the layout
        layout_set = set(qubit_layout)
        for op in data:
            for q in op.qubits:
                q_r = _resolve_qubit_index(q, t_qiskit_circ)
                if q_r not in layout_set:
                    raise ValueError(
                        f"Physical qubit {q_r} from gate '{op.operation.name}' "
                        f"is not in qubits_layout {qubit_layout}. Ensure the "
                        f"transpiled circuit only uses qubits within the layout."
                    )

        # Apply gates
        for op in data:
            op_name = op.operation.name
            if op_name == 'rz':
                theta = float(op.operation.params[0])
                q_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ) # Real qubit
                q_v = qubit_layout.index(q_r) # Virtual qubit
                circ.Rz(q_v, theta)

            if op_name == 'sx':
                q_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ) # Real qubit
                q_v = qubit_layout.index(q_r) # Virtual qubit
                circ.SX(q_v, p[q_v], T1[q_v], T2[q_v])

            if op_name == 'x':
                q_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ) # Real qubit
                q_v = qubit_layout.index(q_r) # Virtual qubit
                circ.X(q_v, p[q_v], T1[q_v], T2[q_v])

            if op_name == 'ecr':
                q_ctr_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ) # Index control real qubit
                q_trg_r = _resolve_qubit_index(op.qubits[1], t_qiskit_circ) # Index target real qubit
                q_ctr_v = qubit_layout.index(q_ctr_r) # Index control virtual qubit
                q_trg_v = qubit_layout.index(q_trg_r) # Index target virtual qubit
                circ.ECR(q_ctr_v, q_trg_v, t_int[q_ctr_r][q_trg_r], p_int[q_ctr_r][q_trg_r], p[q_ctr_v], p[q_trg_v], T1[q_ctr_v], T2[q_ctr_v], T1[q_trg_v], T2[q_trg_v])

            if op_name == 'cx':
                q_ctr_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ) # Index control real qubit
                q_trg_r = _resolve_qubit_index(op.qubits[1], t_qiskit_circ) # Index target real qubit
                q_ctr_v = qubit_layout.index(q_ctr_r) # Index control virtual qubit
                q_trg_v = qubit_layout.index(q_trg_r) # Index target virtual qubit
                circ.CNOT(q_ctr_v, q_trg_v, t_int[q_ctr_r][q_trg_r], p_int[q_ctr_r][q_trg_r], p[q_ctr_v], p[q_trg_v], T1[q_ctr_v], T2[q_ctr_v], T1[q_trg_v], T2[q_trg_v])

            if op_name == 'delay':
                q_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ) # Real qubit
                q_v = qubit_layout.index(q_r) # Virtual qubit
                time = op.operation.duration * dt
                circ.relaxation(q_v, time, T1[q_v], T2[q_v])              

        return

    # Application logic for EfficientCircuit and Co.
    else:
        # Apply gates
        for op in data:
            op_name = op.operation.name

            if op_name == 'rz':
                theta = float(op.operation.params[0])
                q_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ)
                q_v = qubit_layout.index(q_r)
                circ.Rz(q_v, theta)

            if op_name == 'sx':
                q_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ)
                q_v = qubit_layout.index(q_r)
                for k in range(nqubit):
                    if k == q_v:
                        circ.SX(k, p[q_v], T1[q_v], T2[q_v])
                    else:
                        circ.I(k)

            if op_name == 'x':
                q_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ)
                q_v = qubit_layout.index(q_r)
                for k in range(nqubit):
                    if k == q_v:
                        circ.X(k, p[q_v], T1[q_v], T2[q_v])
                    else:
                        circ.I(k)

            if op_name == 'ecr':
                q_ctr_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ) # index control real qubit
                q_trg_r = _resolve_qubit_index(op.qubits[1], t_qiskit_circ) # index target real qubit
                q_ctr_v = qubit_layout.index(q_ctr_r)
                q_trg_v = qubit_layout.index(q_trg_r)
                for k in range(nqubit):
                    if k == q_ctr_v:
                        circ.ECR(k, q_trg_v, t_int[q_ctr_r][q_trg_r], p_int[q_ctr_r][q_trg_r], p[q_ctr_v], p[q_trg_v], T1[q_ctr_v], T2[q_ctr_v], T1[q_trg_v], T2[q_trg_v])
                    elif k == q_trg_v:
                        pass
                    else:
                        circ.I(k)

            if op_name == 'cx':
                q_ctr_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ) # index control real qubit
                q_trg_r = _resolve_qubit_index(op.qubits[1], t_qiskit_circ) # index target real qubit
                q_ctr_v = qubit_layout.index(q_ctr_r)
                q_trg_v = qubit_layout.index(q_trg_r)
                for k in range(nqubit):
                    if k == q_ctr_v:
                        circ.CNOT(k, q_trg_v, t_int[q_ctr_r][q_trg_r], p_int[q_ctr_r][q_trg_r], p[q_ctr_v], p[q_trg_v], T1[q_ctr_v], T2[q_ctr_v], T1[q_trg_v], T2[q_trg_v])
                    elif k == q_trg_v:
                        pass
                    else:
                        circ.I(k)

            if op_name == 'delay':
                q_r = _resolve_qubit_index(op.qubits[0], t_qiskit_circ)
                q_v = qubit_layout.index(q_r)
                time = op.operation.duration * dt
                for k in range(nqubit):
                    if k == q_v:
                        circ.relaxation(k, time, T1[q_v], T2[q_v])
                    else:
                        circ.I(k)

        return


def _single_shot(args: dict) -> np.array:
    """ Function used to simulate a single shot and return the corresponding result.

    Note:
        We have this method outside of the class such that it can be pickled.
    """
    circ = args["circ"]
    data = args["data"]
    data_measure = args.get("data_measure", [])
    device_param = args["device_param"]
    psi0 = args["psi0"]
    qubit_layout = args["qubit_layout"]
    bit_flip_bool =  args["bit_flip_bool"]
    t_qiskit_circ = args.get("t_qiskit_circ")
    psi = psi0
    mid_results = []  # Mid results
    barrier_statevectors = []  # Store saved statevectors if needed
    
    circ.reset(phase_reset=True)  # Reset internal state before starting
    
    for idx, (d, flag) in enumerate(data):
        if flag == 0:    # Normal gates chunk: apply gates and update statevector  
            _apply_gates_on_circuit(d, circ, device_param, qubit_layout, t_qiskit_circ=t_qiskit_circ)
            psi = circ.statevector(psi)
            circ.reset(phase_reset=False)  # Reset internal state for next chunk

        elif flag == 1: # Fancy gate: mid-circuit measurement, reset, or statevector readout
            if isinstance(d, tuple) and d[0] == "mid_measurement":
                op = d[1]
                qubits  = op["q_idx"]
                qubits_v = [qubit_layout.index(qubits[0])] # Map the real qubit to the virtual one
                clbits  = op["c_idx"]
                # Perform the mid-circuit measurement
                psi, outcome = circ.mid_measurement(psi, device_param, add_bitflip=bit_flip_bool, qubit_list=qubits_v, cbit_list = clbits)
                
                outcome1 = [int(x) for x in np.atleast_1d(outcome)]
                assert len(outcome1) == len(clbits), "Outcome/clbits length mismatch"
                
                # Record debug info
                mid_results.append({
                    "step": idx,
                    "qubits": qubits,
                    "clbits": clbits,
                    "outcome": outcome,
                    "statevector": psi.copy(),
                })

            elif isinstance(d, tuple) and d[0] == "reset_qubits":
                op = d[1]
                qubits = op["q_idx"]   # Already flat (transpiled indices)
                qubits_v = [qubit_layout.index(qubits[0])] # Map the real qubit to the virtual one

                # Collapse without classical writes
                psi, outcomes = circ.mid_measurement(
                    psi0=psi,
                    device_param=device_param,
                    add_bitflip=bit_flip_bool,
                    qubit_list=qubits_v,
                    cbit_list=None,
                )
                T1, T2, p = device_param["T1"], device_param["T2"], device_param["p"]

                # Apply X/I layer, map physical to virtual indices
                touched = set()
                for q, res in zip(qubits, outcomes):
                    q_v = qubit_layout.index(q)
                    touched.add(q_v)
                    if res == 1:
                        circ.X(i=q_v, p=p[q_v], T1=T1[q_v], T2=T2[q_v])
                    else:
                        circ.I(i=q_v)

                for k in range(circ.nqubit):
                    if k not in touched:
                        circ.I(i=k)   # Maintain full layer (no gaps)

                # Apply layer to state and reset builder
                psi = circ.statevector(psi)
                circ.reset(phase_reset=False)  # Reset internal state for next chunk

            elif d.operation.name == "barrier":
                # Handle save_statevector with barrier label
                if d.label is not None and 'save' in d.label:
                    psi_copy = psi.copy()
                    psi_copy = circ.statevector_readout(psi_copy)
                    # Save current statevector
                    barrier_statevectors.append((d.label, psi_copy))

            else:
                op_name = d.operation.name
                if op_name == "statevector_readout":
                    raise NotImplementedError("To save statevector, use barrier with label 'save'")

                elif op_name == "if_else":
                    raise NotImplementedError("if_else not implemented yet")

                else:
                    raise ValueError(f"Unknown / not yet implemented gate: {op_name}")
        
        elif flag == 2: # Non-consecutive two-qubit gate: permute, apply, and permute back
            n = circ.nqubit
            # Unpack dict
            T1, T2, p, rout, p_int, t_int, tm, dt = (
                device_param["T1"],
                device_param["T2"],
                device_param["p"],
                device_param["rout"],
                device_param["p_int"],
                device_param["t_int"],
                device_param["tm"],
                device_param["dt"][0]
            )

            q_ctr_r = _resolve_qubit_index(d.qubits[0], t_qiskit_circ)
            q_trg_r = _resolve_qubit_index(d.qubits[1], t_qiskit_circ)
            q_ctr_v = qubit_layout.index(q_ctr_r)
            q_trg_v = qubit_layout.index(q_trg_r)
            
            # Permute psi so the two qubits are adjacent
            psi_permuted, perm = permute_to_adjacent(psi, q_ctr_v, q_trg_v, n)
            op_name = d.operation.name
            # Apply gate at positions 0 and 1
            if op_name == 'ecr':
                circ.ECR(0, 1,
                        t_int[q_ctr_r][q_trg_r],
                        p_int[q_ctr_r][q_trg_r],
                        p[q_ctr_v], p[q_trg_v],
                        T1[q_ctr_v], T2[q_ctr_v],
                        T1[q_trg_v], T2[q_trg_v])
            elif op_name == 'cx':
                circ.CNOT(0, 1,
                        t_int[q_ctr_r][q_trg_r],
                        p_int[q_ctr_r][q_trg_r],
                        p[q_ctr_v], p[q_trg_v],
                        T1[q_ctr_v], T2[q_ctr_v],
                        T1[q_trg_v], T2[q_trg_v])
            else:
                raise ValueError(f"Unknown / not yet implemented gate: {op_name}")

            for k in range(2, n):
                circ.I(k)
            
            psi_permuted = circ.statevector(psi_permuted)
            circ.reset(phase_reset=False)
    
            # Permute psi back
            psi = permute_back(psi_permuted, perm, n)
            
    # Mid_measurement results in Qiskit clbit order
    qiskit_order_mid_results = mid_results[::-1]  

    # Final Measurements
    shot_result = np.square(np.abs(psi))

    # Final outcomes from last measurement
    final_outcomes = None
    if data_measure:
        probs = np.square(np.abs(psi))
        if probs.sum() == 0:
            raise ValueError("Statevector collapsed to zero norm after circuit execution.")
        probs = probs / probs.sum()

        outcome_index = np.random.choice(len(probs), p=probs)

        bitstring = format(outcome_index, f"0{circ.nqubit}b")

        phys_to_virtual = {q: i for i, q in enumerate(qubit_layout)}  

        final_outcomes = {}
        for q, c_idx in data_measure:
            local_q = phys_to_virtual[q]  # Map physical to virtual qubit
            final_outcomes[c_idx] = int(bitstring[local_q])  # Normal/MSB qubit order

    return qiskit_order_mid_results, shot_result, final_outcomes, barrier_statevectors


def _format_classical_bitstring(clbit_values: list[str], circ: QuantumCircuit) -> str:
    """Format flat classical memory the same way Qiskit displays counts."""
    if len(circ.cregs) <= 1:
        return ''.join(clbit_values[::-1])

    covered = sum(len(reg) for reg in circ.cregs)
    if covered != len(clbit_values):
        return ''.join(clbit_values[::-1])

    parts = []
    for reg in reversed(circ.cregs):
        indices = [circ.find_bit(bit).index for bit in reg]
        parts.append(''.join(clbit_values[i] for i in reversed(indices)))
    return ' '.join(parts)
