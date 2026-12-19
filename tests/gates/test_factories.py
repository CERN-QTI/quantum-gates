import pickle

import numpy as np
import pytest

from src.quantum_gates._gates.factories import DEFAULT_TG
from src.quantum_gates.factories import (
    BitflipFactory,
    CNOTFactory,
    CNOTInvFactory,
    CRFactory,
    DepolarizingFactory,
    ECRFactory,
    ECRInvFactory,
    RelaxationFactory,
    SingleQubitGateFactory,
    SXFactory,
    XFactory,
)
from src.quantum_gates.gates import standard_gates
from src.quantum_gates.integrators import Integrator
from src.quantum_gates.pulses import constant_pulse, gaussian_pulse


SEED = 12345
LEGACY_TG = 35 * 10**(-9)
CUSTOM_TG = 20e-9
SCALE_FACTOR = 2.0

NO_INTEGRATOR_FACTORIES = (
    BitflipFactory,
    DepolarizingFactory,
    RelaxationFactory,
)
INTEGRATOR_FACTORIES = (
    SingleQubitGateFactory,
    XFactory,
    SXFactory,
    CRFactory,
    CNOTFactory,
    CNOTInvFactory,
    ECRFactory,
    ECRInvFactory,
)
ALL_FACTORIES = NO_INTEGRATOR_FACTORIES + INTEGRATOR_FACTORIES
INVALID_TG_VALUES = (0, -1e-9, np.nan, np.inf, -np.inf, True, False)

COMPOSITE_SUBFACTORY_PATHS = {
    XFactory: (("constructor",),),
    SXFactory: (("constructor",),),
    CNOTFactory: (
        ("cr_c",),
        ("single_qubit_gate_c",),
        ("x_c",),
        ("x_c", "constructor"),
        ("sx_c",),
        ("sx_c", "constructor"),
        ("relaxation_c",),
    ),
    CNOTInvFactory: (
        ("cr_c",),
        ("single_qubit_gate_c",),
        ("x_c",),
        ("x_c", "constructor"),
        ("sx_c",),
        ("sx_c", "constructor"),
        ("relaxation_c",),
    ),
    ECRFactory: (
        ("cr_c",),
        ("x_c",),
        ("x_c", "constructor"),
        ("relaxation_c",),
    ),
    ECRInvFactory: (
        ("cr_c",),
        ("x_c",),
        ("x_c", "constructor"),
        ("sx_c",),
        ("sx_c", "constructor"),
        ("single_qubit_gate_c",),
        ("relaxation_c",),
    ),
}

DEFAULT_MATCH_CASES = (
    (BitflipFactory, "bitflip", (100e-9, 0.02)),
    (DepolarizingFactory, "depolarizing", (100e-9, 0.01)),
    (RelaxationFactory, "relaxation", (100e-9, 100e-6, 80e-6)),
    (SingleQubitGateFactory, "single_qubit_gate", (np.pi / 3, np.pi / 5, 0.001, 100e-6, 80e-6)),
    (XFactory, "X", (np.pi / 4, 0.001, 100e-6, 80e-6)),
    (SXFactory, "SX", (np.pi / 4, 0.001, 100e-6, 80e-6)),
    (CRFactory, "CR", (np.pi / 4, np.pi / 6, 120e-9, 0.01, 100e-6, 80e-6, 120e-6, 90e-6)),
    (CNOTFactory, "CNOT", (0.2, 0.3, 300e-9, 0.02, 0.001, 0.001, 100e-6, 80e-6, 120e-6, 90e-6)),
    (CNOTInvFactory, "CNOT_inv", (0.2, 0.3, 300e-9, 0.02, 0.001, 0.001, 100e-6, 80e-6, 120e-6, 90e-6)),
    (ECRFactory, "ECR", (0.2, 0.3, 300e-9, 0.02, 0.001, 0.001, 100e-6, 80e-6, 120e-6, 90e-6)),
    (ECRInvFactory, "ECR_inv", (0.2, 0.3, 300e-9, 0.02, 0.001, 0.001, 100e-6, 80e-6, 120e-6, 90e-6)),
)


@pytest.fixture(scope="module")
def integrator():
    return Integrator(constant_pulse)


def _make_factory(factory_cls, integrator, tg=None):
    if factory_cls in NO_INTEGRATOR_FACTORIES:
        return factory_cls() if tg is None else factory_cls(tg=tg)
    return factory_cls(integrator) if tg is None else factory_cls(integrator, tg=tg)


def _make_factory_positional(factory_cls, integrator, tg):
    if factory_cls in NO_INTEGRATOR_FACTORIES:
        return factory_cls(tg)
    return factory_cls(integrator, tg)


def _get_nested_attr(obj, path):
    for attr in path:
        obj = getattr(obj, attr)
    return obj


def _sample_with_seed(func, *args):
    np.random.seed(SEED)
    return func(*args)


def test_default_tg_constant():
    assert type(DEFAULT_TG) is float
    assert DEFAULT_TG == 35e-9
    assert DEFAULT_TG == LEGACY_TG


@pytest.mark.parametrize("factory_cls", ALL_FACTORIES)
def test_all_factories_default_tg(factory_cls, integrator):
    factory = _make_factory(factory_cls, integrator)
    assert type(factory.tg) is float
    assert factory.tg == DEFAULT_TG
    assert factory.tg == 35e-9
    assert factory.tg == LEGACY_TG


@pytest.mark.parametrize("factory_cls", ALL_FACTORIES)
@pytest.mark.parametrize("raw_tg", (1, 35, np.int64(2), np.float64(20e-9)))
def test_all_factories_coerce_tg_to_float(factory_cls, integrator, raw_tg):
    factory_kw = _make_factory(factory_cls, integrator, tg=raw_tg)
    factory_pos = _make_factory_positional(factory_cls, integrator, raw_tg)

    assert type(factory_kw.tg) is float
    assert factory_kw.tg == float(raw_tg)
    assert type(factory_pos.tg) is float
    assert factory_pos.tg == float(raw_tg)


@pytest.mark.parametrize("factory_cls,subfactory_paths", list(COMPOSITE_SUBFACTORY_PATHS.items()))
def test_composite_factories_propagate_tg(factory_cls, subfactory_paths, integrator):
    factory = _make_factory(factory_cls, integrator, tg=CUSTOM_TG)
    for path in subfactory_paths:
        subfactory = _get_nested_attr(factory, path)
        assert type(subfactory.tg) is float
        assert subfactory.tg == CUSTOM_TG


@pytest.mark.parametrize("factory_cls", ALL_FACTORIES)
@pytest.mark.parametrize("invalid_tg", INVALID_TG_VALUES)
def test_invalid_tg_raises_value_error(factory_cls, invalid_tg, integrator):
    with pytest.raises(ValueError):
        _make_factory(factory_cls, integrator, tg=invalid_tg)


@pytest.mark.parametrize("factory_cls,gate_attr,args", DEFAULT_MATCH_CASES)
def test_default_tg_matches_explicit_and_standard_gates(factory_cls, gate_attr, args, integrator):
    default_factory = _make_factory(factory_cls, integrator)
    explicit_factory = _make_factory(factory_cls, integrator, tg=LEGACY_TG)

    default_out = _sample_with_seed(default_factory.construct, *args)
    explicit_out = _sample_with_seed(explicit_factory.construct, *args)
    standard_out = _sample_with_seed(getattr(standard_gates, gate_attr), *args)

    np.testing.assert_array_equal(default_out, explicit_out)
    np.testing.assert_array_equal(default_out, standard_out)


def test_bitflip_scale_invariance():
    tm, rout = 100e-9, 0.02
    base = _sample_with_seed(BitflipFactory(tg=DEFAULT_TG).construct, tm, rout)
    scaled = _sample_with_seed(
        BitflipFactory(tg=SCALE_FACTOR * DEFAULT_TG).construct,
        SCALE_FACTOR * tm,
        rout,
    )
    np.testing.assert_allclose(scaled, base, rtol=1e-12, atol=1e-12)


def test_depolarizing_scale_invariance_and_sensitivity():
    dt, p = 100e-9, 0.01
    base = _sample_with_seed(DepolarizingFactory(tg=DEFAULT_TG).construct, dt, p)
    scaled = _sample_with_seed(
        DepolarizingFactory(tg=SCALE_FACTOR * DEFAULT_TG).construct,
        SCALE_FACTOR * dt,
        p,
    )
    changed = _sample_with_seed(DepolarizingFactory(tg=CUSTOM_TG).construct, dt, p)

    np.testing.assert_allclose(scaled, base, rtol=1e-12, atol=1e-12)
    assert not np.allclose(changed, base, rtol=1e-6, atol=1e-6)


def test_relaxation_scale_invariance_and_tg_cancellation():
    dt, t1, t2 = 100e-9, 100e-6, 80e-6
    base = _sample_with_seed(RelaxationFactory(tg=DEFAULT_TG).construct, dt, t1, t2)
    scaled = _sample_with_seed(
        RelaxationFactory(tg=SCALE_FACTOR * DEFAULT_TG).construct,
        SCALE_FACTOR * dt,
        SCALE_FACTOR * t1,
        SCALE_FACTOR * t2,
    )
    changed = _sample_with_seed(RelaxationFactory(tg=CUSTOM_TG).construct, dt, t1, t2)

    np.testing.assert_allclose(scaled, base, rtol=1e-12, atol=1e-12)
    # In RelaxationFactory, tg cancels analytically in (Dt/tg)*(tg/T1) and (Dt/tg)*(tg/T2).
    np.testing.assert_allclose(changed, base, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "factory_cls,base_prefix",
    (
        (SingleQubitGateFactory, (np.pi / 3, np.pi / 5, 0.001)),
        (XFactory, (np.pi / 4, 0.001)),
        (SXFactory, (np.pi / 4, 0.001)),
    ),
)
def test_single_qubit_scale_invariance_and_sensitivity(factory_cls, base_prefix, integrator):
    t1, t2 = 100e-6, 80e-6
    base = _sample_with_seed(
        factory_cls(integrator, tg=DEFAULT_TG).construct, *base_prefix, t1, t2
    )
    scaled = _sample_with_seed(
        factory_cls(integrator, tg=SCALE_FACTOR * DEFAULT_TG).construct,
        *base_prefix,
        SCALE_FACTOR * t1,
        SCALE_FACTOR * t2,
    )
    changed = _sample_with_seed(
        factory_cls(integrator, tg=CUSTOM_TG).construct, *base_prefix, t1, t2
    )

    np.testing.assert_allclose(scaled, base, rtol=1e-12, atol=1e-12)
    assert not np.allclose(changed, base, rtol=1e-6, atol=1e-6)


def test_cr_scale_invariance_and_sensitivity(integrator):
    theta, phi, t_cr, p_cr = np.pi / 4, np.pi / 6, 120e-9, 0.01
    t1_ctr, t2_ctr, t1_trg, t2_trg = 100e-6, 80e-6, 120e-6, 90e-6

    base = _sample_with_seed(
        CRFactory(integrator, tg=DEFAULT_TG).construct,
        theta, phi, t_cr, p_cr, t1_ctr, t2_ctr, t1_trg, t2_trg,
    )
    scaled = _sample_with_seed(
        CRFactory(integrator, tg=SCALE_FACTOR * DEFAULT_TG).construct,
        theta, phi,
        SCALE_FACTOR * t_cr, p_cr,
        SCALE_FACTOR * t1_ctr, SCALE_FACTOR * t2_ctr,
        SCALE_FACTOR * t1_trg, SCALE_FACTOR * t2_trg,
    )
    changed_const = _sample_with_seed(
        CRFactory(integrator, tg=CUSTOM_TG).construct,
        theta, phi, t_cr, p_cr, t1_ctr, t2_ctr, t1_trg, t2_trg,
    )

    np.testing.assert_allclose(scaled, base, rtol=1e-12, atol=1e-12)
    # With constant_pulse, CR integrals scale linearly with a = t_cr / tg so tg cancels.
    np.testing.assert_allclose(changed_const, base, rtol=1e-12, atol=1e-12)

    gaussian_integrator = Integrator(gaussian_pulse)
    gauss_base = _sample_with_seed(
        CRFactory(gaussian_integrator, tg=DEFAULT_TG).construct,
        theta, phi, t_cr, p_cr, t1_ctr, t2_ctr, t1_trg, t2_trg,
    )
    gauss_scaled = _sample_with_seed(
        CRFactory(gaussian_integrator, tg=SCALE_FACTOR * DEFAULT_TG).construct,
        theta, phi,
        SCALE_FACTOR * t_cr, p_cr,
        SCALE_FACTOR * t1_ctr, SCALE_FACTOR * t2_ctr,
        SCALE_FACTOR * t1_trg, SCALE_FACTOR * t2_trg,
    )
    gauss_changed = _sample_with_seed(
        CRFactory(gaussian_integrator, tg=CUSTOM_TG).construct,
        theta, phi, t_cr, p_cr, t1_ctr, t2_ctr, t1_trg, t2_trg,
    )

    np.testing.assert_allclose(gauss_scaled, gauss_base, rtol=1e-12, atol=1e-12)
    assert not np.allclose(gauss_changed, gauss_base, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "factory_cls",
    (CNOTFactory, CNOTInvFactory, ECRFactory, ECRInvFactory),
)
def test_two_qubit_composite_scale_invariance_and_sensitivity(factory_cls, integrator):
    phi_ctr, phi_trg = 0.2, 0.3
    t_two_qubit = 300e-9
    p_two_qubit, p_single_ctr, p_single_trg = 0.02, 0.001, 0.001
    t1_ctr, t2_ctr, t1_trg, t2_trg = 100e-6, 80e-6, 120e-6, 90e-6

    base = _sample_with_seed(
        factory_cls(integrator, tg=DEFAULT_TG).construct,
        phi_ctr, phi_trg, t_two_qubit, p_two_qubit, p_single_ctr, p_single_trg,
        t1_ctr, t2_ctr, t1_trg, t2_trg,
    )
    scaled = _sample_with_seed(
        factory_cls(integrator, tg=SCALE_FACTOR * DEFAULT_TG).construct,
        phi_ctr, phi_trg, SCALE_FACTOR * t_two_qubit, p_two_qubit, p_single_ctr, p_single_trg,
        SCALE_FACTOR * t1_ctr, SCALE_FACTOR * t2_ctr,
        SCALE_FACTOR * t1_trg, SCALE_FACTOR * t2_trg,
    )
    changed = _sample_with_seed(
        factory_cls(integrator, tg=CUSTOM_TG).construct,
        phi_ctr, phi_trg, t_two_qubit, p_two_qubit, p_single_ctr, p_single_trg,
        t1_ctr, t2_ctr, t1_trg, t2_trg,
    )

    np.testing.assert_allclose(scaled, base, rtol=1e-12, atol=1e-12)
    assert not np.allclose(changed, base, rtol=1e-6, atol=1e-6)


def test_cnot_supports_shorter_non_ibm_gate_time(integrator):
    args = (0.2, 0.3, 40e-9, 0.02, 0.001, 0.001, 100e-6, 80e-6, 120e-6, 90e-6)

    short_tg_factory = CNOTFactory(integrator, tg=10e-9)
    result = _sample_with_seed(short_tg_factory.construct, *args)
    assert result.shape == (4, 4)
    assert np.all(np.isfinite(result))

    default_factory = CNOTFactory(integrator)
    with pytest.raises(AssertionError, match="Expected t_cr to be > 0"):
        default_factory.construct(*args)


@pytest.mark.parametrize("factory_cls", ALL_FACTORIES)
def test_pickle_roundtrip_preserves_custom_tg(factory_cls, integrator):
    factory = _make_factory(factory_cls, integrator, tg=CUSTOM_TG)
    restored = pickle.loads(pickle.dumps(factory))

    assert type(restored.tg) is float
    assert restored.tg == CUSTOM_TG
    for path in COMPOSITE_SUBFACTORY_PATHS.get(factory_cls, ()):
        subfactory = _get_nested_attr(restored, path)
        assert type(subfactory.tg) is float
        assert subfactory.tg == CUSTOM_TG


def test_cr_post_construction_negative_tg_mutation_raises_assertion_error(integrator):
    factory = CRFactory(integrator, tg=CUSTOM_TG)
    factory.tg = -1e-9

    with pytest.raises(AssertionError, match="Expected tg to be > 0"):
        factory.construct(np.pi / 4, np.pi / 6, 120e-9, 0.01, 100e-6, 80e-6, 120e-6, 90e-6)
