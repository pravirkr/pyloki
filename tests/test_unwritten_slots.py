"""Kernels that build their output with ``np.empty`` write every slot of it.

An unwritten slot in an ``np.empty`` output holds whatever was in memory, so a test
that compares two calls sees it only when the memory happens to differ (#41, #43).
This module fixes the content: each kernel's Python source runs with its module's
``np.empty`` replaced by one that fills float arrays with NaN, signed integers with
the dtype's minimum and unsigned with its maximum, and the result must equal a
control run with the real ``numpy``. Both runs do the same arithmetic on the same
inputs and differ only in unwritten memory, so a failure means an unwritten slot, not a
numerical difference. Only allocations in the kernel's own source are poisoned: its
callees run compiled, with the real ``numpy``, so a case speaks for that kernel's slots
and nothing else.

Covered here: the kernels that assemble their output field by field (the shape of #41
and #43), the circular resolvers (their rows are filled per leaf class), and the FFA
plan, ``circ_taylor_branch_batch`` (#41) and the branching-pattern generators.
``pruning_iteration_batched`` needs a live pruning state
and is not run; by reading, it writes every column of its width-(n+2) backtrack row
(0, 1..n and n+1).
"""

from __future__ import annotations

import types

import numpy as np
import pytest
from numba import typed

from pyloki import ffa, kepler
from pyloki.config import ParamLimits, PulsarSearchConfig
from pyloki.core import chebyshev, circular, common, fold, taylor
from pyloki.simulation import modulate
from pyloki.utils import np_utils, psr_utils, transforms

# ----------------------------------------------------------------- the check


def poisoned_numpy() -> types.ModuleType:
    """Return a ``numpy`` shim whose ``empty``/``empty_like`` fill with sentinels."""
    shim = types.ModuleType("numpy_poisoned")
    shim.__dict__.update(np.__dict__)

    def fill_for(dt: np.dtype):
        if dt.kind in "fc":
            return np.nan
        if dt.kind == "i":
            return np.iinfo(dt).min
        if dt.kind == "u":
            return np.iinfo(dt).max
        return None

    def empty(shape, dtype=float, order="C", **kwargs):  # noqa: ARG001
        dt = np.dtype(dtype)
        fill = fill_for(dt)
        return (
            np.empty(shape, dtype=dt)
            if fill is None
            else np.full(shape, fill, dtype=dt)
        )

    def empty_like(prototype, dtype=None, **kwargs):
        dt = np.dtype(dtype) if dtype is not None else np.asarray(prototype).dtype
        fill = fill_for(dt)
        return (
            np.empty_like(prototype, dtype=dt)
            if fill is None
            else np.full_like(prototype, fill, dtype=dt)
        )

    shim.empty = empty
    shim.empty_like = empty_like
    return shim


def _copies(args: tuple) -> tuple:
    return tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)


def _assert_same(control, poisoned) -> None:
    if isinstance(control, np.ndarray):
        np.testing.assert_array_equal(poisoned, control)
    elif isinstance(control, dict):
        assert poisoned.keys() == control.keys()
        for key, value in control.items():
            _assert_same(value, poisoned[key])
    elif isinstance(control, (tuple, list)):
        assert len(poisoned) == len(control)
        for c, p in zip(control, poisoned, strict=True):
            _assert_same(c, p)
    else:
        assert poisoned == control


def check(monkeypatch, module, func, *args, **kwargs):
    """Run ``func`` (a kernel ``py_func`` or plain function) both ways and compare.

    Returns the control result, for checks that the case did real work.
    """
    control = func(*_copies(args), **kwargs)
    monkeypatch.setattr(module, "np", poisoned_numpy())
    poisoned = func(*_copies(args), **kwargs)
    monkeypatch.undo()
    _assert_same(control, poisoned)
    return control


# ----------------------------------------------------------------- fixtures

F0 = 100.0
T_INIT = 10.0
AMP, OMEGA, PHASE = 3e4, 2 * np.pi / 400.0, 0.7
STRATEGIES = ("aggressive", "quadrature", "conservative")


def _orbit_state(t: float) -> np.ndarray:
    """[d5..d0] at t of x(t) = AMP sin(OMEGA (t - T_INIT) + PHASE)."""
    a, w, arg = AMP, OMEGA, OMEGA * (t - T_INIT) + PHASE
    return np.array(
        [
            a * w**5 * np.cos(arg),
            a * w**4 * np.sin(arg),
            -a * w**3 * np.cos(arg),
            -a * w**2 * np.sin(arg),
            a * w * np.cos(arg),
            a * np.sin(arg),
        ],
    )


def _leaf(state: np.ndarray, steps: np.ndarray) -> np.ndarray:
    leaf = np.zeros((1, 7, 2))
    leaf[0, :6, 0] = state
    leaf[0, :6, 1] = steps
    leaf[0, -1, 0] = F0
    return leaf


def _circular_leaves() -> np.ndarray:
    """One leaf of each class the circular resolvers distinguish."""
    orbit = _orbit_state(T_INIT)
    snap = _leaf(orbit, np.abs(orbit) * 1e-3 + 1e-12)
    hole_state = orbit.copy()
    hole_state[1] = hole_state[3] = 0.0
    hole = _leaf(hole_state, np.abs(orbit) * 1e-3 + np.array([0, 1, 0, 1, 0, 0]))
    taylor = _leaf(
        np.array([0.0, 0.0, 0.0, 5.0, 2e3, 0.0]),
        np.array([1.0, 1.0, 1.0, 0.01, 10.0, 0.0]),
    )
    return np.concatenate([snap, hole, taylor])


def _taylor_full(n_params: int = 4, n: int = 3) -> np.ndarray:
    """(n, n_params, 2) Taylor leaves with values and positive errors."""
    rng = np.random.default_rng(7)
    out = np.zeros((n, n_params, 2))
    out[..., 0] = rng.normal(size=(n, n_params)) * 10.0 ** -np.arange(n_params)[::-1]
    out[..., 1] = np.abs(rng.normal(size=(n, n_params))) * 1e-3 + 1e-9
    return out


CIRC_LIMITS = np.array([[-20.0, 20.0], [99.0, 101.0]])
CIRC_COUNTS = np.array([16, 64])
NBINS = 64


# ----------------------------------------------------------------- utils/transforms


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_shift_taylor_full(monkeypatch, strategy: str) -> None:
    check(
        monkeypatch,
        transforms,
        transforms.shift_taylor_full.py_func,
        _taylor_full(),
        12.5,
        strategy,
    )


def test_taylor_to_circular_full(monkeypatch) -> None:
    orbit = _orbit_state(T_INIT)
    sets = np.zeros((2, 4, 2))
    sets[:, :, 0] = orbit[1:5]  # snap, jerk, accel, vel of a real orbit
    sets[:, :, 1] = np.abs(orbit[1:5]) * 1e-3 + 1e-12
    check(monkeypatch, transforms, transforms.taylor_to_circular_full.py_func, sets)


@pytest.mark.parametrize("in_hole", [False, True])
def test_shift_taylor_circular_params(monkeypatch, in_hole: bool) -> None:
    state = _orbit_state(T_INIT)
    if in_hole:
        state[1] = state[3] = 0.0
    check(
        monkeypatch,
        transforms,
        transforms.shift_taylor_circular_params.py_func,
        np.stack([state, state * 1.01]),
        20.0,
        in_hole,
    )


@pytest.mark.parametrize(
    "strategy", ["aggressive", "quadrature"]
)  # conservative is NotImplemented there
def test_shift_taylor_circular_errors(monkeypatch, strategy: str) -> None:
    errors = np.abs(_orbit_state(T_INIT)) * 1e-3 + 1e-12
    check(
        monkeypatch,
        transforms,
        transforms.shift_taylor_circular_errors.py_func,
        np.stack([errors, errors * 2]),
        20.0,
        300.0,
        strategy,
    )


def test_taylor_to_cheby_full(monkeypatch) -> None:
    check(
        monkeypatch,
        transforms,
        transforms.taylor_to_cheby_full.py_func,
        _taylor_full(),
        5.0,
    )


def test_cheby_to_taylor_full(monkeypatch) -> None:
    alpha = transforms.taylor_to_cheby_full(_taylor_full(), 5.0)
    check(monkeypatch, transforms, transforms.cheby_to_taylor_full.py_func, alpha, 5.0)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_shift_cheby_full(monkeypatch, strategy: str) -> None:
    alpha = transforms.taylor_to_cheby_full(_taylor_full(), 5.0)
    check(
        monkeypatch,
        transforms,
        transforms.shift_cheby_full.py_func,
        alpha,
        (30.0, 8.0),
        (20.0, 5.0),
        strategy,
    )


# ----------------------------------------------------------------- utils/psr_utils


@pytest.mark.parametrize("use_cheby", [True, False])
@pytest.mark.parametrize(
    "kernel", [psr_utils.poly_taylor_shift_d_vec, psr_utils.poly_taylor_shift_d_f_vec]
)
def test_poly_taylor_shift_factors(monkeypatch, kernel, use_cheby: bool) -> None:
    f_cur = np.array([99.5, 100.0, 100.5])
    dparam_old = np.tile(np.array([2e-4, 2.0, 0.05]), (3, 1))
    dparam_new = dparam_old / 3
    check(
        monkeypatch,
        psr_utils,
        kernel.py_func,
        dparam_old,
        dparam_new,
        40.0,
        NBINS,
        f_cur,
        0.0,
        use_cheby,
    )


# ---------------------------------------------------- core/common, np_utils, core/fold


def test_get_leaves_opt(monkeypatch) -> None:
    param_arr = typed.List(
        [np.array([-1.0, 0.0, 1.0]), np.array([99.0, 100.0]), np.array([0.0])]
    )
    check(
        monkeypatch,
        common,
        common.get_leaves_opt.py_func,
        param_arr,
        np.array([0.5, 0.25, 1.0]),
    )


def test_cartesian_prod_padded(monkeypatch) -> None:
    padded = np.zeros((2, 3, 4))
    padded[0, 0, :2] = [1.0, 2.0]
    padded[0, 1, :3] = [10.0, 20.0, 30.0]
    padded[0, 2, :1] = [100.0]
    padded[1, 0, :1] = [-1.0]
    padded[1, 1, :2] = [-10.0, -20.0]
    padded[1, 2, :4] = [-100.0, -200.0, -300.0, -400.0]
    counts = np.array([[2, 3, 1], [1, 2, 4]], dtype=np.int64)
    check(
        monkeypatch,
        np_utils,
        np_utils.cartesian_prod_padded.py_func,
        padded,
        counts,
        2,
        3,
    )


def test_brutefold_start_complex_opt(monkeypatch) -> None:
    rng = np.random.default_rng(3)
    nsegments, segment_len = 4, 256
    ts_e = rng.standard_normal(nsegments * segment_len).astype(np.float32)
    ts_v = np.ones_like(ts_e)
    check(
        monkeypatch,
        fold,
        fold.brutefold_start_complex_opt.py_func,
        ts_e,
        ts_v,
        np.array([99.0, 100.0, 101.0]),
        segment_len,
        16,
        1e-3,
        0.0,
    )


# ----------------------------------------------------------------- kepler, simulation


def test_poly_projection_matrix(monkeypatch) -> None:
    check(
        monkeypatch,
        kepler,
        kepler.poly_projection_matrix.py_func,
        np.linspace(-1.0, 1.0, 40),
        4,
    )


@pytest.mark.parametrize("n", [0, 3, 4, 9])
def test_to_derivatives_series(monkeypatch, n: int) -> None:
    orbit = modulate.CircularModulating(p_orb=5000.0, psi=0.7, x_orb=0.1)
    control = check(monkeypatch, modulate, orbit.to_derivatives_series, n)
    assert set(control) == {"coeffs"}  # its only output


# ------------------------------------- core/circular resolvers (filled per leaf class)


def test_circular_fixture_has_one_leaf_per_class() -> None:
    """The resolver cases are not vacuous: the batch holds one leaf of each class."""
    snap, crackle, taylor = circular.get_circ_taylor_mask(_circular_leaves(), 2.0)
    assert (snap.tolist(), crackle.tolist(), taylor.tolist()) == ([0], [1], [2])


@pytest.mark.parametrize(
    "kernel",
    [circular.circ_taylor_resolve_batch, circular.circ_taylor_fixed_resolve_batch],
)
def test_circular_resolvers(monkeypatch, kernel) -> None:
    check(
        monkeypatch,
        circular,
        kernel.py_func,
        _circular_leaves(),
        (30.0037, 1.0),
        (18.0, 1.0),
        (T_INIT, 1.0),
        CIRC_COUNTS,
        CIRC_LIMITS,
        NBINS,
        2.0,
    )


def test_circular_ascend_resolver(monkeypatch) -> None:
    coords = np.array([[12.0, 1.0], [20.0, 1.0], [30.0037, 1.0]])
    check(
        monkeypatch,
        circular,
        circular.circ_taylor_ascend_resolve_batch.py_func,
        _circular_leaves(),
        coords,
        (18.0, 1.0),
        (T_INIT, 1.0),
        CIRC_COUNTS,
        CIRC_LIMITS,
        NBINS,
        2.0,
    )


# --------------------------------------- ffa.FFAPlan (attributes filled in configure)


def test_ffa_plan_configure(monkeypatch) -> None:
    nsamps, dt = 2**18, 1e-4
    limits = ParamLimits.from_upper(
        (99.0, 101.0), [0.0, 5.0], (-20.0, 20.0), nsamps * dt
    )
    cfg = PulsarSearchConfig(
        nsamps=nsamps,
        tsamp=dt,
        nbins=32,
        eta=1.0,
        param_limits=limits.limits,
        bseg_brute=2**10,
        bseg_ffa=2**14,
        prune_poly_order=3,
    )

    def plan_state(cfg: PulsarSearchConfig) -> tuple[dict, list]:
        # The array attributes, and the per-level parameter grids (lists of arrays).
        plan = ffa.FFAPlan(cfg)
        arrays = {k: v for k, v in vars(plan).items() if isinstance(v, np.ndarray)}
        return arrays, plan.params

    arrays, params = check(monkeypatch, ffa, plan_state, cfg)
    assert arrays, "the plan holds arrays"
    assert len(params) > 0


# ----------------------------------------------------------------- branching


def _branch_input(*, expand_crackle: bool) -> np.ndarray:
    """Circular leaves whose steps are set so that some axes branch.

    With ``expand_crackle`` the hole leaf's crackle needs branching (the expansion
    path); without it there is no hole leaf and the kernel takes its early return.
    """
    leaves = _circular_leaves() if expand_crackle else _circular_leaves()[[0, 2]]
    factors = [3.3, 2.1, 2.4, 0.5, 2.2] if expand_crackle else [0.5, 0.5, 2.4, 0.5, 2.2]
    dnew = psr_utils.poly_taylor_step_d_vec(
        5, 12.0, NBINS, 1.0, leaves[:, -1, 0], t_ref=0.0
    )
    leaves[:, :5, 1] = dnew * np.array(factors)
    if expand_crackle:
        leaves[1, 2, 1] = abs(leaves[1, 2, 0]) / 10
    return leaves


@pytest.mark.parametrize("expand_crackle", [False, True])
def test_circ_taylor_branch_batch(monkeypatch, expand_crackle: bool) -> None:
    leaves = _branch_input(expand_crackle=expand_crackle)
    out, _ = check(
        monkeypatch,
        circular,
        circular.circ_taylor_branch_batch.py_func,
        leaves,
        (20.0, 12.0),
        NBINS,
        1.0,
        5,
        64,
        2.0,
    )
    assert len(out) > len(leaves)  # something branched, so the path did real work


_PARAM_ARR_3 = typed.List([np.array([0.0]), np.array([0.0]), np.array([100.0])])
_PARAM_ARR_5 = typed.List([np.array([0.0])] * 4 + [np.array([100.0])])
BP_GENERATORS = {
    "taylor": (
        taylor,
        taylor.generate_bp_poly_taylor,
        _PARAM_ARR_3,
        np.array([2e-4, 2.0, 0.05]),
        {"use_cheby_coarsening": False},
    ),
    "chebyshev": (
        chebyshev,
        chebyshev.generate_bp_poly_chebyshev,
        _PARAM_ARR_3,
        np.array([2e-4, 2.0, 0.05]),
        {},
    ),
    "circular": (
        circular,
        circular.generate_bp_circ_taylor,
        _PARAM_ARR_5,
        np.array([1e-9, 1e-6, 2e-4, 2.0, 0.05]),
        {},
    ),
}


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("moving", [True, False])
@pytest.mark.parametrize("name", sorted(BP_GENERATORS))
def test_branching_pattern_generators(
    monkeypatch, name: str, moving: bool, strategy: str
) -> None:
    module, kernel, param_arr, dparams, kwargs = BP_GENERATORS[name]
    pattern = check(
        monkeypatch,
        module,
        kernel.py_func,
        param_arr,
        dparams,
        10.0,  # tseg_ffa
        16,  # nsegments
        NBINS,
        1.0,  # eta
        8,  # ref_seg
        use_moving_grid=moving,
        tiling_strategy=strategy,
        **kwargs,
    )
    assert np.isfinite(pattern).all()


# -------------------------------------------------------------- PR #61 kernels


def test_pr61_svd_kepler_and_epicyclic_unwritten_slots(monkeypatch) -> None:
    from pyloki.core import epicyclic, svd_kepler  # noqa: PLC0415

    # svd_branch_batch
    parents = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float64)
    trans = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]], dtype=np.float64)
    novs = np.array([[0.0, 0.0, 0.0], [0.2, -0.1, 0.3]], dtype=np.float64)
    delta = np.array([0.25, 0.25, 0.25], dtype=np.float64)
    groups = np.array([0, 1], dtype=np.int64)
    check(
        monkeypatch,
        svd_kepler,
        svd_kepler.svd_branch_batch.py_func,
        parents,
        trans,
        novs,
        delta,
        groups,
    )

    # svd_resolve_batch
    t_axis = np.linspace(0.0, 100.0, 8, dtype=np.float64)
    v_phase = np.ones((2, 8), dtype=np.float64) * 0.1
    v_vel = np.ones((2, 8), dtype=np.float64) * 100.0
    v_acc = np.ones((2, 8), dtype=np.float64) * 1.0
    check(
        monkeypatch,
        svd_kepler,
        svd_kepler.svd_resolve_batch.py_func,
        parents,
        np.array([100.0, 150.0], dtype=np.float64),
        0.0,
        50.0,
        t_axis,
        v_phase,
        v_vel,
        v_acc,
        1e-3,
        32,
    )

    # epicyclic_min_residual_batch
    z_batch = np.ones((3, 6), dtype=np.float64)
    projectors = np.broadcast_to(np.eye(6, dtype=np.float64), (4, 6, 6)).copy()
    check(
        monkeypatch,
        epicyclic,
        epicyclic.epicyclic_min_residual_batch.py_func,
        z_batch,
        projectors,
    )


def test_pr61_scoring_and_orbit_fit_unwritten_slots(monkeypatch) -> None:
    from pyloki import orbit_fit  # noqa: PLC0415
    from pyloki.detection import scoring  # noqa: PLC0415
    from pyloki.io import preprocess_kernels as pk  # noqa: PLC0415

    # boxcar_snr_glrt_1d & markov_hmm_posterior_on
    ts_e = np.linspace(-1.0, 2.0, 16, dtype=np.float32)
    ts_v = np.ones(16, dtype=np.float32)
    widths = np.array([1, 2, 4], dtype=np.int64)
    check(monkeypatch, scoring, scoring.boxcar_snr_glrt_1d.py_func, ts_e, ts_v, widths)
    check(
        monkeypatch,
        scoring,
        scoring.markov_hmm_posterior_on.py_func,
        np.linspace(-1.0, 3.0, 16, dtype=np.float64),
        1.5,
        0.1,
        0.05,
    )

    # resolve_keplerian_trajectory
    check(
        monkeypatch,
        orbit_fit,
        orbit_fit.resolve_keplerian_trajectory.py_func,
        np.linspace(0.0, 600.0, 6, dtype=np.float64),
        100.0,
        3000.0,
        1.0,
        0.1,
        0.5,
        0.3,
        np.linspace(-20.0, 20.0, 9, dtype=np.float64),
        np.linspace(99.5, 100.5, 9, dtype=np.float64),
        32,
    )

    # preprocess_kernels.interpolate_blocks
    check(
        monkeypatch,
        pk,
        pk.interpolate_blocks.py_func,
        12,
        4,
        np.array([1.0, 2.0, 3.0], dtype=np.float64),
    )

    # cir_physical_branch_batch
    leaf = np.zeros((1, 6, 2), dtype=np.float64)
    leaf[0, 0, :] = [2.0 * np.pi / 3600.0, 2.0e-4]
    leaf[0, 1, :] = [100.0, 5.0e-3]
    leaf[0, 2, :] = [0.6, 0.05]
    leaf[0, 3, :] = [0.8, 0.05]
    check(
        monkeypatch,
        circular,
        circular.cir_physical_branch_batch.py_func,
        leaf,
        (0.0, 5400.0),
        (0.0, 1800.0),
        64,
        1.0,
    )
