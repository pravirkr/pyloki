"""Integration tests for the pruning pipeline, `pyloki.prune`.

- `prune_dyp_tree` runs a pruning pass to completion and writes it to its result
  file. The pass returns a dict of int counts and float scores out of a numba kernel;
  a heterogeneous ``LiteralStrKey`` dict cannot be boxed back to Python and crashes
  the process with SIGSEGV, which cannot be caught in-process. So the path is guarded
  by running it: if the boxing regresses, this module crashes its worker.
- `Pruning.execute` works without the optional ``task_id``.
- A mid-run ascend keeps the profile phase of the resolve kernels, for every basis, so
  segments added after it stay aligned.
- With ``n_workers > 1``, `prune_dyp_tree` merges exactly the temporary files its own
  workers wrote, and leaves another search's temporaries in a shared ``outdir`` alone.
  The merge itself is tested on synthetic files in ``test_cands.py``.

All share one FFA run over eight segments, so the prune kernels compile once.
"""

from pathlib import Path

import h5py
import numpy as np
import pytest

from pyloki.config import ParamLimits, PulsarSearchConfig
from pyloki.ffa import DynamicProgramming
from pyloki.io.cands import PruneResultWriter
from pyloki.io.timeseries import TimeSeries
from pyloki.prune import Pruning, prune_dyp_tree, sliding_arc_windows
from pyloki.simulation.pulse import PulseSignalConfig
from pyloki.utils.np_utils import determine_ref_segs_pareto

# Seeds the simulated noise, so the survivors asserted on below are reproducible.
SEED = 42
MAX_SUGG = 2**12


@pytest.fixture(scope="module")
def search() -> DynamicProgramming:
    nsamps, dt, period, nbins = 2**14, 64e-6, 0.007, 32
    freq = 1.0 / period
    cfg = PulseSignalConfig(
        period=period,
        dt=dt,
        nsamps=nsamps,
        snr=15.0,
        ducy=0.1,
        mod_kwargs={"acc": 500.0, "jerk": 6.0},
        seed=SEED,
    )
    tim_data = cfg.generate(shape="gaussian")
    limits = ParamLimits.from_upper(
        (freq - 1, freq + 1), [6.0, 500.0], (-8.0, 8.0), nsamps * dt
    )
    search_cfg = PulsarSearchConfig(
        nsamps=nsamps,
        tsamp=dt,
        nbins=nbins,
        eta=1,
        param_limits=limits.limits,
        bseg_brute=nsamps // 64,
        bseg_ffa=nsamps // 8,
        prune_poly_order=3,
        ducy_max=0.5,
        wtsp=1.2,
        use_fourier=True,
        tiling_strategy="aggressive",
        branch_max=16,
    )
    dyp = DynamicProgramming(tim_data, search_cfg)
    dyp.initialize()
    dyp.execute()
    # Two parallel runs must leave a segment free for another search's stray file.
    assert dyp.nsegments == 8
    return dyp


def _thresholds(dyp: DynamicProgramming) -> np.ndarray:
    ref_seg = dyp.nsegments // 2
    branching_pattern = dyp.cfg.generate_branching_pattern(
        kind="poly_taylor_moving", ref_seg=ref_seg
    )
    return np.linspace(1.5, 6.0, len(branching_pattern))


def test_prune_dyp_tree_writes_its_run(search, tmp_path) -> None:
    dyp = search
    ref_seg = dyp.nsegments // 2  # n_runs=1 anchors on the centre segment
    thresholds = _thresholds(dyp)
    result_file = prune_dyp_tree(
        dyp,
        thresholds,
        n_runs=1,
        max_sugg=MAX_SUGG,
        outdir=tmp_path,
        file_prefix="smoke",
        poly_basis="taylor",
        n_workers=1,
        use_moving_grid=True,
    )
    with h5py.File(result_file, "r") as h5:
        assert h5.attrs["nsegments"] == dyp.nsegments
        assert h5.attrs["max_sugg"] == MAX_SUGG
        assert list(h5["runs"]) == [f"{ref_seg:03d}_00"]
        run = h5["runs"][f"{ref_seg:03d}_00"]
        level_stats = run["level_stats"][()]
        scores = run["scores"][()]
        param_sets = run["param_sets"][()]
    # One stats row per segment, and every segment is visited exactly once.
    assert len(level_stats) == dyp.nsegments
    assert sorted(level_stats["seg_idx"]) == list(range(dyp.nsegments))
    # Level k is cut at thresholds[k - 1] (level 0 is the seed), and leaves survive
    # every cut.
    by_level = np.sort(level_stats, order="level")
    np.testing.assert_allclose(by_level["threshold"][1:], thresholds, rtol=1e-6)
    assert np.all(by_level["n_leaves_surv"] > 0)
    # The injected signal survives. The final ascend re-scores every survivor, so a
    # written score may fall below the last cut; the best one clears it.
    assert len(scores) == len(param_sets) > 0
    assert np.all(np.isfinite(scores))
    assert scores.max() >= thresholds[-1]


def test_pruning_execute_without_task_id(search, tmp_path) -> None:
    """`task_id` is optional; without one the run is named with task 0."""
    dyp = search
    ref_seg = dyp.nsegments // 2
    Pruning(dyp, _thresholds(dyp), max_sugg=MAX_SUGG).execute(ref_seg, outdir=tmp_path)
    assert (tmp_path / f"tmp_{ref_seg:03d}_00_results.h5").exists()


@pytest.mark.parametrize("poly_basis", ["taylor", "chebyshev"])
@pytest.mark.parametrize("ref_seg", [0, 4])
@pytest.mark.parametrize("use_moving_grid", [True, False])
def test_mid_run_ascend_keeps_later_segments_aligned(
    search, poly_basis: str, ref_seg: int, use_moving_grid: bool, tmp_path
) -> None:
    """The accumulated score after a mid-run ascend matches a full refold."""
    dyp = search
    log_file = tmp_path / "log.txt"
    log_file.touch()
    prn = Pruning(
        dyp,
        _thresholds(dyp),
        max_sugg=MAX_SUGG,
        poly_basis=poly_basis,
        use_moving_grid=use_moving_grid,
    )
    prn.initialize(ref_seg, log_file)
    for level in range(1, dyp.nsegments):
        prn.execute_iter(log_file)
        if level == dyp.nsegments // 2:
            prn._do_ascend()  # noqa: SLF001
    accumulated = prn.world_tree.score_max
    prn._do_ascend()  # noqa: SLF001
    assert accumulated > 0.9 * prn.world_tree.score_max


def test_parallel_prune_merges_only_its_own_runs(search, tmp_path) -> None:
    dyp = search
    want = determine_ref_segs_pareto(dyp.nsegments, 2)
    stray_seg = next(s for s in range(dyp.nsegments) if s not in want)

    # A temporary result another search left in the same directory.
    stray_h5 = tmp_path / f"tmp_{stray_seg:03d}_07_results.h5"
    stray_log = tmp_path / f"tmp_{stray_seg:03d}_07_log.txt"
    with PruneResultWriter(stray_h5) as writer:
        writer.runs_group.create_group(f"{stray_seg:03d}_07")
    stray_log.write_text("another search\n")

    result = prune_dyp_tree(
        dyp,
        _thresholds(dyp),
        n_runs=2,
        max_sugg=MAX_SUGG,
        outdir=tmp_path,
        file_prefix="mine",
        poly_basis="taylor",
        n_workers=2,
    )

    with h5py.File(result, "r") as h:
        segs = sorted(int(name.split("_")[0]) for name in h["runs"])
    assert segs == sorted(want)  # exactly its own passes, and not the stray one
    assert stray_h5.exists()  # and the other search's files are left alone
    assert stray_log.exists()
    assert not list(tmp_path.glob("tmp_mine_*"))  # its own temporaries are cleaned up


def test_prune_dyp_tree_rejects_empty_or_invalid_without_creating_outputs(
    search, tmp_path
) -> None:
    dyp = search
    thresholds = _thresholds(dyp)
    outdir = tmp_path / "should_not_exist"
    with pytest.raises(ValueError, match="ref_segs must not be empty"):
        prune_dyp_tree(dyp, thresholds, ref_segs=[], outdir=outdir)
    with pytest.raises(ValueError, match="n_runs must be between"):
        prune_dyp_tree(dyp, thresholds, n_runs=0, outdir=outdir)
    assert not outdir.exists()


def test_sliding_arc_windows() -> None:
    wins = sliding_arc_windows(16, 8, stride=4)
    assert wins == [(0, 8), (4, 12), (8, 16)]
    assert sliding_arc_windows(16, 16) == [(0, 16)]
    with pytest.raises(ValueError, match="arc_len"):
        sliding_arc_windows(8, 12)


def test_prune_dyp_tree_stop_snr_early_stop(search, tmp_path) -> None:
    dyp = search
    thresholds = _thresholds(dyp)
    res_file = prune_dyp_tree(
        dyp,
        thresholds,
        ref_segs=[0, 1, 2, 3],
        outdir=tmp_path,
        file_prefix="early",
        n_workers=1,
        stop_snr=0.0,
    )
    with h5py.File(res_file, "r") as h:
        assert len(h["runs"]) == 1


def test_trace_ep_hypothesis_and_resolve_stability(search: DynamicProgramming) -> None:
    from pyloki.prune import trace_ep_hypothesis, verify_resolve_stability  # noqa: PLC0415

    dyp = search
    freq = 1.0 / 0.007
    param_vec = np.array([6.0, 500.0, freq], dtype=np.float64)
    ref_seg = dyp.nsegments // 2

    trace = trace_ep_hypothesis(dyp, param_vec, ref_seg=ref_seg, poly_basis="taylor")
    assert trace.levels.size == dyp.nsegments
    assert trace.scores.size == dyp.nsegments
    assert np.all(np.isfinite(trace.scores))
    # Final accumulated S/N across all 8 segments should exceed the single-segment seed
    assert float(trace.scores[-1]) > float(trace.scores[0])

    report = verify_resolve_stability(
        dyp,
        param_vec,
        ref_seg=ref_seg,
        poly_basis="taylor",
        max_grid_step_tol=1,
        max_phase_tol=1.0,
    )
    assert report.is_stable
    assert report.max_param_idx_diff <= 1
    assert report.max_phase_shift_diff <= 1.0


@pytest.mark.parametrize("poly_basis", ["taylor", "chebyshev"])
@pytest.mark.parametrize("use_moving_grid", [True, False])
def test_trace_ep_hypothesis_and_stability_bases_and_backtrack(
    search: DynamicProgramming,
    poly_basis: str,
    use_moving_grid: bool,
    tmp_path: Path,
) -> None:
    """Trace & stability checks on Taylor, Chebyshev, moving grid & Pruning."""
    from pyloki.prune import trace_ep_hypothesis, verify_resolve_stability  # noqa: PLC0415

    dyp = search
    freq = 1.0 / 0.007
    param_vec = np.array([6.0, 500.0, freq], dtype=np.float64)
    ref_seg = dyp.nsegments // 2

    trace = trace_ep_hypothesis(
        dyp,
        param_vec,
        ref_seg=ref_seg,
        poly_basis=poly_basis,
        use_moving_grid=use_moving_grid,
    )
    assert np.all(np.isfinite(trace.scores))
    assert float(trace.scores[-1]) > float(trace.scores[0])

    report = verify_resolve_stability(
        dyp,
        param_vec,
        ref_seg=ref_seg,
        poly_basis=poly_basis,
        use_moving_grid=use_moving_grid,
    )
    assert report.is_stable
    assert report.max_param_idx_diff <= 1
    assert report.max_phase_shift_diff <= 1.0

    # Also test verify_resolve_stability against a real Pruning run's backtracked path
    if poly_basis == "taylor" and use_moving_grid:
        prn = Pruning(
            dyp=dyp,
            threshold_scheme=_thresholds(dyp),
            poly_basis=poly_basis,
            use_moving_grid=use_moving_grid,
        )
        prn.execute(ref_seg=ref_seg, outdir=tmp_path)
        assert prn.world_tree.valid_size > 0
        best_idx = int(np.argmax(prn.world_tree.scores[: prn.world_tree.valid_size]))
        bt_report = verify_resolve_stability(
            dyp,
            param_vec,
            poly_basis=poly_basis,
            use_moving_grid=use_moving_grid,
            prn=prn,
            survivor_idx=best_idx,
            max_grid_step_tol=3,
            max_phase_tol=3.0,
        )
        assert bt_report.param_idx_diffs.size == dyp.nsegments


def test_trace_ep_hypothesis_circular_crackle() -> None:
    """trace_ep_hypothesis supports prune_poly_order=5 (circ-crackle)."""
    from pyloki.prune import trace_ep_hypothesis, verify_resolve_stability  # noqa: PLC0415

    rng = np.random.default_rng(5)
    n = 2**12
    ts = TimeSeries(rng.standard_normal(n), np.ones(n), 1e-3)
    cfg = PulsarSearchConfig(
        nsamps=n,
        tsamp=1e-3,
        nbins=16,
        eta=1.0,
        param_limits=np.array(
            [
                [-1e-4, 1e-4],
                [-1e-2, 1e-2],
                [-1.0, 1.0],
                [-50.0, 50.0],
                [19.9, 20.1],
            ],
        ),
        bseg_brute=2**9,
        bseg_ffa=2**10,
        prune_poly_order=5,
        p_orb_min=100.0,
    )
    dyp = DynamicProgramming(ts, cfg)
    dyp.initialize()
    dyp.execute(show_progress=False)
    param_vec = np.array([0.0, 0.0, 0.0, 0.0, 20.0], dtype=np.float64)
    trace = trace_ep_hypothesis(dyp, param_vec, ref_seg=0, poly_basis="taylor")
    assert trace.final_leaf.shape == (7, 2)
    assert np.all(np.isfinite(trace.scores))
    report = verify_resolve_stability(dyp, param_vec, ref_seg=0, poly_basis="taylor")
    assert report.is_stable


def test_prune_suggestion_single_level_fanout(search: DynamicProgramming) -> None:
    """prune_suggestion inspects all child branches and scores at a single level."""
    from pyloki.prune import prune_suggestion  # noqa: PLC0415

    dyp = search
    freq = 1.0 / 0.007
    param_vec = np.array([6.0, 500.0, freq], dtype=np.float64)
    rep = prune_suggestion(
        dyp,
        param_vec,
        level=2,
        ref_seg=dyp.nsegments // 2,
        poly_basis="taylor",
        threshold=1.0,
    )
    assert rep.level == 2
    assert rep.child_leaves.shape[0] >= 1
    assert rep.scores.shape[0] == rep.child_leaves.shape[0]
    assert rep.surviving_mask.shape == rep.scores.shape
    assert np.all(np.isfinite(rep.scores))
    assert float(np.max(rep.scores)) > 3.0


def test_mid_tree_non_destructive_checkpointing_eclipsing_pulsar(
    tmp_path: Path,
) -> None:
    """Mid-tree checkpointing captures partial-span eclipsing tracks cleanly."""
    from pyloki.simulation.pulse import PulseSignalConfig  # noqa: PLC0415

    sig = PulseSignalConfig(
        period=0.02,
        dt=5e-4,
        nsamps=2**14,
        snr=28.0,
        ducy=0.1,
        seed=13,
    )
    ts_full = sig.generate(shape="gaussian")
    # Simulate a 60% eclipse: signal present in first 40%, pure noise in last 60%
    rng = np.random.default_rng(14)
    n_on = int(0.4 * ts_full.nsamps)
    std_noise = float(np.sqrt(ts_full.ts_v[0]))
    e_eclipsed = ts_full.ts_e.copy()
    e_eclipsed[n_on:] = rng.normal(
        0.0,
        std_noise,
        size=ts_full.nsamps - n_on,
    ).astype(ts_full.ts_e.dtype)
    ts_ecl = TimeSeries(e_eclipsed, ts_full.ts_v.copy(), ts_full.dt)

    cfg = PulsarSearchConfig(
        nsamps=ts_ecl.nsamps,
        tsamp=ts_ecl.dt,
        nbins=32,
        eta=1.0,
        param_limits=np.array([[-5.0, 5.0], [49.8, 50.2]]),
        prune_poly_order=2,
        bseg_brute=2**10,
        bseg_ffa=2**11,
        use_fourier=False,
    )
    dyp = DynamicProgramming(ts_ecl, cfg)
    dyp.initialize()
    dyp.execute(show_progress=False)

    thresholds = np.full(dyp.nsegments - 1, 1.0, dtype=np.float32)
    prn = Pruning(
        dyp=dyp,
        threshold_scheme=thresholds,
        mid_tree_report_snr=5.0,
        mid_tree_min_level=1,
        mid_tree_max_keep=8,
    )
    prn.execute(
        ref_seg=0,
        outdir=tmp_path,
        log_file=tmp_path / "ecl.log",
        result_file=tmp_path / "ecl.h5",
    )
    assert prn.prune_level == dyp.nsegments - 1
    assert prn.world_tree.size > 0  # non-destructive: tree still has final survivors
    assert len(prn.mid_tree_checkpoints) >= 1
    peak_mid = max(float(cp.scores[0]) for cp in prn.mid_tree_checkpoints)
    final_max = float(prn.world_tree.score_max)
    # Mid-tree partial-span checkpoint captures higher S/N than full eclipsed span
    assert peak_mid > final_max
    for cp in prn.mid_tree_checkpoints:
        assert cp.t_end > cp.t_start
        assert cp.n_segments_integrated == cp.level + 1
        assert cp.leaves.shape[0] == cp.scores.shape[0]
