from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit

from pyloki.core import set_prune_load_func
from pyloki.dynamic import (
    PruneCircTaylorComplexDPFuncts,
    PruneCircTaylorDPFuncts,
    PrunePolyChebyshevComplexDPFuncts,
    PrunePolyChebyshevDPFuncts,
    PrunePolyTaylorComplexDPFuncts,
    PrunePolyTaylorDPFuncts,
)
from pyloki.io.cands import (
    PruneResultWriter,
    PruneStats,
    PruneStatsCollection,
    merge_prune_result_files,
)
from pyloki.utils.misc import (
    MP_CONTEXT,
    MultiprocessProgressTracker,
    PicklableStructRefWrapper,
    get_logger,
    get_worker_logger,
    mkdir_p,
    prune_track,
)
from pyloki.utils.np_utils import determine_ref_segs_pareto
from pyloki.utils.snail import MiddleOutScheme
from pyloki.utils.timing import Timer, nb_time_now

if TYPE_CHECKING:
    import logging
    from collections.abc import Callable
    from multiprocessing.managers import DictProxy
    from queue import Queue

    from pyloki.core.epicyclic import ValidatorConfig
    from pyloki.ffa import DynamicProgramming
    from pyloki.utils.world_tree import WorldTree, WorldTreeComplex

DP_FUNCS_TYPE = (
    PruneCircTaylorComplexDPFuncts
    | PruneCircTaylorDPFuncts
    | PrunePolyTaylorComplexDPFuncts
    | PrunePolyTaylorDPFuncts
    | PrunePolyChebyshevComplexDPFuncts
    | PrunePolyChebyshevDPFuncts
)

logger = get_logger(__name__)

"""
# Cache is disabled because there are random fails becasue of callable args
@njit(cache=False, fastmath=True)
def pruning_iteration(
    sugg: SuggestionStruct,
    fold_segment: np.ndarray,
    coord_init: tuple[float, float],
    coord_cur: tuple[float, float],
    coord_prev: tuple[float, float],
    coord_add: tuple[float, float],
    coord_valid: tuple[float, float],
    prune_funcs: DP_FUNCS_TYPE,
    threshold: float,
    load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    sugg_max: int = 2**17,
) -> tuple[
    SuggestionStruct,
    types.DictType[str, float],
    np.ndarray,
]:
    sugg_new = sugg.get_new(sugg_max)
    n_leaves = 0
    n_leaves_phy = 0
    score_min = np.inf
    score_max = -np.inf
    timers = np.zeros(7, dtype=np.float32)

    trans_matrix = prune_funcs.get_transform_matrix(coord_cur, coord_prev)
    validation_check = False
    if validation_check:
        validation_params = prune_funcs.get_validation_params(coord_valid)

    n_branches = sugg.valid_size
    # Preallocate backtrack array
    backtrack = np.empty(sugg.backtracks.shape[1], dtype=np.int32)

    for isuggest in range(n_branches):
        tmp = nb_time_now()
        leaves_arr = prune_funcs.branch(sugg.param_sets[isuggest], coord_cur)
        n_leaves += len(leaves_arr)
        timers[0] += nb_time_now() - tmp

        tmp = nb_time_now()
        if validation_check:
            leaves_arr = prune_funcs.validate(
                leaves_arr,
                coord_valid,
                validation_params,
            )
        n_leaves_phy += len(leaves_arr)
        timers[1] += nb_time_now() - tmp

        for ileaf in range(len(leaves_arr)):
            leaf = leaves_arr[ileaf]

            tmp2 = nb_time_now()
            param_idx, phase_shift = prune_funcs.resolve(
                leaf,
                coord_add,
                coord_init,
            )
            timers[2] += nb_time_now() - tmp2

            tmp2 = nb_time_now()
            partial_res = prune_funcs.shift(
                load_func(fold_segment, param_idx),
                phase_shift,
            )
            combined_res = prune_funcs.add(sugg.folds[isuggest], partial_res)
            timers[3] += nb_time_now() - tmp2

            tmp2 = nb_time_now()
            score = prune_funcs.score(combined_res)
            score_min = min(score_min, score)
            score_max = max(score_max, score)
            timers[4] += nb_time_now() - tmp2

            if score >= threshold:
                tmp3 = nb_time_now()
                leaf_trans = prune_funcs.transform(
                    leaf,
                    coord_cur,
                    trans_matrix,
                )
                backtrack[0] = isuggest
                backtrack[1 : len(param_idx) + 1] = param_idx
                backtrack[-1] = phase_shift
                timers[5] += nb_time_now() - tmp3

                tmp3 = nb_time_now()
                is_success = sugg_new.add(leaf_trans, combined_res, score, backtrack)
                if not is_success:
                    # Handle buffer full case
                    threshold = sugg_new.trim_threshold()
                timers[6] += nb_time_now() - tmp3

    sugg_new = sugg_new.trim_empty()
    stats = {
        "n_leaves": float(n_leaves),
        "n_leaves_phy": float(n_leaves_phy),
        "score_min": score_min,
        "score_max": score_max,
    }
    return sugg_new, stats, timers
"""


# Cache is disabled because there are random fails becasue of callable args
@njit(cache=False, fastmath=True)
def pruning_iteration_batched(
    tree: WorldTree | WorldTreeComplex,
    fold_segment: np.ndarray,
    coord_prev: tuple[float, float],
    coord_next: tuple[float, float],
    coord_init: tuple[float, float],
    coord_cur: tuple[float, float],
    coord_add: tuple[float, float],
    prune_funcs: DP_FUNCS_TYPE,
    threshold: float,
    load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    sugg_max: int = 2**18,
    batch_size: int = 1024,
) -> tuple[
    WorldTree | WorldTreeComplex,
    dict[str, int | float],
    np.ndarray,
]:
    """Perform a single iteration of the pruning algorithm using batch processing.

    Parameters
    ----------
    tree : WorldTree
        The world tree to be pruned.
    fold_segment : np.ndarray
        The fold segment of the current pruning level to be used for pruning.
    prune_funcs : PruningTaylorDPFunctions
        A container for the functions to be used in the pruning algorithm.
    scheme : MiddleOutScheme
        A container describing the indexing scheme used in the pruning algorithm.
    threshold : float
        The threshold score for the current pruning level.
    prune_level : int
        The current pruning level.
    load_func : Callable[[np.ndarray, np.ndarray], np.ndarray]
        A function to load the desired fold from the input structure.
    world_tree_max : int, optional
        Maximum number of candidates to keep in the output WorldTree,
        by default 2**17

    Returns
    -------
    tuple[WorldTree, PruneStats]
        The pruned world tree and the statistics of the pruning iteration.
    """
    tree_new = tree.get_new(sugg_max)
    n_leaves = 0
    n_leaves_phy = 0
    score_min = np.inf
    score_max = -np.inf
    timers = np.zeros(8, dtype=np.float32)
    current_threshold = threshold

    n_branches = tree.valid_size
    batch_size = max(1, min(batch_size, n_branches))

    # Loop over branches in batches
    for i_batch_start in range(0, n_branches, batch_size):
        i_batch_end = min(i_batch_start + batch_size, n_branches)
        cur_batch_indices = np.arange(i_batch_start, i_batch_end)

        # Branching
        t_start = nb_time_now()
        batch_leaves, batch_leaf_origins = prune_funcs.branch(
            tree.leaves[i_batch_start:i_batch_end],
            coord_cur,
            coord_prev,
        )
        n_leaves_batch = len(batch_leaves)
        n_leaves += n_leaves_batch
        timers[0] += nb_time_now() - t_start
        if n_leaves_batch == 0:
            continue

        # Validation
        t_start = nb_time_now()
        batch_leaves, batch_leaf_origins = prune_funcs.validate(
            batch_leaves,
            batch_leaf_origins,
            coord_cur,
        )
        n_leaves_batch = len(batch_leaves)
        n_leaves_phy += n_leaves_batch
        timers[1] += nb_time_now() - t_start

        # Resolve
        t_start = nb_time_now()
        batch_param_idx, batch_phase_shift = prune_funcs.resolve(
            batch_leaves,
            coord_add,
            coord_cur,
            coord_init,
        )
        timers[2] += nb_time_now() - t_start

        # Load, shift, add
        t_start = nb_time_now()
        batch_loaded_data = load_func(fold_segment, batch_param_idx)
        # Map batch_leaf_origins (0 to current_batch_size-1) to global indices
        isuggest_batch = cur_batch_indices[batch_leaf_origins]
        batch_combined_res = prune_funcs.shift_add(
            batch_loaded_data,
            batch_phase_shift,
            tree.folds,
            isuggest_batch,
        )
        timers[3] += nb_time_now() - t_start

        # Score
        t_start = nb_time_now()
        batch_scores = prune_funcs.score(batch_combined_res)
        if n_leaves_batch > 0:
            score_min = min(score_min, np.min(batch_scores))
            score_max = max(score_max, np.max(batch_scores))
        timers[4] += nb_time_now() - t_start

        # Thresholding & Filtering
        t_start = nb_time_now()
        passing_mask = batch_scores >= max(threshold, current_threshold)
        num_passing = np.sum(passing_mask)
        if num_passing == 0:
            timers[5] += nb_time_now() - t_start
            continue

        # Filter results needed for adding to sugg_new
        filtered_indices = np.where(passing_mask)[0]
        filtered_leaves = batch_leaves[filtered_indices]
        filtered_scores = batch_scores[filtered_indices]
        filtered_combined_res = batch_combined_res[filtered_indices]
        timers[5] += nb_time_now() - t_start  # Part of time for Threshold step

        # Transform & Backtrack
        t_start = nb_time_now()
        filtered_leaves_trans = prune_funcs.transform(
            filtered_leaves,
            coord_next,
            coord_cur,
        )
        timers[6] += nb_time_now() - t_start

        # Construct Backtrack & Add to sugg_new
        t_start = nb_time_now()
        n_add = len(filtered_scores)
        bt_nparams = batch_param_idx.shape[1]
        batch_backtrack = np.empty((n_add, tree.backtracks.shape[1]), dtype=np.int32)
        batch_backtrack[:, 0] = isuggest_batch[filtered_indices]
        batch_backtrack[:, 1 : bt_nparams + 1] = batch_param_idx[filtered_indices]
        batch_backtrack[:, -1] = batch_phase_shift[filtered_indices]
        current_threshold = tree_new.add_batch(
            filtered_leaves_trans,
            filtered_combined_res,
            filtered_scores,
            batch_backtrack,
            current_threshold,
        )
        timers[7] += nb_time_now() - t_start

    # Finalize
    tree_new = tree_new.trim_empty()
    # All values must share one type: numba cannot box a heterogeneous
    # LiteralStrKey dict back to Python -- it returns NULL with an exception set,
    # and the caller's tuple unpack then segfaults on the NULL. Mixing the int
    # counts with the float scores here is what made every prune_dyp_tree call
    # die with SIGSEGV. The counts are cast back to int by the caller.
    stats = {
        "n_leaves": float(n_leaves),
        "n_leaves_phy": float(n_leaves_phy),
        "score_min": score_min if np.isfinite(score_min) else 0.0,
        "score_max": score_max if np.isfinite(score_max) else 0.0,
        # The cut actually applied. Differs from the caller's nominal threshold
        # whenever the buffer overflowed (utils/world_tree.py: prune_on_overload_func
        # ratchets it to max(threshold, top-K, median)). Without this the tightening
        # is invisible: PruneStats logs the scheme value, and `score_min` is taken
        # over every scored leaf before thresholding, not over the survivors.
        "threshold_eff": float(current_threshold),
    }
    return tree_new, stats, timers


@dataclass
class PruneIntegrationStep:
    """One hop in a survivor's pruning integration path."""

    level: int
    survivor_idx: int
    seg_idx: int
    parent_idx: int
    param_idx: np.ndarray
    phase_shift: int


class Pruning:
    """A class to perform the pruning algorithm on the FFA search results.

    Time is linearly advancing. The algorithm starts with a reference segment
    and iteratively prunes the parameter space based on the scores of the
    candidates.

    Parameters
    ----------
    dyp : DynamicProgramming
        An instance of the DynamicProgramming class.
    threshold_scheme : np.ndarray
        An array of thresholds for each pruning level. Thresholds should
        maximise the Prob(detecting signal) / (computational complexity) ratio.
    max_sugg : int, optional
        Maximum candidates to store in memory (to avoid tree explosion),
        by default 2**17.
    intermediate_k : int, optional
        Number of top candidates to store per pruning level in
        ``best_intermediate_arr``, by default 1.
    poly_basis : {"taylor", "chebyshev"}, optional
        The polynomial coeffecient basis to use, by default "taylor".
    use_moving_grid : bool, optional
        Whether to use a moving (transforming) grid, by default True.
    """

    _PRUNE_DISPATCH: ClassVar[dict[tuple[bool, str, bool], type[DP_FUNCS_TYPE]]] = {
        # (is_circular, poly_basis, use_complex): Class
        (True, "taylor", True): PruneCircTaylorComplexDPFuncts,
        (True, "taylor", False): PruneCircTaylorDPFuncts,
        (False, "taylor", True): PrunePolyTaylorComplexDPFuncts,
        (False, "taylor", False): PrunePolyTaylorDPFuncts,
        (False, "chebyshev", True): PrunePolyChebyshevComplexDPFuncts,
        (False, "chebyshev", False): PrunePolyChebyshevDPFuncts,
    }

    def __init__(
        self,
        dyp: DynamicProgramming,
        threshold_scheme: np.ndarray,
        max_sugg: int = 2**17,
        batch_size: int = 1024,
        poly_basis: str = "taylor",
        intermediate_k: int = 1,
        *,
        use_moving_grid: bool = True,
        mid_tree_report_snr: float | None = None,
        mid_tree_min_level: int = 1,
        mid_tree_max_keep: int = 16,
        validator_cfg: ValidatorConfig | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._dyp = dyp
        self._threshold_scheme = threshold_scheme
        self._max_sugg = max_sugg
        self._batch_size = batch_size
        self._intermediate_k = intermediate_k
        self._poly_basis = poly_basis
        self._use_moving_grid = use_moving_grid
        self._mid_tree_report_snr = mid_tree_report_snr
        self._mid_tree_min_level = max(1, int(mid_tree_min_level))
        self._mid_tree_max_keep = max(1, int(mid_tree_max_keep))
        self._mid_tree_checkpoints: list[MidTreeCheckpoint] = []
        self._validator_cfg = validator_cfg
        self._setup_pruning(poly_basis, use_moving_grid)
        self._logger = logger or get_logger(__name__)

    @property
    def dyp(self) -> DynamicProgramming:
        return self._dyp

    @property
    def threshold_scheme(self) -> np.ndarray:
        return self._threshold_scheme

    @property
    def max_sugg(self) -> int:
        return self._max_sugg

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def intermediate_k(self) -> int:
        return self._intermediate_k

    @property
    def use_moving_grid(self) -> bool:
        return self._use_moving_grid

    @property
    def prune_funcs(self) -> DP_FUNCS_TYPE:
        return self._prune_funcs.get_instance()

    @property
    def load_func(self) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        return self._load_func

    @property
    def prune_level(self) -> int:
        return self._prune_level

    @property
    def logger(self) -> logging.Logger:
        return self._logger

    @property
    def prune_complete(self) -> bool:
        return self._prune_complete

    @property
    def scheme(self) -> MiddleOutScheme:
        return self._scheme

    @property
    def world_tree(self) -> WorldTree | WorldTreeComplex:
        return self._world_tree

    @property
    def mid_tree_checkpoints(self) -> list[MidTreeCheckpoint]:
        """Non-destructive mid-tree significance checkpoints."""
        return self._mid_tree_checkpoints

    @property
    def pstats(self) -> PruneStatsCollection:
        return self._pstats

    @property
    def backtrack_hist(self) -> list[np.ndarray]:
        return self._backtrack_hist

    @property
    def best_intermediate_arr(self) -> np.ndarray:
        return self._best_intermediate_arr

    def initialize(self, ref_seg: int, log_file: Path) -> None:
        """Initialize the pruning algorithm.

        Parameters
        ----------
        ref_seg : int
            The reference segment to start the pruning algorithm.
        log_file : Path
            File path to store the log of the pruning algorithm.

        Notes
        -----
        Reference time for the parameters will be the middle of the reference segment.
        """
        self._scheme = MiddleOutScheme(
            nsegments=self.dyp.nsegments,
            ref_idx=ref_seg,
            tsegment=self.dyp.tseg,
            stride=1,
        )
        self._prune_complete = False
        self._prune_level = 0
        self.logger.info(
            f"Initializing pruning run with ref segment: {self.scheme.ref_idx}",
        )

        fold_segment = self.prune_funcs.load(self.dyp.fold, self.scheme.ref_idx)

        # Initialize the world tree with the first segment
        coord_init = self.scheme.get_coord(0)
        self._world_tree = self.prune_funcs.seed(fold_segment, coord_init)
        # Per-level backtracks for all survivors (integration path reconstruction)
        self._backtrack_hist: list[np.ndarray] = []
        self._mid_tree_checkpoints = []
        self._best_intermediate_arr = np.zeros(
            (self.dyp.nsegments - 1, self.intermediate_k),
            dtype=np.dtype(
                [
                    ("param_sets", np.float64, (self.dyp.cfg.prune_poly_order + 2, 2)),
                    ("scores", np.float32),
                ],
            ),
        )
        self._pstats = PruneStatsCollection()
        pstats_cur = PruneStats(
            level=self.prune_level,
            seg_idx=self.scheme.get_segment_idx(self.prune_level),
            threshold=0,
            threshold_eff=0,  # initial record: nothing has been pruned yet
            score_min=self.world_tree.score_min,
            score_max=self.world_tree.score_max,
            n_branches=self.world_tree.size,
            n_leaves=self.world_tree.size,
            n_leaves_phy=self.world_tree.size,
            n_leaves_surv=self.world_tree.size,
        )
        with log_file.open("a") as f:
            f.write(pstats_cur.get_summary())
        self._pstats.update_stats(pstats_cur)

    def execute(
        self,
        ref_seg: int,
        ascend_levels: list[int] | None = None,
        outdir: str | Path = "./",
        log_file: Path | None = None,
        result_file: Path | None = None,
        shared_progress: DictProxy | None = None,
        task_id: int | None = None,
    ) -> None:
        """Execute the pruning algorithm.

        Parameters
        ----------
        ref_seg : int
            The reference segment to start the pruning algorithm.
        outdir : str | Path, optional
            The output directory to store the results, by default "./".
        log_file : Path, optional
            The file to store the log of the pruning algorithm, by default None.
        result_file : Path, optional
            The file to store the results of the pruning algorithm, by default None.
        shared_progress : DictProxy, optional
            The shared progress dictionary, by default None.
        task_id : int, optional
            The task ID for progress tracking, by default None.
        ascend_levels : list[int] | None, optional
            Pruning levels at which to reintegrate (ascend) survivors mid-run.
            A final ascend always runs after the loop unless the last completed
            level is already in this list.
        """
        run_name = f"{ref_seg:03d}_{0 if task_id is None else task_id:02d}"
        ascend_levels_set = (
            frozenset(ascend_levels) if ascend_levels is not None else None
        )

        if log_file is None:
            log_file = Path(outdir) / f"tmp_{run_name}_log.txt"
            log_file.touch()
        if result_file is None:
            result_file = Path(outdir) / f"tmp_{run_name}_results.h5"
        with log_file.open("a") as f:
            f.write(f"Pruning log for ref segment: {ref_seg}\n")
        with Timer(name="prune_initialize", logger=self.logger.info):
            self.initialize(ref_seg, log_file)
        for _ in prune_track(
            range(self.dyp.nsegments - 1),
            description=f"Pruning segment {ref_seg:03d}",
            shared_progress=shared_progress,
            task_id=task_id,
            total=self.dyp.nsegments - 1,
            get_score=lambda: self.world_tree.score_max,
            get_leaves=lambda: self.world_tree.size_lb,
        ):
            self.execute_iter(log_file)
            if (
                self._validator_cfg is not None
                and self._validator_cfg.enabled
                and self.prune_level >= self._validator_cfg.min_level
                and self.world_tree.size > 0
            ):
                self._apply_epicyclic_validator()
            # Should we reintegrate survivors at this level?
            if ascend_levels_set is not None and self.prune_level in ascend_levels_set:
                self._do_ascend()
            if (
                self._mid_tree_report_snr is not None
                and self.prune_level >= self._mid_tree_min_level
                and self.world_tree.size > 0
            ):
                self._record_mid_tree_checkpoint()

        # Final ascend if needed
        if ascend_levels_set is None or self.prune_level not in ascend_levels_set:
            self._do_ascend()

        coord_end = self.scheme.get_previous_coord(
            self.prune_level + 1,
            self.use_moving_grid,
        )
        coord_report = self.scheme.get_report_coord(self.use_moving_grid)
        leaves_report = self.prune_funcs.report(
            self.world_tree.leaves,
            coord_report,
            coord_end,
        )
        with PruneResultWriter(result_file, mode="a") as writer:
            writer.write_run_results(
                run_name,
                self.scheme.data,
                leaves_report,
                self.world_tree.scores,
                self.world_tree.scores_ep,
                self.pstats,
            )
        with log_file.open("a") as f:
            f.write(f"Pruning run complete for ref segment: {ref_seg}\n")
            f.write(f"Time: {self.pstats.get_timer_summary()}\n\n")
        self.logger.info(f"Pruning run complete for ref segment: {ref_seg}")
        self.logger.info(f"Pruning stats: {self.pstats.get_stats_summary()}")
        self.logger.info(f"Pruning time: {self.pstats.get_concise_timer_summary()}")

    def execute_iter(self, log_file: Path) -> None:
        if self.prune_complete:
            return
        self._prune_level += 1
        seg_idx_cur = self.scheme.get_segment_idx(self.prune_level)
        fold_segment = self.prune_funcs.load(self.dyp.fold, seg_idx_cur)
        threshold = self.threshold_scheme[self.prune_level - 1]
        # Get the useful precomputed values: coord_next := coord_cur + coord_add
        coord_init = self.scheme.get_coord(0)
        coord_cur = self.scheme.get_current_coord(
            self.prune_level,
            self.use_moving_grid,
        )
        coord_prev = self.scheme.get_previous_coord(
            self.prune_level,
            self.use_moving_grid,
        )
        coord_next = self.scheme.get_coord(self.prune_level)
        coord_add = self.scheme.get_segment_coord(self.prune_level)
        world_tree, stats_dict, timers = pruning_iteration_batched(
            self.world_tree,
            fold_segment,
            coord_prev,
            coord_next,
            coord_init,
            coord_cur,
            coord_add,
            self.prune_funcs,
            threshold,
            self.load_func,
            self.max_sugg,
            self.batch_size,
        )
        pstats_cur = PruneStats(
            level=self.prune_level,
            seg_idx=seg_idx_cur,
            threshold=threshold,
            threshold_eff=stats_dict["threshold_eff"],
            n_branches=self.world_tree.valid_size,
            n_leaves_surv=world_tree.valid_size,
            # stats_dict values are all float (see pruning_iteration_batched);
            # restore the declared int type of the two counts.
            n_leaves=int(stats_dict["n_leaves"]),
            n_leaves_phy=int(stats_dict["n_leaves_phy"]),
            score_min=stats_dict["score_min"],
            score_max=stats_dict["score_max"],
        )
        with log_file.open("a") as f:
            f.write(pstats_cur.get_summary())
        self._pstats.update_stats(pstats_cur, timers)
        if world_tree.size == 0:
            self._prune_complete = True
            self._world_tree = world_tree
            self.logger.info(f"Pruning run complete at level: {self.prune_level}")
            return
        slot = self._best_intermediate_arr[self.prune_level - 1]
        slot["param_sets"], slot["scores"] = world_tree.get_best_k(self.intermediate_k)
        self._backtrack_hist.append(
            world_tree.backtracks[: world_tree.valid_size].copy(),
        )
        self._world_tree = world_tree

    def _do_ascend(self) -> None:
        """Reintegrate world-tree params so survivors can ascend."""
        if self.prune_complete:
            return
        if self.world_tree.valid_size == 0:
            return
        self.logger.info(f"Ascending survivors at level: {self.prune_level}")
        coord_end = self.scheme.get_previous_coord(
            self.prune_level + 1,
            self.use_moving_grid,
        )
        segment_idx, segment_coords = self.scheme.get_segment_coords_so_far(
            self.prune_level,
        )
        self.prune_funcs.ascend(
            self.world_tree,  # ty:ignore[invalid-argument-type]
            self.dyp.fold,
            self.load_func,
            segment_idx,
            segment_coords,
            coord_end,
            self.scheme.get_coord(0),
            self.batch_size,
        )

    def _record_mid_tree_checkpoint(self) -> None:
        """Non-destructively snapshot surviving leaves above ``mid_tree_report_snr``."""
        if self._mid_tree_report_snr is None:
            return
        valid_n = int(self.world_tree.valid_size)
        if valid_n == 0:
            return
        scores = np.asarray(self.world_tree.scores[:valid_n], dtype=np.float32)
        above = np.flatnonzero(scores >= self._mid_tree_report_snr)
        if above.size == 0:
            return
        order = above[np.argsort(scores[above])[::-1][: self._mid_tree_max_keep]]
        top_scores = scores[order].copy()
        top_leaves = np.ascontiguousarray(
            self.world_tree.leaves[order],
            dtype=np.float64,
        )
        coord_end = self.scheme.get_previous_coord(
            self.prune_level + 1,
            self.use_moving_grid,
        )
        coord_report = self.scheme.get_report_coord(self.use_moving_grid)
        reported_leaves = self.prune_funcs.report(
            top_leaves,
            coord_report,
            coord_end,
        )
        seg_indices = np.array(
            [self.scheme.get_segment_idx(i) for i in range(self.prune_level + 1)],
            dtype=np.int64,
        )
        t_start = float(np.min(seg_indices)) * float(self.dyp.tseg)
        t_end = float(np.max(seg_indices) + 1) * float(self.dyp.tseg)
        self._mid_tree_checkpoints.append(
            MidTreeCheckpoint(
                level=int(self.prune_level),
                n_segments_integrated=int(seg_indices.size),
                t_start=t_start,
                t_end=t_end,
                segment_indices=seg_indices,
                scores=top_scores,
                leaves=np.asarray(reported_leaves, dtype=np.float64),
            ),
        )

    def _apply_epicyclic_validator(self) -> None:
        """Filter surviving polynomial leaves using the O(e) epicyclic projector."""
        if self._validator_cfg is None or not self._validator_cfg.enabled:
            return
        valid_n = int(self.world_tree.valid_size)
        if valid_n == 0:
            return
        from pyloki.core.epicyclic import (  # noqa: PLC0415
            EpicyclicProjector,
            evaluate_taylor_leaves_on_grid,
        )
        from pyloki.utils import transforms  # noqa: PLC0415

        seg_indices = np.array(
            [self.scheme.get_segment_idx(i) for i in range(self.prune_level + 1)],
            dtype=np.int64,
        )
        t_start = float(np.min(seg_indices)) * float(self.dyp.tseg)
        t_end = float(np.max(seg_indices) + 1) * float(self.dyp.tseg)
        projector = EpicyclicProjector.build(
            t_start,
            t_end,
            float(self.dyp.tseg),
            self._validator_cfg,
        )
        coord_end = self.scheme.get_previous_coord(
            self.prune_level + 1,
            self.use_moving_grid,
        )
        leaves = np.ascontiguousarray(
            self.world_tree.leaves[:valid_n],
            dtype=np.float64,
        )
        if self._poly_basis == "chebyshev":
            leaves_taylor = leaves.copy()
            leaves_taylor[:, :-1, :] = transforms.cheby_to_taylor_full(
                leaves[:, :-1, :],
                coord_end[1],
            )
            t_ref = coord_end[0]
        else:
            leaves_taylor = leaves
            t_ref = coord_end[0]

        z_b, v_b, f0_b, derivs = evaluate_taylor_leaves_on_grid(
            leaves_taylor,
            t_ref,
            projector.t_colloc,
        )
        keep_mask = projector.filter_trajectories(
            z_b,
            v_batch=v_b,
            f0_batch=f0_b,
            deriv_batches=derivs,
        )
        if bool(np.all(keep_mask)):
            return
        keep_idx = np.flatnonzero(keep_mask)
        new_n = int(keep_idx.size)
        if new_n > 0:
            self.world_tree.leaves[:new_n] = self.world_tree.leaves[keep_idx]
            self.world_tree.folds[:new_n] = self.world_tree.folds[keep_idx]
            self.world_tree.scores[:new_n] = self.world_tree.scores[keep_idx]
            self.world_tree.backtracks[:new_n] = self.world_tree.backtracks[keep_idx]
        self.world_tree.valid_size = new_n

    def trace_integration_path(
        self,
        survivor_idx: int,
        level: int | None = None,
    ) -> list[PruneIntegrationStep]:
        """Reconstruct the pruning integration path for a survivor.

        Walks parent links stored in ``backtrack_hist`` from the given
        survivor back to the seed tree.

        Parameters
        ----------
        survivor_idx : int
            Index of the survivor in the full survivor list at ``level``.
        level : int, optional
            Pruning level to start from (1 = first iteration after seed).
            Defaults to the last level in ``backtrack_hist``.

        Returns
        -------
        list[PruneIntegrationStep]
            Integration hops in ascending level order (seed outward).
        """
        n_levels = len(self._backtrack_hist)
        if n_levels == 0:
            msg = "No backtrack history; run pruning before tracing a path."
            raise ValueError(msg)
        if level is None:
            level = n_levels
        if not 1 <= level <= n_levels:
            msg = f"level must be in [1, {n_levels}], got {level}"
            raise ValueError(msg)

        steps_rev: list[PruneIntegrationStep] = []
        lvl = level
        idx = survivor_idx
        while lvl >= 1:
            level_backtracks = self._backtrack_hist[lvl - 1]
            if idx < 0 or idx >= len(level_backtracks):
                msg = (
                    f"survivor_idx {idx} out of range [0, {len(level_backtracks)}) "
                    f"at level {lvl}"
                )
                raise ValueError(msg)
            bt = level_backtracks[idx]
            nparams = len(bt) - 2
            steps_rev.append(
                PruneIntegrationStep(
                    level=lvl,
                    survivor_idx=idx,
                    seg_idx=self.scheme.get_segment_idx(lvl),
                    parent_idx=int(bt[0]),
                    param_idx=bt[1 : nparams + 1].copy(),
                    phase_shift=int(bt[-1]),
                ),
            )
            if lvl == 1:
                break
            idx = int(bt[0])
            lvl -= 1
        return steps_rev[::-1]

    def _setup_pruning(self, poly_basis: str, use_moving_grid: bool) -> None:
        if self.dyp.fold.ndim > 8:
            msg = "Pruning currently supports initial data till 5 param dimensions."
            raise ValueError(msg)
        self._load_func = set_prune_load_func(self.dyp.fold.ndim - 3)

        key = (
            self.dyp.cfg.prune_poly_order == 5,
            poly_basis,
            self.dyp.cfg.use_fourier,
        )
        prune_class = self._PRUNE_DISPATCH.get(key)

        if prune_class is None:
            msg = f"Invalid pruning configuration: {key}"
            raise ValueError(msg)

        self._prune_funcs = PicklableStructRefWrapper[DP_FUNCS_TYPE](
            prune_class,
            self.dyp.param_arr,
            self.dyp.dparams_actual,
            self.dyp.param_grid_count,
            self.dyp.tseg,
            self.dyp.cfg,
            use_moving_grid,
        )


def _prune_dyp_seg(
    dyp: DynamicProgramming,
    ref_seg: int,
    threshold_scheme: np.ndarray,
    shared_progress: DictProxy,
    task_id: int,
    log_queue: Queue,
    ascend_levels: list[int] | None = None,
    outdir: str | Path = "./",
    max_sugg: int = 2**18,
    batch_size: int = 1024,
    poly_basis: str = "taylor",
    *,
    use_moving_grid: bool = True,
    log_file: Path | None = None,
    result_file: Path | None = None,
) -> None:
    """Execute the pruning for multiprocessing."""
    logger = get_worker_logger(f"worker_{ref_seg:03d}", log_queue=log_queue)
    prn = Pruning(
        dyp,
        threshold_scheme,
        max_sugg=max_sugg,
        batch_size=batch_size,
        poly_basis=poly_basis,
        use_moving_grid=use_moving_grid,
        logger=logger,
    )
    prn.execute(
        ref_seg,
        ascend_levels=ascend_levels,
        outdir=outdir,
        log_file=log_file,
        result_file=result_file,
        shared_progress=shared_progress,
        task_id=task_id,
    )


def sliding_arc_windows(
    nsegments: int,
    arc_len: int,
    stride: int | None = None,
) -> list[tuple[int, int]]:
    """Generate contiguous sub-arc segment windows covering ``[0, nsegments)``.

    Used with ``DynamicProgramming.slice_segments`` to run sliding-arc EP over
    a single precomputed base P-FFA tensor when ``T_obs > t_max(k)``.
    """
    if nsegments < 1:
        msg = f"nsegments must be >= 1, got {nsegments}"
        raise ValueError(msg)
    if not 1 <= arc_len <= nsegments:
        msg = f"arc_len must be in [1, {nsegments}], got {arc_len}"
        raise ValueError(msg)
    step = max(1, arc_len // 4) if stride is None else int(stride)
    if step < 1:
        msg = f"stride must be >= 1, got {step}"
        raise ValueError(msg)
    windows: list[tuple[int, int]] = []
    pos = 0
    while pos + arc_len < nsegments:
        windows.append((pos, pos + arc_len))
        pos += step
    last = (nsegments - arc_len, nsegments)
    if not windows or windows[-1] != last:
        windows.append(last)
    return windows


def prune_dyp_tree(
    dyp: DynamicProgramming,
    threshold_scheme: np.ndarray,
    n_runs: int | None = None,
    ref_segs: list[int] | None = None,
    ascend_levels: list[int] | None = None,
    max_sugg: int = 2**18,
    batch_size: int = 1024,
    outdir: str | Path = "./",
    file_prefix: str = "test",
    poly_basis: str = "taylor",
    *,
    use_moving_grid: bool = True,
    n_workers: int = 4,
    stop_snr: float | None = None,
) -> str:
    if not isinstance(n_workers, int | np.integer):
        msg = f"n_workers must be an integer, got {type(n_workers)}"
        raise TypeError(msg)
    if n_workers < 1:
        msg = f"n_workers must be greater than 0, got {n_workers}"
        raise ValueError(msg)

    # n_runs takes precedence over ref_segs
    if n_runs is not None:
        if not 1 <= n_runs <= dyp.nsegments:
            msg = f"n_runs must be between 1 and {dyp.nsegments}, got {n_runs}"
            raise ValueError(msg)
        ref_segs = determine_ref_segs_pareto(dyp.nsegments, n_runs)
    elif ref_segs is None:
        msg = "Either n_runs or ref_segs must be provided"
        raise ValueError(msg)
    elif len(ref_segs) == 0:
        msg = "ref_segs must not be empty"
        raise ValueError(msg)

    filebase = f"{file_prefix}_pruning_nstages_{dyp.nsegments}"
    log_file = Path(outdir) / f"{filebase}_log.txt"
    result_file = Path(outdir) / f"{filebase}_results.h5"
    outdir = mkdir_p(outdir, must_not_exist=[log_file.name, result_file.name])

    n_workers_act = min(n_workers, len(ref_segs))
    logger.info(
        f"Starting Pruning for {len(ref_segs)} runs, with {n_workers_act} workers",
    )
    log_file.write_text("Pruning log\n")
    with PruneResultWriter(result_file) as writer:
        writer.write_metadata(
            dyp.cfg.param_names,
            dyp.nsegments,
            max_sugg,
            threshold_scheme,
        )
    if n_workers_act == 1:
        prn = Pruning(
            dyp,
            threshold_scheme,
            max_sugg=max_sugg,
            batch_size=batch_size,
            poly_basis=poly_basis,
            use_moving_grid=use_moving_grid,
            logger=logger,
        )
        for ref_seg in ref_segs:
            prn.execute(
                ref_seg,
                ascend_levels=ascend_levels,
                outdir=outdir,
                log_file=log_file,
                result_file=result_file,
                task_id=0,
            )
            if stop_snr is not None and prn.world_tree.valid_size > 0:
                _, _, best_score = prn.world_tree.get_best()
                if float(best_score) >= stop_snr:
                    logger.info(
                        f"Early stop triggered at ref_seg={ref_seg}: "
                        f"best score {best_score:.2f} >= {stop_snr:.2f}",
                    )
                    break
    else:
        with (
            MultiprocessProgressTracker("Pruning tree") as tracker,
            ProcessPoolExecutor(
                max_workers=n_workers_act,
                mp_context=MP_CONTEXT,
            ) as executor,
        ):
            futures_to_seg = {}
            # Important: pass a reference to the tracker dict to the worker
            # processes to avoid pickling issues
            shared_progress = tracker.shared_progress
            log_queue = tracker.log_queue
            # Each worker's temporaries are named after this call's result file, and
            # only these are merged: another search sharing `outdir` has its own.
            temp_files = []

            for ref_seg in ref_segs:
                task_id = tracker.add_task(
                    f"Pruning segment {ref_seg:03d}",
                    total=dyp.nsegments - 1,
                )
                run_name = f"{ref_seg:03d}_{task_id:02d}"
                tmp_log = Path(outdir) / f"tmp_{filebase}_{run_name}_log.txt"
                tmp_h5 = Path(outdir) / f"tmp_{filebase}_{run_name}_results.h5"
                temp_files.append((tmp_log, tmp_h5))
                future = executor.submit(
                    _prune_dyp_seg,
                    dyp,
                    ref_seg,
                    threshold_scheme,
                    shared_progress,
                    task_id,
                    log_queue,
                    ascend_levels,
                    outdir,
                    max_sugg,
                    batch_size,
                    poly_basis,
                    use_moving_grid=use_moving_grid,
                    log_file=tmp_log,
                    result_file=tmp_h5,
                )
                futures_to_seg[future] = ref_seg

            # Collect results with integrated progress tracking
            _, errors = tracker.collect_results(futures_to_seg)
            with log_file.open("a") as f:
                for ref_seg, error_msg in errors:
                    f.write(f"Error processing ref_seg {ref_seg}: {error_msg}\n")
                    logger.error(f"Error processing ref_seg {ref_seg}: {error_msg}")
        merge_prune_result_files(outdir, log_file, result_file, temp_files=temp_files)
    logger.info(f"Pruning complete. Results saved to {result_file}")
    return result_file.as_posix()


@dataclass(frozen=True)
class HypothesisTrace:
    """Per-level diagnostic trace of a single EP hypothesis without branching."""

    ref_seg: int
    levels: np.ndarray
    seg_indices: np.ndarray
    scores: np.ndarray
    param_indices: np.ndarray
    phase_shifts: np.ndarray
    final_fold: np.ndarray
    final_leaf: np.ndarray


@dataclass(frozen=True)
class ResolveStabilityReport:
    """Comparison of chained-transform resolution vs direct initial-coord resolution."""

    ref_seg: int
    max_param_idx_diff: int
    max_phase_shift_diff: float
    param_idx_diffs: np.ndarray
    phase_shift_diffs: np.ndarray
    is_stable: bool


def _build_single_leaf(
    dyp: DynamicProgramming,
    param_vec: np.ndarray,
    poly_basis: str,
    coord_init: tuple[float, float],
) -> np.ndarray:
    """Build a ``(1, n_slots, 2)`` initial leaf at ``coord_init`` from ``param_vec``.

    Follows the Taylor leaf convention for ``poly_basis == "taylor"`` (including
    ``prune_poly_order == 5`` circular-Taylor, which also uses ``n_order + 2``
    slots) and converts to Chebyshev coefficients via ``taylor_to_cheby_full``
    when ``poly_basis == "chebyshev"``.
    """
    from pyloki.utils import transforms  # noqa: PLC0415
    from pyloki.utils.misc import C_VAL  # noqa: PLC0415

    p = np.asarray(param_vec, dtype=np.float64).ravel()
    n_order = dyp.cfg.prune_poly_order
    if p.size != n_order:
        msg = (
            f"param_vec must have length {n_order} (matching cfg.prune_poly_order), "
            f"got {p.size}"
        )
        raise ValueError(msg)
    n_slots = n_order + 2
    leaf = np.zeros((1, n_slots, 2), dtype=np.float64)
    dparams = np.asarray(
        dyp.cfg.get_dparams(dyp.cfg.niters_ffa),
        dtype=np.float64,
    )
    f0 = float(p[-1])
    # Kinematic derivatives [..., jerk, accel] go into slots [0 .. n_order - 2]
    n_kin = n_order - 1
    leaf[0, :n_kin, 0] = p[:n_kin]
    if dparams.size >= 2 and n_kin > 0:
        n_dp_kin = min(dparams.size - 1, n_kin)
        leaf[0, n_kin - n_dp_kin : n_kin, 1] = dparams[
            dparams.size - 1 - n_dp_kin : dparams.size - 1
        ]
    # Velocity slot (-3), delay slot (-2), reference frequency slot (-1)
    df = float(dparams[-1]) if dparams.size > 0 else 0.0
    leaf[0, -3, 0] = 0.0
    leaf[0, -3, 1] = df * (C_VAL / f0) if f0 > 0.0 else 0.0
    leaf[0, -2, 0] = 0.0
    leaf[0, -1, 0] = f0
    leaf[0, -1, 1] = 0.0

    if poly_basis == "chebyshev":
        _, scale_init = coord_init
        leaf[:, :-1] = transforms.taylor_to_cheby_full(leaf[:, :-1], scale_init)
    return leaf


def trace_ep_hypothesis(
    dyp: DynamicProgramming,
    param_vec: np.ndarray,
    *,
    ref_seg: int = 0,
    poly_basis: str = "taylor",
    use_moving_grid: bool = True,
) -> HypothesisTrace:
    """Trace a single EP hypothesis forward across all segments without branching.

    Accumulates the exact ``resolve -> load -> shift_add -> score -> transform``
    chain from ``ref_seg`` through every segment of ``dyp`` and records per-level
    S/N, resolved grid indices, and phase shifts for debugging signal loss.
    """
    from pyloki.utils import transforms  # noqa: PLC0415

    prn = Pruning(
        dyp=dyp,
        threshold_scheme=np.zeros(dyp.nsegments, dtype=np.float32),
        poly_basis=poly_basis,
        use_moving_grid=use_moving_grid,
    )
    scheme = MiddleOutScheme(
        nsegments=dyp.nsegments,
        ref_idx=ref_seg,
        tsegment=dyp.tseg,
        stride=1,
    )
    coord_init = scheme.get_coord(0)
    cur_leaf = _build_single_leaf(dyp, param_vec, poly_basis, coord_init)

    # Seed fold from the initial reference segment
    init_pidx, _ = prn.prune_funcs.resolve(cur_leaf, coord_init, coord_init, coord_init)
    fold_seg0 = prn.prune_funcs.load(dyp.fold, ref_seg)
    cur_fold = prn.load_func(fold_seg0, init_pidx)
    init_score = float(prn.prune_funcs.score(cur_fold)[0])

    n_levels = dyp.nsegments
    levels = np.arange(n_levels, dtype=np.int64)
    seg_indices = np.empty(n_levels, dtype=np.int64)
    scores = np.empty(n_levels, dtype=np.float64)
    param_indices = np.empty((n_levels, init_pidx.shape[1]), dtype=np.int64)
    phase_shifts = np.empty(n_levels, dtype=np.float64)

    seg_indices[0] = ref_seg
    scores[0] = init_score
    param_indices[0] = init_pidx[0]
    phase_shifts[0] = 0.0

    orig = np.array([0], dtype=np.int64)
    for lvl in range(1, n_levels):
        seg_idx = scheme.get_segment_idx(lvl)
        coord_prev = scheme.get_previous_coord(lvl, use_moving_grid)
        coord_cur = scheme.get_current_coord(lvl, use_moving_grid)
        coord_next = scheme.get_coord(lvl)
        coord_add = scheme.get_segment_coord(lvl)

        if poly_basis == "chebyshev" and coord_cur != coord_prev:
            cur_leaf = cur_leaf.copy()
            cur_leaf[:, :-1] = transforms.shift_cheby_full(
                cur_leaf[:, :-1],
                coord_cur,
                coord_prev,
                dyp.cfg.tiling_strategy,
            )

        pidx, pshift = prn.prune_funcs.resolve(
            cur_leaf, coord_add, coord_cur, coord_init
        )
        fold_seg = prn.prune_funcs.load(dyp.fold, seg_idx)
        loaded = prn.load_func(fold_seg, pidx)
        cur_fold = prn.prune_funcs.shift_add(loaded, pshift, cur_fold, orig)
        score = float(prn.prune_funcs.score(cur_fold)[0])

        seg_indices[lvl] = seg_idx
        scores[lvl] = score
        param_indices[lvl] = pidx[0]
        phase_shifts[lvl] = float(pshift[0])

        cur_leaf = prn.prune_funcs.transform(cur_leaf, coord_next, coord_cur)

    return HypothesisTrace(
        ref_seg=ref_seg,
        levels=levels,
        seg_indices=seg_indices,
        scores=scores,
        param_indices=param_indices,
        phase_shifts=phase_shifts,
        final_fold=cur_fold[0].copy(),
        final_leaf=cur_leaf[0].copy(),
    )


def verify_resolve_stability(
    dyp: DynamicProgramming,
    param_vec: np.ndarray,
    *,
    ref_seg: int = 0,
    poly_basis: str = "taylor",
    use_moving_grid: bool = True,
    max_grid_step_tol: int = 1,
    max_phase_tol: float = 1.0,
    prn: Pruning | None = None,
    survivor_idx: int = 0,
) -> ResolveStabilityReport:
    """Verify chained-transform EP resolution stays within ``<= 1`` grid step of direct.

    Compares the discrete ``(param_idx, phase_shift)`` resolved after chaining
    ``transform`` through every EP tree level (or from a completed ``Pruning``
    run's backtracked integration path when ``prn`` is supplied) against direct
    resolution from the untransformed initial leaf at ``coord_init``.
    """
    prn_ref = Pruning(
        dyp=dyp,
        threshold_scheme=np.zeros(dyp.nsegments, dtype=np.float32),
        poly_basis=poly_basis,
        use_moving_grid=use_moving_grid,
    )
    if prn is not None:
        ref_seg = prn.scheme.ref_idx
        scheme = prn.scheme
        bt_steps = prn.trace_integration_path(survivor_idx)
        n_levels = len(bt_steps) + 1
        traced_pidx = np.zeros((n_levels, len(bt_steps[0].param_idx)), dtype=np.int64)
        traced_pshift = np.zeros(n_levels, dtype=np.float64)
        for step in bt_steps:
            traced_pidx[step.level] = step.param_idx
            traced_pshift[step.level] = float(step.phase_shift)
    else:
        trace = trace_ep_hypothesis(
            dyp,
            param_vec,
            ref_seg=ref_seg,
            poly_basis=poly_basis,
            use_moving_grid=use_moving_grid,
        )
        scheme = MiddleOutScheme(
            nsegments=dyp.nsegments,
            ref_idx=ref_seg,
            tsegment=dyp.tseg,
            stride=1,
        )
        n_levels = dyp.nsegments
        traced_pidx = trace.param_indices
        traced_pshift = trace.phase_shifts

    coord_init = scheme.get_coord(0)
    leaf_init = _build_single_leaf(dyp, param_vec, poly_basis, coord_init)

    nbins = float(dyp.cfg.nbins)
    pidx_diffs = np.zeros(n_levels, dtype=np.int64)
    pshift_diffs = np.zeros(n_levels, dtype=np.float64)

    for lvl in range(1, n_levels):
        coord_add = scheme.get_segment_coord(lvl)
        ref_pidx, ref_pshift = prn_ref.prune_funcs.resolve(
            leaf_init,
            coord_add,
            coord_init,
            coord_init,
        )
        pidx_diffs[lvl] = int(np.max(np.abs(traced_pidx[lvl] - ref_pidx[0])))
        raw_dp = abs(float(traced_pshift[lvl]) - float(ref_pshift[0])) % nbins
        pshift_diffs[lvl] = min(raw_dp, nbins - raw_dp)

    max_pidx = int(np.max(pidx_diffs))
    max_pshift = float(np.max(pshift_diffs))
    return ResolveStabilityReport(
        ref_seg=ref_seg,
        max_param_idx_diff=max_pidx,
        max_phase_shift_diff=max_pshift,
        param_idx_diffs=pidx_diffs,
        phase_shift_diffs=pshift_diffs,
        is_stable=(max_pidx <= max_grid_step_tol) and (max_pshift <= max_phase_tol),
    )


@dataclass(frozen=True, kw_only=True)
class MidTreeCheckpoint:
    """Non-destructive mid-tree checkpoint for eclipsing/transient tracks."""

    level: int
    n_segments_integrated: int
    t_start: float
    t_end: float
    segment_indices: np.ndarray
    scores: np.ndarray
    leaves: np.ndarray


@dataclass(frozen=True, kw_only=True)
class BranchFanoutReport:
    """Single-level child-branch fan-out inspection result from ``prune_suggestion``."""

    level: int
    seg_idx: int
    parent_leaf: np.ndarray
    child_leaves: np.ndarray
    child_origins: np.ndarray
    param_indices: np.ndarray
    phase_shifts: np.ndarray
    scores: np.ndarray
    surviving_mask: np.ndarray
    threshold: float


def prune_suggestion(
    dyp: DynamicProgramming,
    param_vec: np.ndarray,
    *,
    level: int = 1,
    ref_seg: int = 0,
    poly_basis: str = "taylor",
    use_moving_grid: bool = True,
    threshold: float = 0.0,
) -> BranchFanoutReport:
    """Inspect single-level child-branch fan-out for one EP hypothesis.

    Advances ``param_vec`` deterministically from ``ref_seg`` to ``level - 1``,
    then executes ``branch -> validate -> resolve -> load -> shift_add -> score``
    at ``level`` and returns all generated child branches with their scores and
    survival mask relative to ``threshold``.
    """
    from pyloki.utils import transforms  # noqa: PLC0415

    if not 1 <= level < dyp.nsegments:
        msg = f"level must be in [1, {dyp.nsegments - 1}], got {level}"
        raise ValueError(msg)

    prn = Pruning(
        dyp=dyp,
        threshold_scheme=np.zeros(dyp.nsegments, dtype=np.float32),
        poly_basis=poly_basis,
        use_moving_grid=use_moving_grid,
    )
    scheme = MiddleOutScheme(
        nsegments=dyp.nsegments,
        ref_idx=ref_seg,
        tsegment=dyp.tseg,
        stride=1,
    )
    coord_init = scheme.get_coord(0)
    cur_leaf = _build_single_leaf(dyp, param_vec, poly_basis, coord_init)

    init_pidx, _ = prn.prune_funcs.resolve(cur_leaf, coord_init, coord_init, coord_init)
    fold_seg0 = prn.prune_funcs.load(dyp.fold, ref_seg)
    cur_fold = prn.load_func(fold_seg0, init_pidx)

    orig0 = np.array([0], dtype=np.int64)
    for lvl in range(1, level):
        seg_i = scheme.get_segment_idx(lvl)
        c_prev = scheme.get_previous_coord(lvl, use_moving_grid)
        c_cur = scheme.get_current_coord(lvl, use_moving_grid)
        c_next = scheme.get_coord(lvl)
        c_add = scheme.get_segment_coord(lvl)
        if poly_basis == "chebyshev" and c_cur != c_prev:
            cur_leaf = cur_leaf.copy()
            cur_leaf[:, :-1] = transforms.shift_cheby_full(
                cur_leaf[:, :-1],
                c_cur,
                c_prev,
                dyp.cfg.tiling_strategy,
            )
        branched_i, _ = prn.prune_funcs.branch(cur_leaf, c_cur, c_prev)
        if len(branched_i) > 0:
            # Keep the child closest to the tracked parameter center so error bars
            # shrink consistently with the pruning tree level.
            diffs = branched_i[:, :-2, 0] - cur_leaf[0, :-2, 0]
            best_c = int(np.argmin(np.sum(diffs * diffs, axis=1)))
            cur_leaf = np.ascontiguousarray(branched_i[best_c : best_c + 1])
        pidx_i, pshift_i = prn.prune_funcs.resolve(cur_leaf, c_add, c_cur, coord_init)
        loaded_i = prn.load_func(prn.prune_funcs.load(dyp.fold, seg_i), pidx_i)
        cur_fold = prn.prune_funcs.shift_add(loaded_i, pshift_i, cur_fold, orig0)
        cur_leaf = prn.prune_funcs.transform(cur_leaf, c_next, c_cur)

    # Single-level fan-out at ``level``
    seg_idx = scheme.get_segment_idx(level)
    coord_prev = scheme.get_previous_coord(level, use_moving_grid)
    coord_cur = scheme.get_current_coord(level, use_moving_grid)
    coord_add = scheme.get_segment_coord(level)

    child_leaves, child_origins = prn.prune_funcs.branch(
        cur_leaf,
        coord_cur,
        coord_prev,
    )
    child_leaves, child_origins = prn.prune_funcs.validate(
        child_leaves,
        child_origins,
        coord_cur,
    )
    if len(child_leaves) == 0:
        return BranchFanoutReport(
            level=level,
            seg_idx=seg_idx,
            parent_leaf=cur_leaf[0].copy(),
            child_leaves=child_leaves,
            child_origins=child_origins,
            param_indices=np.empty((0, init_pidx.shape[1]), dtype=np.int64),
            phase_shifts=np.empty(0, dtype=np.float64),
            scores=np.empty(0, dtype=np.float32),
            surviving_mask=np.empty(0, dtype=bool),
            threshold=float(threshold),
        )

    pidx, pshift = prn.prune_funcs.resolve(
        child_leaves,
        coord_add,
        coord_cur,
        coord_init,
    )
    fold_seg = prn.prune_funcs.load(dyp.fold, seg_idx)
    loaded = prn.load_func(fold_seg, pidx)
    combined = prn.prune_funcs.shift_add(loaded, pshift, cur_fold, child_origins)
    scores = np.asarray(prn.prune_funcs.score(combined), dtype=np.float32)
    return BranchFanoutReport(
        level=level,
        seg_idx=seg_idx,
        parent_leaf=cur_leaf[0].copy(),
        child_leaves=np.asarray(child_leaves, dtype=np.float64),
        child_origins=np.asarray(child_origins, dtype=np.int64),
        param_indices=np.asarray(pidx, dtype=np.int64),
        phase_shifts=np.asarray(pshift, dtype=np.float64),
        scores=scores,
        surviving_mask=scores >= float(threshold),
        threshold=float(threshold),
    )
