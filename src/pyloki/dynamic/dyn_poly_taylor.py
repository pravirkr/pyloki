from __future__ import annotations

from typing import TYPE_CHECKING, Self

import numpy as np
from numba import njit, typed, types
from numba.experimental import structref
from numba.extending import overload_method

from pyloki.core import common, taylor
from pyloki.detection import scoring
from pyloki.utils.world_tree import WorldTree, WorldTreeComplex

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyloki.config import PulsarSearchConfig


@structref.register
class PrunePolyTaylorDPFunctsTemplate(types.StructRef):
    pass


@structref.register
class PrunePolyTaylorComplexDPFunctsTemplate(types.StructRef):
    pass


class PrunePolyTaylorDPFuncts(structref.StructRefProxy):
    def __new__(
        cls,
        param_arr: list[np.ndarray],
        dparams: np.ndarray,
        param_grid_count_init: np.ndarray,
        tseg_ffa: float,
        cfg: PulsarSearchConfig,
        use_moving_grid: bool = True,
    ) -> Self:
        """Create a new instance of PrunePolyTaylorDPFuncts."""
        return prune_poly_taylor_dp_functs_init(
            typed.List(param_arr),
            dparams,
            param_grid_count_init,
            tseg_ffa,
            cfg.nbins,
            cfg.eta,
            cfg.param_limits,
            cfg.bseg_brute,
            cfg.score_widths,
            cfg.prune_poly_order,
            cfg.branch_max,
            cfg.tiling_strategy,
            use_moving_grid,
            getattr(cfg, "score_mode_id", scoring.SCORE_MODE_BOXCAR),
            getattr(cfg, "score_n_harmonics", 16),
            getattr(cfg, "kadane_biases", scoring.generate_kadane_biases(cfg.nbins)),
        )

    def load(self, fold: np.ndarray, seg_idx: int) -> np.ndarray:
        return load_func(self, fold, seg_idx)

    def seed(
        self,
        fold_segment: np.ndarray,
        coord_init: tuple[float, float],
    ) -> WorldTree:
        return seed_func(self, fold_segment, coord_init)

    def branch(
        self,
        leaves_batch: np.ndarray,
        coord_cur: tuple[float, float],
        coord_prev: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return branch_func(self, leaves_batch, coord_cur, coord_prev)

    def validate(
        self,
        leaves_batch: np.ndarray,
        leaves_origins: np.ndarray,
        coord_cur: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return validate_func(self, leaves_batch, leaves_origins, coord_cur)

    def get_validation_params(
        self,
        coord_add: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        return get_validation_params_func(self, coord_add)

    def resolve(
        self,
        leaves_batch: np.ndarray,
        coord_add: tuple[float, float],
        coord_cur: tuple[float, float],
        coord_init: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return resolve_func(self, leaves_batch, coord_add, coord_cur, coord_init)

    def shift_add(
        self,
        segment_batch: np.ndarray,
        shift_batch: np.ndarray,
        folds: np.ndarray,
        isuggest_batch: np.ndarray,
    ) -> np.ndarray:
        return shift_add_func(
            self,
            segment_batch,
            shift_batch,
            folds,
            isuggest_batch,
        )

    def score(self, combined_res_batch: np.ndarray) -> np.ndarray:
        return score_func(self, combined_res_batch)

    def transform(
        self,
        leaves_batch: np.ndarray,
        coord_next: tuple[float, float],
        coord_cur: tuple[float, float],
    ) -> np.ndarray:
        return transform_func(self, leaves_batch, coord_next, coord_cur)

    def get_transform_matrix(
        self,
        coord_next: tuple[float, float],
        coord_prev: tuple[float, float],
    ) -> np.ndarray:
        return get_transform_matrix_func(self, coord_next, coord_prev)

    def pack(self, data: np.ndarray) -> np.ndarray:
        return pack_func(self, data)

    def ascend(
        self,
        world_tree: WorldTree,
        dyp_folds: np.ndarray,
        load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        idx_segments: np.ndarray,
        coord_segments: np.ndarray,
        coord_cur: tuple[float, float],
        coord_init: tuple[float, float],
        batch_size: int,
    ) -> None:
        return ascend_func(
            self,
            world_tree,
            dyp_folds,
            load_func,
            idx_segments,
            coord_segments,
            coord_cur,
            coord_init,
            batch_size,
        )

    def report(
        self,
        leaves_batch: np.ndarray,
        coord_report: tuple[float, float],
        coord_end: tuple[float, float],
    ) -> np.ndarray:
        return report_func(self, leaves_batch, coord_report, coord_end)


class PrunePolyTaylorComplexDPFuncts(structref.StructRefProxy):
    def __new__(
        cls,
        param_arr: list[np.ndarray],
        dparams: np.ndarray,
        param_grid_count_init: np.ndarray,
        tseg_ffa: float,
        cfg: PulsarSearchConfig,
        use_moving_grid: bool = True,
    ) -> Self:
        """Create a new instance of PrunePolyTaylorComplexDPFuncts."""
        return prune_poly_taylor_complex_dp_functs_init(
            typed.List(param_arr),
            dparams,
            param_grid_count_init,
            tseg_ffa,
            cfg.nbins,
            cfg.eta,
            cfg.param_limits,
            cfg.bseg_brute,
            cfg.score_widths,
            cfg.prune_poly_order,
            cfg.branch_max,
            cfg.tiling_strategy,
            use_moving_grid,
            getattr(cfg, "score_mode_id", scoring.SCORE_MODE_BOXCAR),
            getattr(cfg, "score_n_harmonics", 16),
            getattr(cfg, "kadane_biases", scoring.generate_kadane_biases(cfg.nbins)),
        )

    def load(self, fold: np.ndarray, seg_idx: int) -> np.ndarray:
        return load_func(self, fold, seg_idx)

    def seed(
        self,
        fold_segment: np.ndarray,
        coord_init: tuple[float, float],
    ) -> WorldTreeComplex:
        return seed_complex_func(self, fold_segment, coord_init)

    def branch(
        self,
        leaves_batch: np.ndarray,
        coord_cur: tuple[float, float],
        coord_prev: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return branch_func(self, leaves_batch, coord_cur, coord_prev)

    def validate(
        self,
        leaves_batch: np.ndarray,
        leaves_origins: np.ndarray,
        coord_cur: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return validate_func(self, leaves_batch, leaves_origins, coord_cur)

    def get_validation_params(
        self,
        coord_add: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        return get_validation_params_func(self, coord_add)

    def resolve(
        self,
        leaves_batch: np.ndarray,
        coord_add: tuple[float, float],
        coord_cur: tuple[float, float],
        coord_init: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return resolve_func(self, leaves_batch, coord_add, coord_cur, coord_init)

    def shift_add(
        self,
        segment_batch: np.ndarray,
        shift_batch: np.ndarray,
        folds: np.ndarray,
        isuggest_batch: np.ndarray,
    ) -> np.ndarray:
        return shift_add_complex_func(
            self,
            segment_batch,
            shift_batch,
            folds,
            isuggest_batch,
        )

    def score(self, batch_combined_res: np.ndarray) -> np.ndarray:
        return score_complex_func(self, batch_combined_res)

    def transform(
        self,
        leaves_batch: np.ndarray,
        coord_next: tuple[float, float],
        coord_cur: tuple[float, float],
    ) -> np.ndarray:
        return transform_func(self, leaves_batch, coord_next, coord_cur)

    def get_transform_matrix(
        self,
        coord_next: tuple[float, float],
        coord_prev: tuple[float, float],
    ) -> np.ndarray:
        return get_transform_matrix_func(self, coord_next, coord_prev)

    def pack(self, data: np.ndarray) -> np.ndarray:
        return pack_func(self, data)

    def ascend(
        self,
        world_tree: WorldTreeComplex,
        dyp_folds: np.ndarray,
        load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        idx_segments: np.ndarray,
        coord_segments: np.ndarray,
        coord_cur: tuple[float, float],
        coord_init: tuple[float, float],
        batch_size: int,
    ) -> None:
        return ascend_complex_func(
            self,
            world_tree,
            dyp_folds,
            load_func,
            idx_segments,
            coord_segments,
            coord_cur,
            coord_init,
            batch_size,
        )

    def report(
        self,
        leaves_batch: np.ndarray,
        coord_report: tuple[float, float],
        coord_end: tuple[float, float],
    ) -> np.ndarray:
        return report_func(self, leaves_batch, coord_report, coord_end)


fields_prune_poly_taylor_dp_funcs = [
    ("param_arr", types.ListType(types.Array(types.f8, 1, "C"))),
    ("dparams", types.f8[::1]),
    ("param_grid_count_init", types.i8[::1]),
    ("tseg_ffa", types.f8),
    ("nbins", types.int64),
    ("eta", types.f8),
    ("param_limits", types.f8[:, ::1]),
    ("bseg_brute", types.int64),
    ("score_widths", types.i8[::1]),
    ("poly_order", types.i8),
    ("branch_max", types.i8),
    ("tiling_strategy", types.unicode_type),
    ("use_moving_grid", types.bool_),
    ("score_mode_id", types.i8),
    ("score_n_harmonics", types.i8),
    ("kadane_biases", types.f4[::1]),
]

structref.define_boxing(PrunePolyTaylorDPFunctsTemplate, PrunePolyTaylorDPFuncts)
PrunePolyTaylorDPFunctsType = PrunePolyTaylorDPFunctsTemplate(
    fields_prune_poly_taylor_dp_funcs,
)

structref.define_boxing(
    PrunePolyTaylorComplexDPFunctsTemplate,
    PrunePolyTaylorComplexDPFuncts,
)
PrunePolyTaylorComplexDPFunctsType = PrunePolyTaylorComplexDPFunctsTemplate(
    fields_prune_poly_taylor_dp_funcs,
)


@njit(cache=True, fastmath=True)
def prune_poly_taylor_dp_functs_init(
    param_arr: list[np.ndarray],
    dparams: np.ndarray,
    param_grid_count_init: np.ndarray,
    tseg_ffa: float,
    nbins: int,
    eta: float,
    param_limits: np.ndarray,
    bseg_brute: int,
    score_widths: np.ndarray,
    poly_order: int,
    branch_max: int,
    tiling_strategy: str,
    use_moving_grid: bool,
    score_mode_id: int,
    score_n_harmonics: int,
    kadane_biases: np.ndarray,
) -> PrunePolyTaylorDPFuncts:
    """Initialize the PrunePolyTaylorDPFuncts object."""
    self = structref.new(PrunePolyTaylorDPFunctsType)  # ty: ignore[missing-argument]
    self.param_arr = typed.List(param_arr)
    self.dparams = dparams
    self.param_grid_count_init = param_grid_count_init
    self.tseg_ffa = tseg_ffa
    self.nbins = nbins
    self.eta = eta
    self.param_limits = param_limits
    self.bseg_brute = bseg_brute
    self.score_widths = score_widths
    self.poly_order = poly_order
    self.branch_max = branch_max
    self.tiling_strategy = tiling_strategy
    self.use_moving_grid = use_moving_grid
    self.score_mode_id = score_mode_id
    self.score_n_harmonics = score_n_harmonics
    self.kadane_biases = kadane_biases
    return self


@njit(cache=True, fastmath=True)
def prune_poly_taylor_complex_dp_functs_init(
    param_arr: list[np.ndarray],
    dparams: np.ndarray,
    param_grid_count_init: np.ndarray,
    tseg_ffa: float,
    nbins: int,
    eta: float,
    param_limits: np.ndarray,
    bseg_brute: int,
    score_widths: np.ndarray,
    poly_order: int,
    branch_max: int,
    tiling_strategy: str,
    use_moving_grid: bool,
    score_mode_id: int,
    score_n_harmonics: int,
    kadane_biases: np.ndarray,
) -> PrunePolyTaylorComplexDPFuncts:
    """Initialize the PrunePolyTaylorComplexDPFuncts object."""
    self = structref.new(PrunePolyTaylorComplexDPFunctsType)  # ty: ignore[missing-argument]
    self.param_arr = typed.List(param_arr)
    self.dparams = dparams
    self.param_grid_count_init = param_grid_count_init
    self.tseg_ffa = tseg_ffa
    self.nbins = nbins
    self.eta = eta
    self.param_limits = param_limits
    self.bseg_brute = bseg_brute
    self.score_widths = score_widths
    self.poly_order = poly_order
    self.branch_max = branch_max
    self.tiling_strategy = tiling_strategy
    self.use_moving_grid = use_moving_grid
    self.score_mode_id = score_mode_id
    self.score_n_harmonics = score_n_harmonics
    self.kadane_biases = kadane_biases
    return self


@njit(cache=True, fastmath=True)
def load_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    fold: np.ndarray,
    seg_idx: int,
) -> np.ndarray:
    return fold[seg_idx]


@njit(cache=True, fastmath=True)
def seed_func(
    self: PrunePolyTaylorDPFuncts,
    fold_segment: np.ndarray,
    coord_init: tuple[float, float],
) -> WorldTree:
    """Generate a Taylor World Tree from a fold segment."""
    leaves = taylor.poly_taylor_seed(
        self.param_arr,
        self.dparams,
        self.poly_order,
        coord_init,
    )
    n_leaves = len(leaves)
    folds = fold_segment.reshape((n_leaves, *fold_segment.shape[-2:]))
    scores = np.zeros(n_leaves, dtype=np.float32)
    scores = self.score(folds)
    backtracks = np.zeros((n_leaves, self.poly_order + 2), dtype=np.int32)
    return WorldTree(leaves, folds, scores, backtracks)


@njit(cache=True, fastmath=True)
def seed_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    fold_segment: np.ndarray,
    coord_init: tuple[float, float],
) -> WorldTreeComplex:
    leaves = taylor.poly_taylor_seed(
        self.param_arr,
        self.dparams,
        self.poly_order,
        coord_init,
    )
    n_leaves = len(leaves)
    folds = fold_segment.reshape((n_leaves, *fold_segment.shape[-2:]))
    scores = np.zeros(n_leaves, dtype=np.float32)
    scores = self.score(folds)
    backtracks = np.zeros((n_leaves, self.poly_order + 2), dtype=np.int32)
    return WorldTreeComplex(leaves, folds, scores, backtracks)


@njit(cache=True, fastmath=True)
def branch_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    coord_cur: tuple[float, float],
    coord_prev: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    # Pass coord_cur for moving grid, coord_cur_fixed for fixed grid
    return taylor.poly_taylor_branch_batch(
        leaves_batch,
        coord_cur,
        self.nbins,
        self.eta,
        self.poly_order,
        self.branch_max,
    )


@njit(cache=True, fastmath=True)
def validate_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    leaves_origins: np.ndarray,
    coord_cur: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    return leaves_batch, leaves_origins


@njit(cache=True, fastmath=True)
def get_validation_params_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    coord_add: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, float]:
    return common.get_validation_params(coord_add)


@njit(cache=True, fastmath=True)
def resolve_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    coord_add: tuple[float, float],
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    if self.use_moving_grid:
        return taylor.poly_taylor_resolve_batch(
            leaves_batch,
            coord_add,
            coord_cur,
            coord_init,
            self.param_grid_count_init,
            self.param_limits,
            self.nbins,
        )
    return taylor.poly_taylor_fixed_resolve_batch(
        leaves_batch,
        coord_add,
        coord_init,
        self.param_grid_count_init,
        self.param_limits,
        self.nbins,
    )


@njit(cache=True, fastmath=True)
def shift_add_func(
    self: PrunePolyTaylorDPFuncts,
    segment_batch: np.ndarray,
    shift_batch: np.ndarray,
    folds: np.ndarray,
    isuggest_batch: np.ndarray,
) -> np.ndarray:
    return common.shift_add_batch(segment_batch, shift_batch, folds, isuggest_batch)


@njit(cache=True, fastmath=True)
def shift_add_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    segment_batch: np.ndarray,
    shift_batch: np.ndarray,
    folds: np.ndarray,
    isuggest_batch: np.ndarray,
) -> np.ndarray:
    return common.shift_add_complex_batch(
        segment_batch,
        shift_batch,
        folds,
        isuggest_batch,
    )


@njit(cache=True, fastmath=True)
def score_func(
    self: PrunePolyTaylorDPFuncts,
    combined_res_batch: np.ndarray,
) -> np.ndarray:
    return scoring.score_batch_ev_njit(
        combined_res_batch,
        self.score_widths,
        self.score_mode_id,
        self.score_n_harmonics,
        self.kadane_biases,
    )


@njit(cache=True, fastmath=True)
def score_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    combined_res_batch: np.ndarray,
) -> np.ndarray:
    return scoring.score_batch_ev_complex_njit(
        combined_res_batch,
        self.score_widths,
        self.score_mode_id,
        self.score_n_harmonics,
        self.kadane_biases,
    )


@njit(cache=True, fastmath=True)
def transform_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    coord_next: tuple[float, float],
    coord_cur: tuple[float, float],
) -> np.ndarray:
    if self.use_moving_grid:
        return taylor.poly_taylor_transform_batch(
            leaves_batch,
            coord_next,
            coord_cur,
            self.tiling_strategy,
        )
    return leaves_batch


@njit(cache=True, fastmath=True)
def get_transform_matrix_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    coord_next: tuple[float, float],
    coord_prev: tuple[float, float],
) -> np.ndarray:
    return common.get_trans_matrix(coord_next, coord_prev)


@njit(cache=True, fastmath=True)
def pack_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    data: np.ndarray,
) -> np.ndarray:
    return common.pack(data)


@njit(cache=True, fastmath=True)
def ascend_func(
    self: PrunePolyTaylorDPFuncts,
    world_tree: WorldTree,
    dyp_folds: np.ndarray,
    load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    idx_segments: np.ndarray,
    coord_segments: np.ndarray,
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
    batch_size: int,
) -> None:
    n_leaves = world_tree.valid_size
    if n_leaves <= 0:
        return
    # Copy the scores to the scores_ep
    world_tree.scores_ep[:n_leaves] = world_tree.scores[:n_leaves]
    batch_size = max(1, min(batch_size, n_leaves))
    # Loop over branches in batches
    for i_batch_start in range(0, n_leaves, batch_size):
        i_batch_end = min(i_batch_start + batch_size, n_leaves)
        batch_leaves = world_tree.leaves[i_batch_start:i_batch_end]
        param_idx_arr, relative_phase_arr = taylor.poly_taylor_ascend_resolve_batch(
            batch_leaves,
            coord_segments,
            coord_cur,
            coord_init,
            self.param_grid_count_init,
            self.param_limits,
            self.nbins,
        )
        batch_combined_res = common.shift_add_ascend_batch(
            dyp_folds,
            load_func,
            idx_segments,
            param_idx_arr,
            relative_phase_arr,
        )
        batch_scores = scoring.score_batch_ev_njit(
            batch_combined_res,
            self.score_widths,
            self.score_mode_id,
            self.score_n_harmonics,
            self.kadane_biases,
        )
        world_tree.folds[i_batch_start:i_batch_end] = batch_combined_res
        world_tree.scores[i_batch_start:i_batch_end] = batch_scores


@njit(cache=True, fastmath=True)
def ascend_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    world_tree: WorldTreeComplex,
    dyp_folds: np.ndarray,
    load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    idx_segments: np.ndarray,
    coord_segments: np.ndarray,
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
    batch_size: int,
) -> None:
    n_leaves = world_tree.valid_size
    if n_leaves <= 0:
        return
    # Copy the scores to the scores_ep
    world_tree.scores_ep[:n_leaves] = world_tree.scores[:n_leaves]
    batch_size = max(1, min(batch_size, n_leaves))
    # Loop over branches in batches
    for i_batch_start in range(0, n_leaves, batch_size):
        i_batch_end = min(i_batch_start + batch_size, n_leaves)
        batch_leaves = world_tree.leaves[i_batch_start:i_batch_end]
        param_idx_arr, relative_phase_arr = taylor.poly_taylor_ascend_resolve_batch(
            batch_leaves,
            coord_segments,
            coord_cur,
            coord_init,
            self.param_grid_count_init,
            self.param_limits,
            self.nbins,
        )
        batch_combined_res = common.shift_add_ascend_complex_batch(
            dyp_folds,
            load_func,
            idx_segments,
            param_idx_arr,
            relative_phase_arr,
        )
        batch_scores = scoring.score_batch_ev_complex_njit(
            batch_combined_res,
            self.score_widths,
            self.score_mode_id,
            self.score_n_harmonics,
            self.kadane_biases,
        )
        world_tree.folds[i_batch_start:i_batch_end] = batch_combined_res
        world_tree.scores[i_batch_start:i_batch_end] = batch_scores


@njit(cache=True, fastmath=True)
def report_func(
    self: PrunePolyTaylorDPFuncts | PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    coord_report: tuple[float, float],
    coord_end: tuple[float, float],
) -> np.ndarray:
    if not self.use_moving_grid:
        # Shift to the middle of the segment
        leaves_batch = taylor.poly_taylor_transform_batch(
            leaves_batch,
            coord_report,
            coord_end,
            self.tiling_strategy,
        )
    return taylor.poly_taylor_report_batch(leaves_batch)


@overload_method(PrunePolyTaylorDPFunctsTemplate, "load")
def ol_load_func(
    self: PrunePolyTaylorDPFuncts,
    fold: np.ndarray,
    seg_idx: int,
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        fold: np.ndarray,
        seg_idx: int,
    ) -> np.ndarray:
        return load_func(self, fold, seg_idx)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "seed")
def ol_seed_func(
    self: PrunePolyTaylorDPFuncts,
    fold_segment: np.ndarray,
    coord_init: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        fold_segment: np.ndarray,
        coord_init: tuple[float, float],
    ) -> WorldTree:
        return seed_func(self, fold_segment, coord_init)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "branch")
def ol_branch_func(
    self: PrunePolyTaylorDPFuncts,
    leaves_batch: np.ndarray,
    coord_cur: tuple[float, float],
    coord_prev: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        leaves_batch: np.ndarray,
        coord_cur: tuple[float, float],
        coord_prev: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return branch_func(self, leaves_batch, coord_cur, coord_prev)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "validate")
def ol_validate_func(
    self: PrunePolyTaylorDPFuncts,
    leaves_batch: np.ndarray,
    leaves_origins: np.ndarray,
    coord_cur: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        leaves_batch: np.ndarray,
        leaves_origins: np.ndarray,
        coord_cur: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return validate_func(self, leaves_batch, leaves_origins, coord_cur)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "get_validation_params")
def ol_get_validation_params_func(
    self: PrunePolyTaylorDPFuncts,
    coord_add: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        coord_add: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        return get_validation_params_func(self, coord_add)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "resolve")
def ol_resolve_func(
    self: PrunePolyTaylorDPFuncts,
    leaves_batch: np.ndarray,
    coord_add: tuple[float, float],
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        leaves_batch: np.ndarray,
        coord_add: tuple[float, float],
        coord_cur: tuple[float, float],
        coord_init: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return resolve_func(self, leaves_batch, coord_add, coord_cur, coord_init)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "shift_add")
def ol_shift_add_func(
    self: PrunePolyTaylorDPFuncts,
    segment_batch: np.ndarray,
    shift_batch: np.ndarray,
    folds: np.ndarray,
    isuggest_batch: np.ndarray,
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        segment_batch: np.ndarray,
        shift_batch: np.ndarray,
        folds: np.ndarray,
        isuggest_batch: np.ndarray,
    ) -> np.ndarray:
        return shift_add_func(self, segment_batch, shift_batch, folds, isuggest_batch)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "score")
def ol_score_func(
    self: PrunePolyTaylorDPFuncts,
    combined_res_batch: np.ndarray,
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        combined_res_batch: np.ndarray,
    ) -> np.ndarray:
        return score_func(self, combined_res_batch)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "transform")
def ol_transform_func(
    self: PrunePolyTaylorDPFuncts,
    leaves_batch: np.ndarray,
    coord_next: tuple[float, float],
    coord_cur: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        leaves_batch: np.ndarray,
        coord_next: tuple[float, float],
        coord_cur: tuple[float, float],
    ) -> np.ndarray:
        return transform_func(self, leaves_batch, coord_next, coord_cur)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "get_transform_matrix")
def ol_get_transform_matrix_func(
    self: PrunePolyTaylorDPFuncts,
    coord_next: tuple[float, float],
    coord_prev: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        coord_next: tuple[float, float],
        coord_prev: tuple[float, float],
    ) -> np.ndarray:
        return get_transform_matrix_func(self, coord_next, coord_prev)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "pack")
def ol_pack_func(self: PrunePolyTaylorDPFuncts, data: np.ndarray) -> types.FunctionType:
    def impl(self: PrunePolyTaylorDPFuncts, data: np.ndarray) -> np.ndarray:
        return pack_func(self, data)

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "ascend")
def ol_ascend_func(
    self: PrunePolyTaylorDPFuncts,
    world_tree: WorldTree,
    dyp_folds: np.ndarray,
    load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    idx_segments: np.ndarray,
    coord_segments: np.ndarray,
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
    batch_size: int,
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        world_tree: WorldTree,
        dyp_folds: np.ndarray,
        load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        idx_segments: np.ndarray,
        coord_segments: np.ndarray,
        coord_cur: tuple[float, float],
        coord_init: tuple[float, float],
        batch_size: int,
    ) -> None:
        return ascend_func(
            self,
            world_tree,
            dyp_folds,
            load_func,
            idx_segments,
            coord_segments,
            coord_cur,
            coord_init,
            batch_size,
        )

    return impl


@overload_method(PrunePolyTaylorDPFunctsTemplate, "report")
def ol_report_func(
    self: PrunePolyTaylorDPFuncts,
    leaves: np.ndarray,
    coord_report: tuple[float, float],
    coord_end: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorDPFuncts,
        leaves: np.ndarray,
        coord_report: tuple[float, float],
        coord_end: tuple[float, float],
    ) -> np.ndarray:
        return report_func(self, leaves, coord_report, coord_end)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "load")
def ol_load_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    fold: np.ndarray,
    seg_idx: int,
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        fold: np.ndarray,
        seg_idx: int,
    ) -> np.ndarray:
        return load_func(self, fold, seg_idx)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "seed")
def ol_seed_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    fold_segment: np.ndarray,
    coord_init: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        fold_segment: np.ndarray,
        coord_init: tuple[float, float],
    ) -> WorldTreeComplex:
        return seed_complex_func(self, fold_segment, coord_init)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "branch")
def ol_branch_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    coord_cur: tuple[float, float],
    coord_prev: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        leaves_batch: np.ndarray,
        coord_cur: tuple[float, float],
        coord_prev: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return branch_func(self, leaves_batch, coord_cur, coord_prev)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "validate")
def ol_validate_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    leaves_origins: np.ndarray,
    coord_cur: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        leaves_batch: np.ndarray,
        leaves_origins: np.ndarray,
        coord_cur: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return validate_func(self, leaves_batch, leaves_origins, coord_cur)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "get_validation_params")
def ol_get_validation_params_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    coord_add: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        coord_add: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        return get_validation_params_func(self, coord_add)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "resolve")
def ol_resolve_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    coord_add: tuple[float, float],
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        leaves_batch: np.ndarray,
        coord_add: tuple[float, float],
        coord_cur: tuple[float, float],
        coord_init: tuple[float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        return resolve_func(self, leaves_batch, coord_add, coord_cur, coord_init)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "shift_add")
def ol_shift_add_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    segment_batch: np.ndarray,
    shift_batch: np.ndarray,
    folds: np.ndarray,
    isuggest_batch: np.ndarray,
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        segment_batch: np.ndarray,
        shift_batch: np.ndarray,
        folds: np.ndarray,
        isuggest_batch: np.ndarray,
    ) -> np.ndarray:
        return shift_add_complex_func(
            self,
            segment_batch,
            shift_batch,
            folds,
            isuggest_batch,
        )

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "score")
def ol_score_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    combined_res_batch: np.ndarray,
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        combined_res_batch: np.ndarray,
    ) -> np.ndarray:
        return score_complex_func(self, combined_res_batch)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "transform")
def ol_transform_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    coord_next: tuple[float, float],
    coord_cur: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        leaves_batch: np.ndarray,
        coord_next: tuple[float, float],
        coord_cur: tuple[float, float],
    ) -> np.ndarray:
        return transform_func(self, leaves_batch, coord_next, coord_cur)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "get_transform_matrix")
def ol_get_transform_matrix_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    coord_next: tuple[float, float],
    coord_prev: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        coord_next: tuple[float, float],
        coord_prev: tuple[float, float],
    ) -> np.ndarray:
        return get_transform_matrix_func(self, coord_next, coord_prev)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "pack")
def ol_pack_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    data: np.ndarray,
) -> types.FunctionType:
    def impl(self: PrunePolyTaylorComplexDPFuncts, data: np.ndarray) -> np.ndarray:
        return pack_func(self, data)

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "ascend")
def ol_ascend_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    world_tree: WorldTreeComplex,
    dyp_folds: np.ndarray,
    load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    idx_segments: np.ndarray,
    coord_segments: np.ndarray,
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
    batch_size: int,
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        world_tree: WorldTreeComplex,
        dyp_folds: np.ndarray,
        load_func: Callable[[np.ndarray, np.ndarray], np.ndarray],
        idx_segments: np.ndarray,
        coord_segments: np.ndarray,
        coord_cur: tuple[float, float],
        coord_init: tuple[float, float],
        batch_size: int,
    ) -> None:
        return ascend_complex_func(
            self,
            world_tree,
            dyp_folds,
            load_func,
            idx_segments,
            coord_segments,
            coord_cur,
            coord_init,
            batch_size,
        )

    return impl


@overload_method(PrunePolyTaylorComplexDPFunctsTemplate, "report")
def ol_report_complex_func(
    self: PrunePolyTaylorComplexDPFuncts,
    leaves_batch: np.ndarray,
    coord_report: tuple[float, float],
    coord_end: tuple[float, float],
) -> types.FunctionType:
    def impl(
        self: PrunePolyTaylorComplexDPFuncts,
        leaves_batch: np.ndarray,
        coord_report: tuple[float, float],
        coord_end: tuple[float, float],
    ) -> np.ndarray:
        return report_func(self, leaves_batch, coord_report, coord_end)

    return impl
