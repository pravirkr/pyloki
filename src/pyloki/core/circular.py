from __future__ import annotations

import math

import numpy as np
from numba import njit

from pyloki.utils import np_utils, psr_utils, transforms
from pyloki.utils.misc import BRANCH_SHIFT_REL_TOL, C_VAL, FLOAT_EPSILON
from pyloki.utils.snail import MiddleOutScheme


@njit(cache=True, fastmath=True)
def get_circ_mask(
    crackle: np.ndarray,
    snap: np.ndarray,
    dsnap: np.ndarray,
    jerk: np.ndarray,
    djerk: np.ndarray,
    accel: np.ndarray,
    daccel: np.ndarray,
    propagator_significance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify Taylor grid cells as circular orbital motion.

    Parameters
    ----------
    crackle : array
        Fifth derivative (d5).
    dcrackle : array
        Uncertainty in crackle.
    snap : array
        Fourth derivative (d4).
    dsnap : array
        Uncertainty in snap.
    jerk : array
        Third derivative (d3).
    accel : array
        Second derivative (d2).
    propagator_significance : float
        Minimum significance level for the propagator. Gatekeeping the
        circular classification. Ideally should be greater than 2.

    Returns
    -------
    idx_circular_snap : ndarray
        Indices of cells where circular motion is detected using the
        snap-accel relation.
    idx_circular_crackle : ndarray
        Indices of cells where circular motion is detected using the
        crackle-jerk fallback relation.
    idx_taylor : ndarray
        Indices of cells not consistent with circular motion.
    """
    # Determine whether snap, jerk, and accel are significantly measured
    is_sig_snap = np.abs(snap) > (propagator_significance * dsnap)
    is_sig_accel = np.abs(accel) > (propagator_significance * daccel)
    is_sig_jerk = np.abs(jerk) > (propagator_significance * djerk)

    # Snap-Dominated Region (Standard)
    # We check if implied Omega is physical (-d4/d2 > 0)
    is_physical_snap = (-snap * accel) > 0
    mask_circular_snap = is_sig_snap & is_sig_accel & is_physical_snap

    # Crackle-Dominated Region (The Hole)
    # Condition: snap-accel system is degenerate (both near zero) or unphysical,
    # but crackle-jerk is significant and physical.
    is_physical_crackle = (-crackle * jerk) > 0
    mask_circular_crackle = ~mask_circular_snap & is_sig_jerk & is_physical_crackle

    # Taylor Region (Noise / Unresolved)
    # Everything that isn't a confident circular candidate
    mask_taylor = ~(mask_circular_snap | mask_circular_crackle)

    idx_circular_snap = np.flatnonzero(mask_circular_snap)
    idx_circular_crackle = np.flatnonzero(mask_circular_crackle)
    idx_taylor = np.flatnonzero(mask_taylor)

    return idx_circular_snap, idx_circular_crackle, idx_taylor


@njit(cache=True, fastmath=True)
def circ_validate_batch(
    snap: np.ndarray,
    dsnap: np.ndarray,
    accel: np.ndarray,
    daccel: np.ndarray,
    p_orb_min: float,
    x_mass_const: float,
    validation_significance: float = 5.0,
) -> np.ndarray:
    """Conservative pruning of cells that can never become circular.

    Hole region (where snap inference is impossible) is always preserved
    because crackle may later classify those cells as circular.
    """
    omega_max_sq = (2 * np.pi / p_orb_min) ** 2

    # Classification (for gatekeeping)
    is_sig_snap = np.abs(snap) > (validation_significance * dsnap)
    is_sig_accel = np.abs(accel) > (validation_significance * daccel)

    # Region where snap is significant but sign is WRONG — definitely non-circular
    is_physical_snap = (-snap * accel) > 0.0
    snap_unphysical = is_sig_snap & is_sig_accel & ~is_physical_snap
    # Region where omega_sq is well-defined and positive
    snap_region = is_sig_snap & is_sig_accel & is_physical_snap

    # Start: keep everything
    mask_keep = np.ones(len(snap), dtype=np.bool_)
    # Kill the unphysical ones outright
    mask_keep[snap_unphysical] = False
    # Inside snap_region, apply physical validity checks, we never validate in hole
    if np.any(snap_region):
        idx = np.flatnonzero(snap_region)
        omega_sq = -snap[idx] / accel[idx]  # guaranteed > 0 here
        limit_accel = x_mass_const * (omega_sq ** (2.0 / 3.0))

        valid_omega = omega_sq <= omega_max_sq
        # |d2| < x * omega^(4/3)
        valid_accel = np.abs(accel[idx]) <= limit_accel
        # Never check jerk here - we do not want too stringent of a check here
        mask_keep[idx] = valid_omega & valid_accel
    return np.flatnonzero(mask_keep)


@njit(cache=True, fastmath=True)
def get_circ_taylor_mask(
    leaves_batch: np.ndarray,
    propagator_significance: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a robust mask to identify circular orbit candidates.

    Filters out physically implausible and numerically unstable orbits.

    Parameters
    ----------
    leaves_batch : np.ndarray
        Shape (n_batch, nparams + 2, 2)
    propagator_significance: float
        Minimum significance level for the propagator. Gatekeeping the
        circular classification. Ideally should be greater than 2.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A boolean array where True indicates a high-quality circular orbit candidate.

    """
    crackle = leaves_batch[:, 0, 0]
    snap = leaves_batch[:, 1, 0]
    dsnap = leaves_batch[:, 1, 1]
    jerk = leaves_batch[:, 2, 0]
    djerk = leaves_batch[:, 2, 1]
    accel = leaves_batch[:, 3, 0]
    daccel = leaves_batch[:, 3, 1]
    return get_circ_mask(
        crackle,
        snap,
        dsnap,
        jerk,
        djerk,
        accel,
        daccel,
        propagator_significance=propagator_significance,
    )


@njit(cache=True, fastmath=True)
def get_circ_taylor_mask_branch(
    leaves_params_batch: np.ndarray,
    leaves_dparams_batch: np.ndarray,
    batch_needs_crackle: np.ndarray,
    propagator_significance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Get the indices of the leaves that need to be expanded (crackle)."""
    snap = leaves_params_batch[:, 1]
    jerk = leaves_params_batch[:, 2]
    accel = leaves_params_batch[:, 3]
    dsnap = leaves_dparams_batch[:, 1]
    djerk = leaves_dparams_batch[:, 2]
    daccel = leaves_dparams_batch[:, 3]

    # Numerical Stability - acceleration and snap must be significantly non-zero
    # snap rounds to zero but accel could produce nonzero snap
    is_sig_snap = np.abs(snap) > (propagator_significance * dsnap)
    is_sig_accel = np.abs(accel) > (propagator_significance * daccel)
    is_physical_snap = (-snap * accel) > 0
    mask_circular_snap = is_sig_snap & is_sig_accel & is_physical_snap

    # Sanity check: jerk must be significantly measured
    is_sig_jerk = np.abs(jerk) > (propagator_significance * djerk)

    mask_quantization_hole = ~mask_circular_snap & is_sig_jerk
    # Optimization: Filter out 'crackle' candidates that don't actually need branching
    # True crackle candidates: in the hole AND step size is large enough
    mask_expand_crackle = mask_quantization_hole & batch_needs_crackle
    idx_expand_crackle = np.flatnonzero(mask_expand_crackle)
    # Keep indices: Taylor + Snap + Crackle-that-doesnt-need-branching
    idx_keep = np.flatnonzero(~mask_expand_crackle)
    return idx_expand_crackle, idx_keep


@njit(cache=True, fastmath=True)
def circ_taylor_branch_batch(
    leaves_batch: np.ndarray,
    coord_cur: tuple[float, float],
    nbins: int,
    eta: float,
    poly_order: int,
    branch_max: int,
    propagator_significance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Branch a batch of tree parameter nodes to leaves.

    Identical to poly_taylor_branch_batch for all dims except crackle (j=0).
    Crackle is deferred: all leaves first receive the parent crackle center,
    then only leaves inside the circular-orbit instability hole AND whose
    crackle step is still too coarse receive a second cartesian expansion
    over crackle offsets.

    Parameters
    ----------
    leaves_batch : np.ndarray
        Shape (n_batch, n_params + 2, 2).
    coord_cur : tuple[float, float]
        (coord, t_obs_minus_t_ref).
    nbins : int
        Number of bins in the folded profile.
    eta : float
        Tolerance for the parameter step size in bins.
    poly_order : int
        Order of the Taylor polynomial (== n_params).
    param_limits : np.ndarray
        Limits for each parameter in Taylor basis (reverse order).
    branch_max : int
        Maximum branches per parameter per parent.
    propagator_significance : float
        Minimum significance level for the propagator. Gatekeeping the
        circular classification. Ideally should be greater than 2.

    Returns
    -------
    leaves_branch_batch : np.ndarray, shape (n_branch, n_params + 2, 2)
    origins_final : np.ndarray, shape (n_branch,)
    """
    n_batch, _, _ = leaves_batch.shape
    _, t_obs_minus_t_ref = coord_cur
    n_params = poly_order

    param_cur_batch = leaves_batch[:, :-2, 0]
    dparam_cur_batch = leaves_batch[:, :-2, 1]
    d0_cur_batch = leaves_batch[:, -2, 0]
    f0_batch = leaves_batch[:, -1, 0]
    basis_flag_batch = leaves_batch[:, -1, 1]

    dparam_new_batch = psr_utils.poly_taylor_step_d_vec(
        n_params,
        t_obs_minus_t_ref,
        nbins,
        eta,
        f0_batch,
        t_ref=0.0,
    )
    shift_bins_batch = psr_utils.poly_taylor_shift_d_vec(
        dparam_cur_batch,
        dparam_new_batch,
        t_obs_minus_t_ref,
        nbins,
        f0_batch,
        t_ref=0.0,
    )

    # Vectorized Padded Branching ( All params except crackle)
    pad_branched_params = np.empty((n_batch, n_params, branch_max), dtype=np.float64)
    branched_dparams = np.empty((n_batch, n_params), dtype=np.float64)
    branched_counts = np.empty((n_batch, n_params), dtype=np.int64)

    for i in range(n_batch):
        for j in range(1, poly_order):  # skip crackle (j=0)
            dparam_act, count = psr_utils.branch_param_padded(
                pad_branched_params[i, j],
                param_cur_batch[i, j],
                dparam_cur_batch[i, j],
                dparam_new_batch[i, j],
            )
            branched_dparams[i, j] = dparam_act
            branched_counts[i, j] = count

    # crackle case (j=0) don't branch yet, keep at current value
    for i in range(n_batch):
        dparam_act = psr_utils.branch_dparam_crackle(
            dparam_cur_batch[i, 0],
            dparam_new_batch[i, 0],
            branch_max,
        )
        pad_branched_params[i, 0, :] = 0
        pad_branched_params[i, 0, 0] = param_cur_batch[i, 0]
        branched_dparams[i, 0] = dparam_act
        branched_counts[i, 0] = 1

    # Vectorized Selection (mask non-crackle branched params)
    needs_branching = shift_bins_batch >= eta * (1.0 - BRANCH_SHIFT_REL_TOL)
    for i in range(n_batch):
        for j in range(poly_order):
            if not needs_branching[i, j]:
                pad_branched_params[i, j, :] = 0
                pad_branched_params[i, j, 0] = param_cur_batch[i, j]
                branched_dparams[i, j] = dparam_cur_batch[i, j]
                branched_counts[i, j] = 1

    # First Cartesian Product (All Except Crackle)
    # Note: These 'leaves' contain unbranched crackle (parent values)
    leaf_params_branch_cart, batch_origins = np_utils.cartesian_prod_padded(
        pad_branched_params,
        branched_counts,
        n_batch,
        poly_order,
    )

    # Check if the batch item originating this leaf needs crackle branching
    leaves_branched_dparams = branched_dparams[batch_origins]
    batch_needs_crackle = needs_branching[batch_origins, 0]
    idx_expand_crackle, idx_keep = get_circ_taylor_mask_branch(
        leaf_params_branch_cart,
        leaves_branched_dparams,
        batch_needs_crackle,
        propagator_significance=propagator_significance,
    )
    n_keep = len(idx_keep)
    n_crackle_expand = len(idx_expand_crackle)

    # If no expansion needed, return early (fast path)
    if n_crackle_expand == 0:
        total_leaves = n_keep
        leaves_final = np.zeros((total_leaves, poly_order + 2, 2), dtype=np.float64)
        leaves_final[:, :-2, 0] = leaf_params_branch_cart
        leaves_final[:, :-2, 1] = leaves_branched_dparams
        leaves_final[:, -2, 0] = d0_cur_batch[batch_origins]
        leaves_final[:, -1, 0] = f0_batch[batch_origins]
        leaves_final[:, -1, 1] = basis_flag_batch[batch_origins]
        return leaves_final, batch_origins

    # Branch crackle parameter for these specific leaves
    crackle_branched_params = np.empty((n_crackle_expand, branch_max), dtype=np.float64)
    crackle_branched_dparams = np.empty(n_crackle_expand, dtype=np.float64)
    crackle_branched_counts = np.empty(n_crackle_expand, dtype=np.int64)
    crackle_origins = batch_origins[idx_expand_crackle]

    for i in range(n_crackle_expand):
        orig_batch_idx = crackle_origins[i]
        # We know needs_branching is True here, so we always branch
        dparam_act, count = psr_utils.branch_param_padded(
            crackle_branched_params[i],
            leaf_params_branch_cart[idx_expand_crackle[i], 0],
            dparam_cur_batch[orig_batch_idx, 0],
            dparam_new_batch[orig_batch_idx, 0],
        )
        crackle_branched_dparams[i] = dparam_act
        crackle_branched_counts[i] = count

    # Construct Final Array
    total_crackle_branches = np.sum(crackle_branched_counts)
    total_leaves = n_keep + total_crackle_branches
    leaves_final = np.zeros((total_leaves, poly_order + 2, 2), dtype=np.float64)
    origins_final = np.empty(total_leaves, dtype=np.int64)

    if n_keep > 0:
        leaves_final[:n_keep, :-2, 0] = leaf_params_branch_cart[idx_keep]
        leaves_final[:n_keep, :-2, 1] = leaves_branched_dparams[idx_keep]
        origins_keep = batch_origins[idx_keep]
        leaves_final[:n_keep, -2, 0] = d0_cur_batch[origins_keep]
        leaves_final[:n_keep, -1, 0] = f0_batch[origins_keep]
        leaves_final[:n_keep, -1, 1] = basis_flag_batch[origins_keep]
        origins_final[:n_keep] = origins_keep

    current_idx = n_keep
    for i in range(n_crackle_expand):
        count_i = crackle_branched_counts[i]
        end_idx = current_idx + count_i
        src_idx = idx_expand_crackle[i]
        src_origin = crackle_origins[i]

        leaves_final[current_idx:end_idx, :-2, 0] = leaf_params_branch_cart[src_idx]
        leaves_final[current_idx:end_idx, :-2, 1] = leaves_branched_dparams[src_idx]
        leaves_final[current_idx:end_idx, 0, 0] = crackle_branched_params[i, :count_i]
        leaves_final[current_idx:end_idx, 0, 1] = crackle_branched_dparams[i]
        leaves_final[current_idx:end_idx, -2, 0] = d0_cur_batch[src_origin]
        leaves_final[current_idx:end_idx, -1, 0] = f0_batch[src_origin]
        leaves_final[current_idx:end_idx, -1, 1] = basis_flag_batch[src_origin]
        origins_final[current_idx:end_idx] = src_origin
        current_idx = end_idx

    return leaves_final, origins_final


@njit(cache=True, fastmath=True)
def circ_taylor_validate_batch(
    leaves_batch: np.ndarray,
    leaves_origins: np.ndarray,
    p_orb_min: float,
    x_mass_const: float,
    validation_significance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate a batch of leaf params.

    Filters out unphysical orbits. Currently removes cases with imaginary orbital
    frequency (i.e., -snap/accel <= 0) and orbital frequency > omega_orb_max.

    Parameters
    ----------
    leaves_batch : np.ndarray
        The leaf parameter sets to validate. Shape: (N, nparams + 2, 2)
    leaves_origins : np.ndarray
        The origins of the leaves. Shape: (N,)
    p_orb_min : float
        Minimum allowed orbital period.
    validation_significance: float
        Minimum significance level for the validation. Gatekeeping the
        circular classification. Ideally should be greater than 5.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Filtered leaf parameter sets (only physically plausible) and their origins.
    """
    snap = leaves_batch[:, 1, 0]
    dsnap = leaves_batch[:, 1, 1]
    accel = leaves_batch[:, 3, 0]
    daccel = leaves_batch[:, 3, 1]
    idx = circ_validate_batch(
        snap,
        dsnap,
        accel,
        daccel,
        p_orb_min,
        x_mass_const,
        validation_significance=validation_significance,
    )
    return leaves_batch[idx], leaves_origins[idx]


@njit(cache=True, fastmath=True)
def circ_taylor_resolve_batch(
    leaves_batch: np.ndarray,
    coord_add: tuple[float, float],
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
    param_grid_count_init: np.ndarray,
    param_limits: np.ndarray,
    nbins: int,
    propagator_significance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve a batch of leaf params to find the closest grid index and phase shift."""
    # only works for circular orbit when nparams = 5
    n_batch, _, _ = leaves_batch.shape
    t0_cur, _ = coord_cur
    t0_init, _ = coord_init
    t0_add, _ = coord_add

    param_vec_batch = leaves_batch[:, :-1, 0]
    f0_batch = leaves_batch[:, -1, 0]

    idx_circ_snap, idx_circ_crackle, idx_taylor = get_circ_taylor_mask(
        leaves_batch,
        propagator_significance=propagator_significance,
    )
    dvec_t_add = np.empty((n_batch, 6), dtype=np.float64)
    dvec_t_init = np.empty((n_batch, 6), dtype=np.float64)

    if idx_circ_snap.size > 0:
        dvec_t_add_circ_snap = transforms.shift_taylor_circular_params(
            param_vec_batch[idx_circ_snap],
            t0_add - t0_cur,
        )
        dvec_t_init_circ_snap = transforms.shift_taylor_circular_params(
            param_vec_batch[idx_circ_snap],
            t0_init - t0_cur,
        )
        dvec_t_add[idx_circ_snap] = dvec_t_add_circ_snap
        dvec_t_init[idx_circ_snap] = dvec_t_init_circ_snap
        leaves_batch[idx_circ_snap, -1, 1] = 1

    if idx_circ_crackle.size > 0:
        dvec_t_add_circ_crackle = transforms.shift_taylor_circular_params(
            param_vec_batch[idx_circ_crackle],
            t0_add - t0_cur,
            in_hole=True,
        )
        dvec_t_init_circ_crackle = transforms.shift_taylor_circular_params(
            param_vec_batch[idx_circ_crackle],
            t0_init - t0_cur,
            in_hole=True,
        )
        dvec_t_add[idx_circ_crackle] = dvec_t_add_circ_crackle
        dvec_t_init[idx_circ_crackle] = dvec_t_init_circ_crackle
        leaves_batch[idx_circ_crackle, -1, 1] = 2

    if idx_taylor.size > 0:
        dvec_t_add_norm = transforms.shift_taylor_params(
            param_vec_batch[idx_taylor],
            t0_add - t0_cur,
        )
        dvec_t_init_norm = transforms.shift_taylor_params(
            param_vec_batch[idx_taylor],
            t0_init - t0_cur,
        )
        dvec_t_add[idx_taylor] = dvec_t_add_norm
        dvec_t_init[idx_taylor] = dvec_t_init_norm
        leaves_batch[idx_taylor, -1, 1] = 0

    accel_new_batch = dvec_t_add[:, -3]
    vel_new_batch = dvec_t_add[:, -2]
    freq_new_batch = f0_batch * (1 - vel_new_batch / C_VAL)
    delay_batch = (dvec_t_add[:, -1] - dvec_t_init[:, -1]) / C_VAL
    relative_phase_batch = psr_utils.get_phase_idx(
        t0_add - t0_init,
        f0_batch,
        nbins,
        delay_batch,
    )
    param_idx_batch = psr_utils.get_nearest_indices_2d_batch(
        accel_new_batch,
        freq_new_batch,
        param_grid_count_init,
        param_limits,
    )
    return param_idx_batch, relative_phase_batch


@njit(cache=True, fastmath=True)
def circ_taylor_fixed_resolve_batch(
    leaves_batch: np.ndarray,
    coord_add: tuple[float, float],
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
    param_grid_count_init: np.ndarray,
    param_limits: np.ndarray,
    nbins: int,
    propagator_significance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve a batch of leaf params to find the closest grid index and phase shift."""
    n_batch, _, _ = leaves_batch.shape
    _, _ = coord_cur
    t0_init, _ = coord_init
    t0_add, _ = coord_add

    param_vec_batch = leaves_batch[:, :-1, 0]
    f0_batch = leaves_batch[:, -1, 0]

    idx_circ_snap, idx_circ_crackle, idx_taylor = get_circ_taylor_mask(
        leaves_batch,
        propagator_significance=propagator_significance,
    )
    dvec_t_add = np.empty((n_batch, 6), dtype=np.float64)
    if idx_circ_snap.size > 0:
        dvec_t_add_circ_snap = transforms.shift_taylor_circular_params(
            param_vec_batch[idx_circ_snap],
            t0_add - t0_init,
        )
        dvec_t_add[idx_circ_snap] = dvec_t_add_circ_snap
        leaves_batch[idx_circ_snap, -1, 1] = 1

    if idx_circ_crackle.size > 0:
        dvec_t_add_circ_crackle = transforms.shift_taylor_circular_params(
            param_vec_batch[idx_circ_crackle],
            t0_add - t0_init,
            in_hole=True,
        )
        dvec_t_add[idx_circ_crackle] = dvec_t_add_circ_crackle
        leaves_batch[idx_circ_crackle, -1, 1] = 2

    if idx_taylor.size > 0:
        dvec_t_add_norm = transforms.shift_taylor_params(
            param_vec_batch[idx_taylor],
            t0_add - t0_init,
        )
        dvec_t_add[idx_taylor] = dvec_t_add_norm
        leaves_batch[idx_taylor, -1, 1] = 0

    accel_new_batch = dvec_t_add[:, -3]
    vel_new_batch = dvec_t_add[:, -2]
    freq_new_batch = f0_batch * (1 - vel_new_batch / C_VAL)
    delay_batch = dvec_t_add[:, -1] / C_VAL
    relative_phase_batch = psr_utils.get_phase_idx(
        t0_add - t0_init,
        f0_batch,
        nbins,
        delay_batch,
    )
    param_idx_batch = psr_utils.get_nearest_indices_2d_batch(
        accel_new_batch,
        freq_new_batch,
        param_grid_count_init,
        param_limits,
    )
    return param_idx_batch, relative_phase_batch


@njit(cache=True, fastmath=True)
def circ_taylor_ascend_resolve_batch(
    leaves_batch: np.ndarray,
    coord_segments: np.ndarray,
    coord_cur: tuple[float, float],
    coord_init: tuple[float, float],
    param_grid_count_init: np.ndarray,
    param_limits: np.ndarray,
    nbins: int,
    propagator_significance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve every segment visited so far, for a refold of the leaves.

    Phases are relative to the anchor segment ``coord_init``, as in the resolve
    kernels, so that segments added after a mid-run ascend stay aligned with the
    rebuilt profile.
    """
    # only works for circular orbit when nparams = 5
    n_batch, _, _ = leaves_batch.shape
    t0_cur, _ = coord_cur
    t0_init, _ = coord_init
    nsegments = len(coord_segments)
    n_params = param_limits.shape[0]

    param_vec_batch = leaves_batch[:, :-1, 0]
    f0_batch = leaves_batch[:, -1, 0]

    param_idx_batch_arr = np.empty((n_batch, nsegments, n_params), dtype=np.int64)
    relative_phase_batch_arr = np.empty((n_batch, nsegments), dtype=np.float64)

    idx_circ_snap, idx_circ_crackle, idx_taylor = get_circ_taylor_mask(
        leaves_batch,
        propagator_significance=propagator_significance,
    )

    dvec_t_init = np.empty((n_batch, 6), dtype=np.float64)
    if idx_circ_snap.size > 0:
        dvec_t_init[idx_circ_snap] = transforms.shift_taylor_circular_params(
            param_vec_batch[idx_circ_snap],
            t0_init - t0_cur,
        )
    if idx_circ_crackle.size > 0:
        dvec_t_init[idx_circ_crackle] = transforms.shift_taylor_circular_params(
            param_vec_batch[idx_circ_crackle],
            t0_init - t0_cur,
            in_hole=True,
        )
    if idx_taylor.size > 0:
        dvec_t_init[idx_taylor] = transforms.shift_taylor_params(
            param_vec_batch[idx_taylor],
            t0_init - t0_cur,
        )

    for isegment in range(nsegments):
        dvec_t_seg = np.empty((n_batch, 6), dtype=np.float64)
        t0_seg, _ = coord_segments[isegment]
        if idx_circ_snap.size > 0:
            dvec_t_add_circ_snap = transforms.shift_taylor_circular_params(
                param_vec_batch[idx_circ_snap],
                t0_seg - t0_cur,
            )
            dvec_t_seg[idx_circ_snap] = dvec_t_add_circ_snap

        if idx_circ_crackle.size > 0:
            dvec_t_add_circ_crackle = transforms.shift_taylor_circular_params(
                param_vec_batch[idx_circ_crackle],
                t0_seg - t0_cur,
                in_hole=True,
            )
            dvec_t_seg[idx_circ_crackle] = dvec_t_add_circ_crackle

        if idx_taylor.size > 0:
            dvec_t_add_norm = transforms.shift_taylor_params(
                param_vec_batch[idx_taylor],
                t0_seg - t0_cur,
            )
            dvec_t_seg[idx_taylor] = dvec_t_add_norm

        accel_new_batch = dvec_t_seg[:, -3]
        freq_new_batch = f0_batch * (1 - dvec_t_seg[:, -2] / C_VAL)
        delay_batch = (dvec_t_seg[:, -1] - dvec_t_init[:, -1]) / C_VAL
        relative_phase_batch = psr_utils.get_phase_idx(
            t0_seg - t0_init,
            f0_batch,
            nbins,
            delay_batch,
        )
        param_idx_batch = psr_utils.get_nearest_indices_2d_batch(
            accel_new_batch,
            freq_new_batch,
            param_grid_count_init,
            param_limits,
        )
        param_idx_batch_arr[:, isegment, :] = param_idx_batch
        relative_phase_batch_arr[:, isegment] = relative_phase_batch
    return param_idx_batch_arr, relative_phase_batch_arr


@njit(cache=True, fastmath=True)
def circ_taylor_transform_batch(
    leaves_batch: np.ndarray,
    coord_next: tuple[float, float],
    coord_cur: tuple[float, float],
    tiling_strategy: str,
    propagator_significance: float,
) -> np.ndarray:
    """Return the leaves re-centred to the next segment reference time (a copy)."""
    idx_circ_snap, idx_circ_crackle, idx_taylor = get_circ_taylor_mask(
        leaves_batch,
        propagator_significance=propagator_significance,
    )
    delta_t = coord_next[0] - coord_cur[0]
    leaves_batch_trans = leaves_batch.copy()
    if idx_circ_snap.size > 0:
        leaves_batch_trans[idx_circ_snap, :-1] = transforms.shift_taylor_circular_full(
            leaves_batch[idx_circ_snap, :-1],
            delta_t,
            tiling_strategy,
        )
    if idx_circ_crackle.size > 0:
        leaves_batch_trans[idx_circ_crackle, :-1] = (
            transforms.shift_taylor_circular_full(
                leaves_batch[idx_circ_crackle, :-1],
                delta_t,
                tiling_strategy,
                in_hole=True,
            )
        )
    if idx_taylor.size > 0:
        leaves_batch_trans[idx_taylor, :-1] = transforms.shift_taylor_full(
            leaves_batch[idx_taylor, :-1],
            delta_t,
            tiling_strategy,
        )
    return leaves_batch_trans


@njit(cache=True, fastmath=True)
def get_circ_chebyshev_mask(
    leaves_batch: np.ndarray,
    t_s: float,
    propagator_significance: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a robust mask to identify circular orbit candidates.

    Filters out physically implausible and numerically unstable orbits.

    Parameters
    ----------
    leaves_batch : np.ndarray
        Shape (n_batch, nparams + 2, 2)
    propagator_significance: float
        Minimum significance level for the propagator. Gatekeeping the
        circular classification. Ideally should be greater than 2.

    Returns
    -------
    np.ndarray
        A boolean array where True indicates a high-quality circular orbit candidate.

    """
    alpha_5 = leaves_batch[:, 0, 0]
    alpha_4 = leaves_batch[:, 1, 0]
    dalpha_4 = leaves_batch[:, 1, 1]
    alpha_3 = leaves_batch[:, 2, 0]
    dalpha_3 = leaves_batch[:, 2, 1]
    alpha_2 = leaves_batch[:, 3, 0]
    dalpha_2 = leaves_batch[:, 3, 1]
    # Calculate accel and snap
    crackle = (1920 / t_s**5) * alpha_5
    snap = (192 / t_s**4) * alpha_4
    dsnap = (192 / t_s**4) * dalpha_4
    jerk = (24 / t_s**3) * (alpha_3 - 5 * alpha_5)
    djerk = (24 / t_s**3) * dalpha_3
    accel = (4 / t_s**2) * (alpha_2 - 4 * alpha_4)
    daccel = (4 / t_s**2) * np.hypot(dalpha_2, 4.0 * dalpha_4)

    return get_circ_mask(
        crackle,
        snap,
        dsnap,
        jerk,
        djerk,
        accel,
        daccel,
        propagator_significance=propagator_significance,
    )


@njit(cache=True, fastmath=True)
def poly_circular_resolve_batch(
    leaf_batch: np.ndarray,
    coord_add: tuple[float, float],
    coord_init: tuple[float, float],
    param_grid_count_init: np.ndarray,
    param_limits: np.ndarray,
    nbins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve a batch of leaf params to find the closest grid index and phase shift."""
    _, _, _ = leaf_batch.shape
    delta_t = coord_add[0] - coord_init[0]

    # Extract parameters [omega, freq, x_sin_phi, x_cos_phi]
    omega_orb_batch = leaf_batch[:, 0, 0]
    f_cur_batch = leaf_batch[:, 1, 0]
    x_sin_nu_batch = leaf_batch[:, 2, 0]
    x_cos_nu_batch = leaf_batch[:, 3, 0]

    # x is already in light seconds (no division by C_VAL)
    # Evolve the phase to the new time t_j = t_i + delta_t
    omega_dt = omega_orb_batch * delta_t
    cos_odt = np.cos(omega_dt)
    sin_odt = np.sin(omega_dt)
    x_cos_nu_new_batch = x_cos_nu_batch * cos_odt - x_sin_nu_batch * sin_odt
    x_sin_nu_new_batch = x_sin_nu_batch * cos_odt + x_cos_nu_batch * sin_odt
    a_new_batch = -C_VAL * omega_orb_batch**2 * x_sin_nu_new_batch
    v_new_batch = omega_orb_batch * x_cos_nu_new_batch  # C_VAL division included
    delay_batch = x_sin_nu_new_batch - x_sin_nu_batch  # C_VAL division included
    f_new_batch = f_cur_batch * (1 - v_new_batch)

    relative_phase_batch = psr_utils.get_phase_idx(
        delta_t,
        f_cur_batch,
        nbins,
        delay_batch,
    )
    param_idx_batch = psr_utils.get_nearest_indices_2d_batch(
        a_new_batch,
        f_new_batch,
        param_grid_count_init,
        param_limits,
    )
    return param_idx_batch, relative_phase_batch


@njit(cache=True, fastmath=True)
def poly_circular_resolve_epoch_batch(
    leaf_batch: np.ndarray,
    coord_add: tuple[float, float],
    coord_epoch: tuple[float, float],
    coord_init: tuple[float, float],
    param_grid_count_init: np.ndarray,
    param_limits: np.ndarray,
    nbins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve 4D circular leaves anchored at ``coord_epoch`` to ``coord_add``.

    Supports intermediate Taylor -> 4D circular transition epochs where
    ``coord_epoch != coord_init`` while computing pulse phase shifts relative
    to ``coord_init``.
    """
    dt_add = coord_add[0] - coord_epoch[0]
    dt_init = coord_init[0] - coord_epoch[0]
    dt_phase = coord_add[0] - coord_init[0]

    omega_orb_batch = leaf_batch[:, 0, 0]
    f_cur_batch = leaf_batch[:, 1, 0]
    x_sin_nu_batch = leaf_batch[:, 2, 0]
    x_cos_nu_batch = leaf_batch[:, 3, 0]

    # Evolve from coord_epoch to coord_add
    om_dt_add = omega_orb_batch * dt_add
    cos_add = np.cos(om_dt_add)
    sin_add = np.sin(om_dt_add)
    x_cos_add = x_cos_nu_batch * cos_add - x_sin_nu_batch * sin_add
    x_sin_add = x_sin_nu_batch * cos_add + x_cos_nu_batch * sin_add

    # Evolve from coord_epoch to coord_init for exact relative light-travel delay
    om_dt_init = omega_orb_batch * dt_init
    cos_init = np.cos(om_dt_init)
    sin_init = np.sin(om_dt_init)
    x_sin_init = x_sin_nu_batch * cos_init + x_cos_nu_batch * sin_init

    a_new_batch = -C_VAL * (omega_orb_batch**2) * x_sin_add
    v_new_batch = omega_orb_batch * x_cos_add
    delay_batch = x_sin_add - x_sin_init
    f_new_batch = f_cur_batch * (1.0 - v_new_batch)

    relative_phase_batch = psr_utils.get_phase_idx(
        dt_phase,
        f_cur_batch,
        nbins,
        delay_batch,
    )
    param_idx_batch = psr_utils.get_nearest_indices_2d_batch(
        a_new_batch,
        f_new_batch,
        param_grid_count_init,
        param_limits,
    )
    return param_idx_batch, relative_phase_batch


@njit(cache=True, fastmath=True)
def convert_circ_taylor_to_4d_leaves(
    leaves_batch: np.ndarray,
    p_orb_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert valid 7-slot circular-Taylor leaves to 6-slot 4D circular leaves.

    Input leaves have layout ``[crackle, snap, jerk, accel, freq, ?, flag]``.
    Output leaves have layout ``[omega, freq, x_sin_phi, x_cos_phi, 0, flag=3]``
    together with the parent index array ``origins``.
    """
    n_batch = leaves_batch.shape[0]
    om_max = 2.0 * np.pi / p_orb_min
    valid_mask = np.zeros(n_batch, dtype=np.bool_)
    n_valid = 0
    for i in range(n_batch):
        snap = leaves_batch[i, 1, 0]
        accel = leaves_batch[i, 3, 0]
        if abs(accel) > 1e-18:
            om_sq = -snap / accel
            if om_sq > 0.0 and np.sqrt(om_sq) <= om_max:
                valid_mask[i] = True
                n_valid += 1

    if n_valid == 0:
        return np.empty((0, 6, 2), dtype=np.float64), np.empty(0, dtype=np.int64)

    sub_taylor = np.empty((n_valid, 4, 2), dtype=np.float64)
    origins = np.empty(n_valid, dtype=np.int64)
    k = 0
    for i in range(n_batch):
        if valid_mask[i]:
            for p in range(4):
                sub_taylor[k, p, 0] = leaves_batch[i, p + 1, 0]
                sub_taylor[k, p, 1] = leaves_batch[i, p + 1, 1]
            origins[k] = i
            k += 1

    circ4 = transforms.taylor_to_circular_full(sub_taylor)
    out = np.zeros((n_valid, 6, 2), dtype=np.float64)
    for i in range(n_valid):
        for p in range(4):
            out[i, p, 0] = circ4[i, p, 0]
            out[i, p, 1] = circ4[i, p, 1]
        out[i, 5, 0] = 3.0
    return out, origins


@njit(cache=True, fastmath=True)
def generate_bp_circ_taylor(
    param_arr: list[np.ndarray],
    dparams_act: np.ndarray,
    tseg_ffa: float,
    nsegments: int,
    nbins: int,
    eta: float,
    ref_seg: int,
    use_moving_grid: bool,
    tiling_strategy: str,
    use_cheby_coarsening: bool = True,
) -> np.ndarray:
    """Generate the exact branching pattern for the Taylor circular pruning search."""
    n_params = len(dparams_act)
    if n_params != 5:
        msg = "Circular branching pattern requires exactly 5 parameters."
        raise ValueError(msg)
    f0_batch = param_arr[-1]
    n_freqs = len(f0_batch)
    snail_scheme = MiddleOutScheme(nsegments, ref_seg, tseg_ffa, stride=1)
    weights = np.ones(n_freqs, dtype=np.float64)
    branching_pattern = np.empty(nsegments - 1, dtype=np.float64)

    dparam_cur_batch = np.empty((n_freqs, n_params), dtype=np.float64)
    dparam_cur_next = np.empty((n_freqs, n_params), dtype=np.float64)
    dparam_d_vec = np.zeros((n_freqs, n_params + 1), dtype=np.float64)
    for i in range(n_freqs):
        dparam_cur_batch[i, :n_params] = dparams_act
    # f = f0(1 - v / C) => dv = -(C/f0) * df
    dparam_cur_batch[:, n_params - 1] *= C_VAL / f0_batch

    # Track when first snap branching occurs for each frequency
    snap_first_branched = np.zeros(n_freqs, dtype=np.bool_)
    for prune_level in range(1, nsegments):
        coord_next = snail_scheme.get_coord(prune_level)
        coord_cur = snail_scheme.get_current_coord(
            prune_level,
            moving_grid=use_moving_grid,
        )
        _, t_obs_minus_t_ref = coord_cur

        dparam_new_batch = psr_utils.poly_taylor_step_d_vec(
            n_params,
            t_obs_minus_t_ref,
            nbins,
            eta,
            f0_batch,
            t_ref=0.0,
            use_cheby=use_cheby_coarsening,
        )
        shift_bins_batch = psr_utils.poly_taylor_shift_d_vec(
            dparam_cur_batch,
            dparam_new_batch,
            t_obs_minus_t_ref,
            nbins,
            f0_batch,
            t_ref=0.0,
            use_cheby=use_cheby_coarsening,
        )

        n_branch_snap = np.ones(n_freqs, dtype=np.float64)
        n_branches = np.ones(n_freqs, dtype=np.float64)

        for i in range(n_freqs):
            # Crackle is not branched here; carry its error like an unbranched param.
            dparam_cur_next[i, 0] = dparam_cur_batch[i, 0]
            for j in range(1, n_params):
                if shift_bins_batch[i, j] < eta * (1.0 - BRANCH_SHIFT_REL_TOL):
                    dparam_cur_next[i, j] = dparam_cur_batch[i, j]
                    continue
                ratio = dparam_cur_batch[i, j] / dparam_new_batch[i, j]
                num_points = max(1, math.ceil(ratio - FLOAT_EPSILON))
                n_branches[i] *= num_points
                dparam_cur_next[i, j] = dparam_cur_batch[i, j] / num_points
                if j == 1:
                    n_branch_snap[i] = num_points

        # Determine validation fraction
        snap_active_mask = n_branch_snap > 1
        # Apply 0.5x if this is the first time snap becomes active
        just_active = snap_active_mask & (~snap_first_branched)
        # Correction factor array
        val_factor = np.ones(n_freqs, dtype=np.float64)
        val_factor[just_active] = 0.5
        n_branches *= val_factor
        snap_first_branched |= just_active

        # Compute average branching factor
        children = np.sum(weights * n_branches)
        parents = np.sum(weights)
        branching_pattern[prune_level - 1] = children / parents
        # Update weights and dparams
        weights *= n_branches

        if use_moving_grid:
            # Transform basis to the next segment
            delta_t = coord_next[0] - coord_cur[0]
            dparam_d_vec[:, :-1] = dparam_cur_next
            dparam_d_vec_new = transforms.shift_taylor_errors(
                dparam_d_vec,
                delta_t,
                tiling_strategy,
            )
            dparam_cur_batch = dparam_d_vec_new[:, :-1]
        else:
            dparam_cur_batch = dparam_cur_next
    return branching_pattern


@njit(cache=True, fastmath=True)
def cir_physical_branch_batch(
    leaves_batch: np.ndarray,
    coord_cur: tuple[float, float],
    coord_prev: tuple[float, float],
    nbins: int,
    eta: float,
    x_floor: float = 0.05,
    branch_max: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Branch physical 4D circular leaves ``[omega, freq, x_sin_phi, x_cos_phi]``.

    Because phase perturbations from ``(x_sin_phi, x_cos_phi)`` are bounded by
    ``|cos(omega * dt)| <= 1``, only ``omega`` and ``freq`` branch as the
    coherent integration span grows across multiple orbits.
    """
    n_leaves, n_slots, _ = leaves_batch.shape
    span_cur = max(abs(coord_cur[1]), 1e-9)
    _ = coord_prev

    # First pass: compute per-leaf branch counts
    n_om_arr = np.ones(n_leaves, dtype=np.int64)
    n_f_arr = np.ones(n_leaves, dtype=np.int64)
    d_om_new = np.empty(n_leaves, dtype=np.float64)
    d_f_new = np.empty(n_leaves, dtype=np.float64)
    total_out = 0

    for i in range(n_leaves):
        f0 = leaves_batch[i, 1, 0]
        d_om = abs(leaves_batch[i, 0, 1])
        d_f = abs(leaves_batch[i, 1, 1])
        x_amp = max(
            math.hypot(leaves_batch[i, 2, 0], leaves_batch[i, 3, 0]),
            x_floor,
        )
        # Required step for <= eta / nbins phase error over span_cur
        step_f = eta / max(2.0 * span_cur * nbins, 1e-12)
        step_om = eta / max(2.0 * f0 * x_amp * span_cur * nbins, 1e-12)

        n_om = 1
        if d_om > step_om:
            n_om = max(1, min(branch_max, math.ceil(d_om / step_om - FLOAT_EPSILON)))
        n_f = 1
        if d_f > step_f:
            n_f = max(1, min(branch_max, math.ceil(d_f / step_f - FLOAT_EPSILON)))
        n_om_arr[i] = n_om
        n_f_arr[i] = n_f
        d_om_new[i] = d_om / n_om
        d_f_new[i] = d_f / n_f
        total_out += n_om * n_f

    out_leaves = np.empty((total_out, n_slots, 2), dtype=np.float64)
    origins = np.empty(total_out, dtype=np.int64)
    idx = 0
    for i in range(n_leaves):
        n_om = n_om_arr[i]
        n_f = n_f_arr[i]
        om0 = leaves_batch[i, 0, 0]
        f0 = leaves_batch[i, 1, 0]
        dom_n = d_om_new[i]
        df_n = d_f_new[i]
        om_start = om0 - 0.5 * (n_om - 1) * dom_n
        f_start = f0 - 0.5 * (n_f - 1) * df_n
        for io in range(n_om):
            om_val = om_start + io * dom_n
            for jf in range(n_f):
                f_val = f_start + jf * df_n
                for s in range(n_slots):
                    out_leaves[idx, s, 0] = leaves_batch[i, s, 0]
                    out_leaves[idx, s, 1] = leaves_batch[i, s, 1]
                out_leaves[idx, 0, 0] = om_val
                out_leaves[idx, 0, 1] = dom_n
                out_leaves[idx, 1, 0] = f_val
                out_leaves[idx, 1, 1] = df_n
                origins[idx] = i
                idx += 1
    return out_leaves, origins
