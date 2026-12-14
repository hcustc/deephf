"""Zero-overhead electronic state tracking and single-reference applicability gating.

Records per-step diagnostics along geometry optimizations, dissociation scans,
TS searches, and IRC trajectories:
  - Unrestricted Natural Orbital (UNO) occupations: n_HONO, n_SOMO, n_LUNO,
    N_FOD_excess, max_pair_dev
  - Spin contamination <S^2>
  - Cross-step occupied-orbital subspace overlap min(sigma_occ)
  - Optional lowest orbital-Hessian eigenvalue lambda_min(H)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from pyscf import gto

from deepks.gpu import as_numpy

from .contracts import (
    RootContinuityError,
    occupied_coefficients,
    occupied_subspace_overlaps,
    real_control,
)


def _overlap(mol):
    return np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)


def _symmetric_root(ovlp):
    eigvals, eigvecs = np.linalg.eigh(ovlp)
    return (eigvecs * np.sqrt(np.clip(eigvals, 1e-12, None))) @ eigvecs.T


def compute_uno_diagnostics(
    mol: gto.Mole, density, spin: int, *, max_pair_dev_warn: float = 0.15,
    ovlp: Optional[np.ndarray] = None,
) -> dict:
    """Compute UNO occupations from the total AO density and optional AO overlap."""
    dm = as_numpy(density)
    if dm.dtype.kind not in "biuf" or not np.isfinite(dm).all():
        raise ValueError("the AO density must be real and finite")
    dm = np.asarray(dm, dtype=np.float64)
    ovlp = _overlap(mol) if ovlp is None else np.asarray(ovlp, dtype=np.float64)
    # Any factor F F.T = S gives the same spectrum; retain clipping for weak pivots.
    try:
        factor = np.linalg.cholesky(ovlp)
    except np.linalg.LinAlgError:
        factor = None
    if factor is None or np.min(np.diag(factor)) <= 1e-6:
        factor = _symmetric_root(ovlp)
    p_tot = dm if dm.ndim == 2 else (dm[0] + dm[1])
    no_mat = factor.T @ p_tot @ factor
    no_mat = 0.5 * (no_mat + no_mat.T)
    occ = np.linalg.eigvalsh(no_mat)[::-1]
    occ = np.clip(occ, 0.0, 2.0)

    n_elec = int(mol.nelectron)
    n_spin = abs(int(spin))
    n_alpha = (n_elec + n_spin) // 2
    n_beta = (n_elec - n_spin) // 2

    n_hono = float(occ[n_beta - 1]) if n_beta >= 1 else 2.0
    n_somo = float(occ[n_beta]) if (n_spin > 0 and n_beta < len(occ)) else None
    n_luno = float(occ[n_alpha]) if n_alpha < len(occ) else 0.0
    n_fod_excess = float(max(0.0, np.sum(np.minimum(occ, 2.0 - occ)) - float(n_spin)))
    return _uno_summary(n_hono, n_somo, n_luno, n_fod_excess, max_pair_dev_warn)


def _uno_summary(n_hono, n_somo, n_luno, n_fod_excess, max_pair_dev_warn):
    max_pair_dev = float(max(2.0 - n_hono, n_luno))

    return {
        "n_HONO": round(n_hono, 5),
        "n_SOMO": round(n_somo, 5) if n_somo is not None else None,
        "n_LUNO": round(n_luno, 5),
        "N_FOD_excess": round(n_fod_excess, 5),
        "max_pair_dev": round(max_pair_dev, 5),
        "single_ref_healthy": max_pair_dev < max_pair_dev_warn,
    }


def compute_spin_square(reference) -> float:
    """Report spin contamination for spin-resolved references, including singlets."""
    if np.asarray(as_numpy(reference.mo_occ)).ndim == 2 or int(reference.mol.spin) != 0:
        return float(reference.spin_square()[0])
    return 0.0


def _determinant_diagnostics(mol, occupied, occ, ovlp):
    """Return raw spin and UNO values only for orthonormal integer determinants."""
    if occ.ndim == 1:
        if mol.spin != 0 or not np.all((occ == 0) | (occ == 2)) or occ.sum() != mol.nelectron:
            return None
    else:
        n_alpha, n_beta = (block.shape[1] for block in occupied)
        n_unpaired = abs(n_alpha - n_beta)
        if (not np.all((occ == 0) | (occ == 1)) or n_alpha + n_beta != mol.nelectron
                or n_unpaired != abs(int(mol.spin))):
            return None

    weighted = [ovlp @ block for block in occupied]
    for block, metric_block in zip(occupied, weighted):
        error = block.T @ metric_block - np.eye(block.shape[1])
        if not np.max(np.abs(error), initial=0.0) < 1e-6:
            return None
    if occ.ndim == 1:
        return 0.0, 2.0, None, 0.0, 0.0

    # Principal cosines give paired occupations 1 +/- sigma and the spin deficit.
    n_pair = min(n_alpha, n_beta)
    sigmas = np.empty(0)
    if n_pair:
        sigmas = np.clip(np.linalg.svd(occupied[0].T @ weighted[1], compute_uv=False), 0.0, 1.0)
    spin_z = n_unpaired / 2.0
    s2 = float(spin_z * (spin_z + 1.0) + n_pair - np.sum(sigmas**2))
    minimum = float(sigmas[-1]) if n_pair else 1.0
    excess = float(max(0.0, 2.0 * np.sum(1.0 - sigmas)))
    return s2, 1.0 + minimum, 1.0 if n_unpaired else None, 1.0 - minimum, excess


def _state_diagnostics(reference, occupied, occ, ovlp, lam_min, max_pair_dev_warn):
    raw = None
    overrides = getattr(reference, "__dict__", {})
    if getattr(reference, "converged", True) and not {"spin_square", "make_rdm1"}.intersection(overrides):
        raw = _determinant_diagnostics(reference.mol, occupied, occ, ovlp)
    if raw is None:
        s2 = compute_spin_square(reference)
        uno = compute_uno_diagnostics(
            reference.mol, reference.make_rdm1(), int(reference.mol.spin),
            max_pair_dev_warn=max_pair_dev_warn, ovlp=ovlp,
        )
    else:
        s2, *values = raw
        uno = _uno_summary(*values, max_pair_dev_warn)
    return {"s2": s2, "uno": uno, "lam_min": lam_min}


def compute_state_diagnostics(reference, *, lam_min=None, max_pair_dev_warn=0.15) -> dict:
    """Compute one state's diagnostics with unrounded spin for continuity checks."""
    occ = as_numpy(reference.mo_occ)
    occupied = occupied_coefficients(reference.mo_coeff, occ)
    return _state_diagnostics(reference, occupied, occ, _overlap(reference.mol), lam_min, max_pair_dev_warn)


def occupied_subspace_min_sigma(
    mol_prev: gto.Mole,
    mo_prev,
    occ_prev,
    mol_curr: gto.Mole,
    mo_curr,
    occ_curr,
) -> float:
    """Return the unrounded minimum overlap between equal-rank occupied spaces."""
    previous = occupied_coefficients(mo_prev, occ_prev)
    current = occupied_coefficients(mo_curr, occ_curr)
    return float(min(occupied_subspace_overlaps(mol_prev, previous, mol_curr, current)))


def _lowdin_occupied(ovlp, occupied):
    # Unlike Cholesky, the symmetric root follows simultaneous AO permutations.
    root = _symmetric_root(ovlp)
    return tuple(root @ block for block in occupied)


def _lowdin_min_sigma(previous, current):
    return float(min(
        np.min(np.linalg.svd(left.T @ right, compute_uv=False)) if left.shape[1] else 1.0
        for left, right in zip(previous, current)
    ))


def _ranks(occupied):
    return tuple(block.shape[1] for block in occupied)


def occupied_subspace_lowdin_min_sigma(
    mol_prev: gto.Mole, mo_prev, occ_prev, mol_curr: gto.Mole, mo_curr, occ_curr,
) -> float:
    """Compare atom-following Löwdin spaces assuming corresponding AO labels and order."""
    previous = occupied_coefficients(mo_prev, occ_prev)
    current = occupied_coefficients(mo_curr, occ_curr)
    if _ranks(previous) != _ranks(current):
        raise ValueError("root tracking occupied channels are incompatible")
    if mol_prev.nao_nr() != mol_curr.nao_nr():
        raise ValueError("Löwdin overlap requires equal AO counts")
    return _lowdin_min_sigma(
        _lowdin_occupied(_overlap(mol_prev), previous),
        _lowdin_occupied(_overlap(mol_curr), current),
    )


@dataclass
class StateTracker:
    """Track state continuity using Cartesian or atom-following Löwdin overlaps.

    Auto selects Löwdin above the displacement threshold (Å) for matching sizes.
    Löwdin comparisons assume the same AO ordering and basis across geometries.
    """

    min_sigma_warn: float = 0.70
    delta_s2_warn: float = 0.25
    max_pair_dev_warn: float = 0.15
    history: List[dict] = field(default_factory=list)
    overlap_mode: str = "cartesian"
    auto_lowdin_disp_A: float = 0.10
    _prev_mol: Optional[gto.Mole] = field(default=None, init=False, repr=False)
    _prev_occupied: Optional[tuple[np.ndarray, ...]] = field(default=None, init=False, repr=False)
    _prev_s2: Optional[float] = field(default=None, init=False, repr=False)
    _prev_lowdin_occupied: Optional[tuple[np.ndarray, ...]] = field(default=None, init=False, repr=False)
    _prev_ovlp: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.overlap_mode not in ("cartesian", "lowdin", "auto"):
            raise ValueError("StateTracker overlap_mode must be cartesian, lowdin or auto")
        for name, upper in (
            ("min_sigma_warn", 1.0), ("delta_s2_warn", np.inf), ("max_pair_dev_warn", 2.0),
            ("auto_lowdin_disp_A", np.inf),
        ):
            value = real_control(getattr(self, name), name, prefix="StateTracker")
            if not 0 <= value <= upper:
                bounds = "nonnegative" if upper == np.inf else f"in [0, {upper}]"
                raise ValueError(f"StateTracker {name} must be {bounds}")

    def _use_lowdin(self, mol):
        if self.overlap_mode == "cartesian":
            return False
        previous = self._prev_mol
        if previous.nao_nr() != mol.nao_nr():
            if self.overlap_mode == "lowdin":
                raise ValueError("Löwdin overlap requires equal AO counts")
            return False
        if self.overlap_mode == "lowdin":
            return True
        if previous.natm != mol.natm:
            return False
        delta = mol.atom_coords(unit="Angstrom") - previous.atom_coords(unit="Angstrom")
        return float(np.linalg.norm(delta, axis=1).max()) > self.auto_lowdin_disp_A

    def record(self, reference, *, lam_min: Optional[float] = None, require_continuity: bool = False) -> dict:
        """Record a reference, optionally rejecting overlap or spin jumps before advancing history."""
        if not getattr(reference, "converged", True):
            raise ValueError("StateTracker requires a converged reference")
        if lam_min is not None:
            lam_min = real_control(lam_min, "lam_min", prefix="StateTracker")
        mol = reference.mol
        occ = as_numpy(reference.mo_occ)
        current_occupied = occupied_coefficients(reference.mo_coeff, occ)
        current_lowdin = None
        warnings = []
        min_sigma_raw = None
        if self._prev_mol is not None:
            prev_ranks = _ranks(self._prev_occupied)
            curr_ranks = _ranks(current_occupied)
            if prev_ranks != curr_ranks:
                min_sigma_raw = 0.0
                warnings.append(f"root_switch(occupied_rank_change={prev_ranks}->{curr_ranks})")
                if require_continuity:
                    raise RootContinuityError(warnings[0])
        ovlp = _overlap(mol)
        if self._prev_mol is not None and min_sigma_raw is None:
            if self._use_lowdin(mol):
                previous = self._prev_lowdin_occupied
                if previous is None:
                    metric = self._prev_ovlp if self._prev_ovlp is not None else _overlap(self._prev_mol)
                    previous = _lowdin_occupied(metric, self._prev_occupied)
                current_lowdin = _lowdin_occupied(ovlp, current_occupied)
                min_sigma_raw = _lowdin_min_sigma(previous, current_lowdin)
            else:
                overlaps = occupied_subspace_overlaps(
                    self._prev_mol, self._prev_occupied, mol, current_occupied
                )
                min_sigma_raw = float(np.min(overlaps))
            if not np.isfinite(min_sigma_raw):
                raise ValueError("StateTracker min_sigma_occ must be finite")
            if min_sigma_raw < self.min_sigma_warn:
                warnings.append(f"root_switch(min_sigma_occ={min_sigma_raw})")

        diagnostics = _state_diagnostics(
            reference, current_occupied, occ, ovlp, lam_min, self.max_pair_dev_warn,
        )
        s2 = diagnostics["s2"]
        if not np.isfinite(s2):
            raise ValueError("StateTracker s2 must be finite")
        uno = diagnostics["uno"]
        if self._prev_s2 is not None and abs(s2 - self._prev_s2) > self.delta_s2_warn:
            warnings.append(f"s2_jump({self._prev_s2:.3f}->{s2:.3f})")
        if require_continuity and warnings:
            raise RootContinuityError(", ".join(warnings))
        if not uno["single_ref_healthy"]:
            warnings.insert(0, f"multiref_uno(max_pair_dev={uno['max_pair_dev']})")
        if lam_min is not None and lam_min < 1e-3:
            warnings.append(f"near_singular_hessian(lam_min={lam_min:.3g})")

        entry = {
            **diagnostics,
            "step": len(self.history),
            "s2": round(s2, 5),
            "min_sigma_occ": None if min_sigma_raw is None else round(min_sigma_raw, 5),
            "lam_min": None if lam_min is None else round(lam_min, 6),
            "warnings": warnings,
            "healthy": len(warnings) == 0,
        }
        self._prev_mol = mol.copy()
        self._prev_occupied = current_occupied
        self._prev_lowdin_occupied = current_lowdin
        # Keep only the metric needed for a possible lazy transform on the next step.
        self._prev_ovlp = ovlp if current_lowdin is None and self.overlap_mode != "cartesian" else None
        self._prev_s2 = s2
        self.history.append(entry)
        return entry


__all__ = [
    "StateTracker",
    "compute_spin_square",
    "compute_state_diagnostics",
    "compute_uno_diagnostics",
    "occupied_subspace_lowdin_min_sigma",
    "occupied_subspace_min_sigma",
]
