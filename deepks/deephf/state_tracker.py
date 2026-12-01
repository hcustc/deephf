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


def compute_uno_diagnostics(
    mol: gto.Mole, density, spin: int, *, max_pair_dev_warn: float = 0.15
) -> dict:
    """Compute UNO occupations from AO density matrix (P_a + P_b) in S^{1/2} basis."""
    dm = as_numpy(density)
    if dm.dtype.kind not in "biuf" or not np.isfinite(dm).all():
        raise ValueError("the AO density must be real and finite")
    dm = np.asarray(dm, dtype=np.float64)
    ovlp = np.asarray(mol.intor("int1e_ovlp"), dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(ovlp)
    eigvals = np.clip(eigvals, 1e-12, None)
    s_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T

    p_tot = dm if dm.ndim == 2 else (dm[0] + dm[1])
    no_mat = s_half @ p_tot @ s_half
    no_mat = 0.5 * (no_mat + no_mat.T)
    occ = np.sort(np.linalg.eigvalsh(no_mat))[::-1]
    occ = np.clip(occ, 0.0, 2.0)

    n_elec = int(mol.nelectron)
    n_spin = abs(int(spin))
    n_alpha = (n_elec + n_spin) // 2
    n_beta = (n_elec - n_spin) // 2

    n_hono = float(occ[n_beta - 1]) if n_beta >= 1 else 2.0
    n_somo = float(occ[n_beta]) if (n_spin > 0 and n_beta < len(occ)) else None
    n_luno = float(occ[n_alpha]) if n_alpha < len(occ) else 0.0
    n_fod_excess = float(max(0.0, np.sum(np.minimum(occ, 2.0 - occ)) - float(n_spin)))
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


def compute_state_diagnostics(reference, *, lam_min=None, max_pair_dev_warn=0.15) -> dict:
    """Compute one state's diagnostics with unrounded spin for continuity checks."""
    return {
        "s2": compute_spin_square(reference),
        "uno": compute_uno_diagnostics(
            reference.mol, reference.make_rdm1(), int(reference.mol.spin),
            max_pair_dev_warn=max_pair_dev_warn,
        ),
        "lam_min": lam_min,
    }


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


@dataclass
class StateTracker:
    """Track electronic state continuity and single-reference health across steps."""

    min_sigma_warn: float = 0.70
    delta_s2_warn: float = 0.25
    max_pair_dev_warn: float = 0.15
    history: List[dict] = field(default_factory=list)
    _prev_mol: Optional[gto.Mole] = field(default=None, init=False, repr=False)
    _prev_occupied: Optional[tuple[np.ndarray, ...]] = field(default=None, init=False, repr=False)
    _prev_s2: Optional[float] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        for name, upper in (
            ("min_sigma_warn", 1.0), ("delta_s2_warn", np.inf), ("max_pair_dev_warn", 2.0)
        ):
            value = real_control(getattr(self, name), name, prefix="StateTracker")
            if not 0 <= value <= upper:
                bounds = "nonnegative" if upper == np.inf else f"in [0, {upper}]"
                raise ValueError(f"StateTracker {name} must be {bounds}")

    def record(self, reference, *, lam_min: Optional[float] = None, require_continuity: bool = False) -> dict:
        """Record a reference, optionally rejecting overlap or spin jumps before advancing history."""
        if not getattr(reference, "converged", True):
            raise ValueError("StateTracker requires a converged reference")
        if lam_min is not None:
            lam_min = real_control(lam_min, "lam_min", prefix="StateTracker")
        mol = reference.mol
        current_occupied = occupied_coefficients(reference.mo_coeff, reference.mo_occ)
        warnings = []
        min_sigma_raw = None
        if self._prev_mol is not None:
            prev_ranks = tuple(block.shape[1] for block in self._prev_occupied)
            curr_ranks = tuple(block.shape[1] for block in current_occupied)
            if prev_ranks != curr_ranks:
                min_sigma_raw = 0.0
                warnings.append(f"root_switch(occupied_rank_change={prev_ranks}->{curr_ranks})")
                if require_continuity:
                    raise RootContinuityError(warnings[0])
            else:
                overlaps = occupied_subspace_overlaps(
                    self._prev_mol, self._prev_occupied, mol, current_occupied
                )
                min_sigma_raw = float(np.min(overlaps))
                if not np.isfinite(min_sigma_raw):
                    raise ValueError("StateTracker min_sigma_occ must be finite")
                if min_sigma_raw < self.min_sigma_warn:
                    warnings.append(f"root_switch(min_sigma_occ={min_sigma_raw})")

        diagnostics = compute_state_diagnostics(
            reference, lam_min=lam_min, max_pair_dev_warn=self.max_pair_dev_warn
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
        self._prev_s2 = s2
        self.history.append(entry)
        return entry


__all__ = [
    "StateTracker",
    "compute_spin_square",
    "compute_state_diagnostics",
    "compute_uno_diagnostics",
    "occupied_subspace_min_sigma",
]
