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

from .contracts import RootContinuityError


def compute_uno_diagnostics(mol: gto.Mole, density, spin: int) -> dict:
    """Compute UNO occupations from AO density matrix (P_a + P_b) in S^{1/2} basis."""
    dm = np.asarray(as_numpy(density), dtype=np.float64)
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
        "single_ref_healthy": bool(max_pair_dev < 0.15),
    }


def occupied_subspace_min_sigma(
    mol_prev: gto.Mole,
    mo_prev,
    occ_prev,
    mol_curr: gto.Mole,
    mo_curr,
    occ_curr,
) -> float:
    """Minimum singular value of cross-geometry occupied-orbital overlap matrix."""
    s12 = gto.intor_cross("int1e_ovlp", mol_prev, mol_curr)
    c0 = np.asarray(as_numpy(mo_prev), dtype=np.float64)
    c1 = np.asarray(as_numpy(mo_curr), dtype=np.float64)
    o0 = np.asarray(as_numpy(occ_prev), dtype=np.float64)
    o1 = np.asarray(as_numpy(occ_curr), dtype=np.float64)

    if o0.ndim == 1:
        blocks = [(c0[:, o0 > 0], c1[:, o1 > 0])]
    else:
        blocks = [(c0[s][:, o0[s] > 0], c1[s][:, o1[s] > 0]) for s in range(2)]

    min_sv = 1.0
    for ca, cb in blocks:
        if ca.shape[1] == 0 or cb.shape[1] == 0:
            continue
        overlap_occ = ca.T @ s12 @ cb
        sv = np.linalg.svd(overlap_occ, compute_uv=False)
        if sv.size > 0:
            min_sv = min(min_sv, float(sv.min()))
    return round(min_sv, 5)


@dataclass
class StateTracker:
    """Track electronic state continuity and single-reference health across steps."""

    min_sigma_warn: float = 0.70
    delta_s2_warn: float = 0.25
    max_pair_dev_warn: float = 0.15
    history: List[dict] = field(default_factory=list)
    _prev_mol: Optional[gto.Mole] = field(default=None, init=False, repr=False)
    _prev_mo: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _prev_occ: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _prev_s2: Optional[float] = field(default=None, init=False, repr=False)

    def record(self, reference, *, lam_min: Optional[float] = None, require_continuity: bool = False) -> dict:
        """Record a reference, optionally rejecting overlap or spin jumps before advancing history."""
        mol = reference.mol
        dm = reference.make_rdm1()
        spin = int(mol.spin)
        uno = compute_uno_diagnostics(mol, dm, spin)
        s2 = float(reference.spin_square()[0]) if spin != 0 else 0.0

        min_sigma = None
        if self._prev_mol is not None:
            min_sigma = occupied_subspace_min_sigma(
                self._prev_mol,
                self._prev_mo,
                self._prev_occ,
                mol,
                reference.mo_coeff,
                reference.mo_occ,
            )

        warnings = []
        if min_sigma is not None and min_sigma < self.min_sigma_warn:
            warnings.append(f"root_switch(min_sigma_occ={min_sigma})")
        if self._prev_s2 is not None and abs(s2 - self._prev_s2) > self.delta_s2_warn:
            warnings.append(f"s2_jump({self._prev_s2:.3f}->{s2:.3f})")
        if require_continuity and warnings:
            raise RootContinuityError(", ".join(warnings))
        if not uno["single_ref_healthy"] or uno["max_pair_dev"] > self.max_pair_dev_warn:
            warnings.insert(0, f"multiref_uno(max_pair_dev={uno['max_pair_dev']})")
        if lam_min is not None and np.isfinite(lam_min) and lam_min < 1e-3:
            warnings.append(f"near_singular_hessian(lam_min={lam_min:.3g})")

        entry = {
            "step": len(self.history),
            "s2": round(s2, 5),
            "uno": uno,
            "min_sigma_occ": min_sigma,
            "lam_min": round(float(lam_min), 6) if (lam_min is not None and np.isfinite(lam_min)) else None,
            "warnings": warnings,
            "healthy": len(warnings) == 0,
        }
        self.history.append(entry)
        self._prev_mol = mol.copy()
        self._prev_mo = np.asarray(as_numpy(reference.mo_coeff), dtype=np.float64).copy()
        self._prev_occ = np.asarray(as_numpy(reference.mo_occ), dtype=np.float64).copy()
        self._prev_s2 = s2
        return entry


__all__ = [
    "StateTracker",
    "compute_uno_diagnostics",
    "occupied_subspace_min_sigma",
]
