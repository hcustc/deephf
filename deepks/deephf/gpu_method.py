"""GPU-native perturbative DeePHF energy and analytic-gradient methods."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy, deepcopy
import hashlib
import os
import sys
from numbers import Real
from time import perf_counter

import numpy as np
import torch

from deepks.descriptor import (
    AtomicDensityDescriptor,
    spin_summed_ao_density,
    validate_differentiability,
)
from deepks.gpu import (
    DEFAULT_CUDA_DEVICE,
    as_numpy,
    cupy_from_torch,
    require_cuda_device,
    torch_from_array,
)
from deepks.model.model import (
    CorrNet,
    corrnet_is_shell_permutation_invariant,
    model_execution_state_fingerprint,
)
from deepks.model.spin import SpinCorrNet, SpinEnergyModel, SpinEnsemble

from .capabilities import (
    DeePHFCapabilityError,
    model_state_fingerprint,
    validate_force_model,
    validate_model,
    validate_model_output,
)
from .contracts import update_digest
from .driver import validate_atom_indices
from .state_tracker import StateTracker, compute_state_diagnostics


GPU_REFERENCE_TYPES = {
    "gpu4pyscf.scf.hf.RHF": "rhf",
    "gpu4pyscf.scf.uhf.UHF": "uhf",
    "gpu4pyscf.dft.rks.RKS": "rks",
    "gpu4pyscf.dft.uks.UKS": "uks",
}
RESTRICTED_FAMILIES = frozenset(("rhf", "rks"))
DFT_FAMILIES = frozenset(("rks", "uks"))
SUPPORTED_RESPONSE_OPTIONS = frozenset(
    (
        "cphf_tolerance",
        "residual_tolerance",
        "invariant_tolerance",
        "orbital_gap_tolerance",
        "max_cycle",
        "max_refinement_cycles",
        "level_shift",
        "coordinate_block_size",
    )
)


def _qualified_name(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def gpu_reference_family(reference) -> str | None:
    """Identify exact GPU4PySCF molecular references and native DF wrappers."""
    if getattr(reference, "only_dfj", False):
        return None
    reference_type = type(reference)
    family = GPU_REFERENCE_TYPES.get(_qualified_name(reference_type))
    if family is not None:
        return family
    if getattr(reference, "with_df", None) is None or not hasattr(reference, "undo_df"):
        return None
    df_base = "gpu4pyscf.df.df_jk._DFHF"
    bases = {_qualified_name(base) for base in reference_type.__bases__}
    if df_base not in bases or not bases <= (GPU_REFERENCE_TYPES.keys() | {df_base}):
        return None
    try:
        native = reference.undo_df()
    except Exception:
        return None  # An object that cannot unwrap is not a usable native DF reference.
    return GPU_REFERENCE_TYPES.get(_qualified_name(type(native)))


def _validate_gpu_reference_contract(reference, family) -> None:
    """Enforce the integer occupations used by the native response equations."""
    if getattr(reference, "only_dfj", False):
        raise DeePHFCapabilityError("GPU DeePHF requires fitting both Coulomb and exchange")
    mo_occ = getattr(reference, "mo_occ", None)
    if mo_occ is None:
        return
    occupations = as_numpy(mo_occ)
    if occupations.dtype.kind in "biuf" and np.isfinite(occupations).all():
        if family in RESTRICTED_FAMILIES:
            if (
                occupations.ndim == 1
                and np.isin(occupations, (0, 2)).all()
                and occupations.sum() == reference.mol.nelectron
                and reference.mol.spin == 0
            ):
                return
        elif (
            occupations.ndim == 2
            and occupations.shape[0] == 2
            and np.isin(occupations, (0, 1)).all()
            and np.array_equal(occupations.sum(axis=-1), reference.mol.nelec)
        ):
            return
    raise DeePHFCapabilityError(
        f"GPU DeePHF requires finite {family.upper()} integer occupations "
        "with the molecular electron count and spin layout"
    )


@contextmanager
def _ks_stage(name, solver):
    """Time one recovery stage and reuse its measured gradient when tracing."""
    metrics = {}
    if os.environ.get("DEEPHF_SCF_DEBUG") != "1":
        yield metrics
        return

    start = perf_counter()
    try:
        yield metrics
    except Exception as exc:
        print(f"[SCF] {name} converged=False e_tot=n/a residual=n/a "
              f"dt={perf_counter() - start:.2f}s error={type(exc).__name__}",
              file=sys.stderr, flush=True)
        raise
    else:
        elapsed = perf_counter() - start
        solver = metrics.get("solver", solver)
        converged = metrics.get("converged", solver.converged)
        residual = metrics.get("residual")
        if residual is None:
            # Seed solvers (including finite-temperature SCF) have their own
            # orbital gradient. Evaluate it only when a trace was requested.
            try:
                grad = solver.get_grad(solver.mo_coeff, solver.mo_occ,
                                       solver.get_fock(dm=solver.make_rdm1()))
                residual = float(np.linalg.norm(as_numpy(grad)))
            except Exception:
                residual = None  # A backend may not expose this diagnostic.
        norm = "n/a" if residual is None else f"{residual:.3e}"
        rejection = metrics.get("rejection", "")
        print(f"[SCF] {name} converged={converged} e_tot={solver.e_tot} "
              f"residual={norm} dt={elapsed:.2f}s{rejection}", file=sys.stderr, flush=True)


def _accept_stationary_gpu_ks(mf, coeff, occ, solver_energy, *, metrics=None):
    """Install a converged candidate only if it solves the physical GPU problem."""
    import cupy as cp

    dm = mf.make_rdm1(coeff, occ)
    hcore = mf.get_hcore()
    veff = mf.get_veff(mf.mol, dm)
    fock = mf.get_fock(h1e=hcore, vhf=veff, dm=dm)
    energy = float(mf.energy_tot(dm=dm, h1e=hcore, vhf=veff))
    residual = float(cp.linalg.norm(mf.get_grad(coeff, occ, fock)))
    if metrics is not None:
        metrics["residual"] = residual
    grad_tol = mf.conv_tol**0.5 if mf.conv_tol_grad is None else mf.conv_tol_grad
    de = abs(energy - float(solver_energy))
    if not (de <= mf.conv_tol and residual <= grad_tol):
        if os.environ.get("DEEPHF_SCF_DEBUG") == "1":
            if metrics is not None:
                metrics["rejection"] = f" rejected de={de:.3e} grad_tol={grad_tol:.3e}"
            else:
                print(f"[SCF] root rejected de={de:.3e} residual={residual:.3e} "
                      f"grad_tol={grad_tol:.3e}", file=sys.stderr, flush=True)
        return False

    # The Z-vector denominators need the unshifted orbital energies. Rotating
    # within the occupied and virtual spaces leaves the checked density intact.
    mf.mo_energy, mf.mo_coeff = mf.canonicalize(coeff, occ, fock=fock)
    mf.mo_occ, mf.e_tot, mf.converged = occ, energy, True
    return True


def _cpu_ks_seeds(cpu, dm, errors):
    """Generate unshifted energy-DIIS and finite-temperature seeds for GPU refinement."""
    from pyscf.scf import addons, diis

    solver = cpu.copy()
    solver.max_cycle = 50
    solver.level_shift = solver.damp = 0.0
    solver.diis = True  # Give each kernel a fresh DIIS history.
    solver.diis_start_cycle = 5
    for mixer in (diis.ADIIS, diis.EDIIS):
        solver.DIIS = mixer
        try:
            with _ks_stage(f"CPU {mixer.__name__}", solver):
                solver.kernel(dm0=dm)
                dm = solver.make_rdm1()
        except Exception as exc:
            errors.append(f"CPU {mixer.__name__}: {exc}")
            continue
        yield mixer.__name__, dm, (solver.mo_coeff, solver.mo_occ)

    # Keep fractional occupations off both the target and the CPU Newton solver.
    # Separate Fermi levels preserve the alpha/beta populations of a doublet.
    try:
        thermal = addons.smearing_(cpu.copy(), sigma=0.01, method="fermi",
                                   fix_spin=bool(cpu.mol.spin))
        thermal.diis, thermal.DIIS = True, diis.CDIIS
        thermal.max_cycle = solver.max_cycle
        for sigma in (0.01, 0.002):
            thermal.sigma = sigma
            label = f"Fermi smearing (sigma={sigma})"
            with _ks_stage(f"CPU {label}", thermal):
                thermal.kernel(dm0=dm)
                dm = thermal.make_rdm1()
            yield label, dm, None
    except Exception as exc:
        errors.append(f"CPU Fermi smearing: {exc}")


def _recover_gpu_df_ks(mf, soscf_fallback):
    """Recover on the original integer-occupation GPU reference at full tolerance."""
    import cupy as cp

    original_start, original_cycles = mf.diis_start_cycle, mf.max_cycle
    errors = []
    best_orbitals = (mf.mo_coeff, mf.mo_occ)
    best_residual = float("inf")
    last_gpu_soscf_residual = float("inf")

    def remember_seed(coeff, occ, residual=None):
        # Rank integer determinants from either backend on the same unshifted
        # GPU Fock. An unconverged iterate can still be a good Newton seed.
        nonlocal best_orbitals, best_residual
        if residual is None:
            dm = mf.make_rdm1(coeff, occ)
            residual = float(cp.linalg.norm(mf.get_grad(coeff, occ, mf.get_fock(dm=dm))))
        if residual < best_residual:
            best_orbitals, best_residual = (coeff, occ), residual
        return residual

    def verified_gpu_iterate(metrics):
        metrics["converged"] = mf.converged
        if mf.converged and _accept_stationary_gpu_ks(mf, mf.mo_coeff, mf.mo_occ, mf.e_tot,
                                                      metrics=metrics):
            return True
        mf.converged = False
        if soscf_fallback:
            metrics["residual"] = remember_seed(mf.mo_coeff, mf.mo_occ, metrics.get("residual"))
        return False

    def refine_on_gpu(dm, label):
        mf.max_cycle = 100
        with _ks_stage(f"GPU refinement from {label}", mf) as metrics:
            mf.kernel(dm0=dm)
            return verified_gpu_iterate(metrics)

    def try_soscf(ref, backend, label):
        try:
            with _ks_stage(label, ref) as metrics:
                nr = ref.newton()
                metrics["solver"] = nr
                coeff, occ = best_orbitals
                if backend == "GPU":
                    nr.max_cycle = 60
                else:
                    nr.max_cycle, nr.ah_max_cycle = 15, 12
                    coeff, occ = cp.asnumpy(coeff), cp.asnumpy(occ)
                nr.conv_tol, nr.conv_tol_grad = mf.conv_tol, mf.conv_tol_grad
                nr.kernel(coeff, occ)
                if not nr.converged:
                    errors.append(f"{backend} SOSCF did not converge")
                    # A cycle-limited Newton run can still improve the next seed.
                    if nr.mo_coeff is not None and nr.mo_occ is not None:
                        metrics["residual"] = remember_seed(cp.asarray(nr.mo_coeff),
                                                            cp.asarray(nr.mo_occ))
                    return False
                coeff, occ = cp.asarray(nr.mo_coeff), cp.asarray(nr.mo_occ)
                if _accept_stationary_gpu_ks(mf, coeff, occ, nr.e_tot, metrics=metrics):
                    return True
                remember_seed(coeff, occ, metrics["residual"])
            # Refine on the target grid before discarding a converged Newton root.
            if refine_on_gpu(mf.make_rdm1(coeff, occ), label):
                return True
            errors.append(f"{backend} SOSCF root failed unshifted GPU verification")
        except Exception as exc:
            errors.append(f"{backend} SOSCF: {type(exc).__name__}: {exc}")
        return False

    def polish_on_gpu(label):
        nonlocal last_gpu_soscf_residual
        if best_residual < last_gpu_soscf_residual:
            last_gpu_soscf_residual = best_residual
            return try_soscf(mf, "GPU", label)
        return False

    try:
        for label, initial_density in (("current", mf.make_rdm1), ("fresh", mf.get_init_guess)):
            try:
                dm = initial_density()
                last_converged_dm = None
                for shift, damp in ((0.5, 0.5), (0.2, 0.25), (0.05, 0.1), (0., 0.)):
                    with _ks_stage(f"GPU {label} shift={shift} damp={damp}", mf) as metrics:
                        mf.max_cycle = 60 if shift else 100
                        mf.diis_start_cycle = 5 if shift else original_start
                        mf.level_shift, mf.damp = shift, damp
                        try:
                            mf.kernel(dm0=dm)
                        finally:
                            mf.level_shift = mf.damp = 0.
                            mf.diis_start_cycle = original_start
                        was_converged = mf.converged
                        if was_converged:
                            last_converged_dm = mf.make_rdm1()
                        if verified_gpu_iterate(metrics):
                            return
                    if (soscf_fallback and was_converged and best_residual <= 1e-5
                            and polish_on_gpu(f"GPU SOSCF ({label} shift={shift})")):
                        return
                    dm = mf.make_rdm1() if last_converged_dm is None else last_converged_dm
            except Exception as exc:
                errors.append(f"GPU {label} guess: {exc}")
            if soscf_fallback and polish_on_gpu(f"GPU SOSCF ({label})"):
                return

        if soscf_fallback:
            cpu = None
            try:
                cpu = mf.to_cpu()
                dm = cp.asnumpy(mf.make_rdm1(*best_orbitals))
                for label, seed_dm, orbitals in _cpu_ks_seeds(cpu, dm, errors):
                    try:
                        if orbitals is not None:
                            remember_seed(*map(cp.asarray, orbitals))
                        if refine_on_gpu(cp.asarray(seed_dm), f"CPU {label}"):
                            return
                        if polish_on_gpu(f"GPU SOSCF (CPU {label})"):
                            return
                        errors.append(f"CPU {label} seed did not yield a stationary GPU root")
                    except Exception as exc:
                        errors.append(f"GPU refinement from CPU {label}: {exc}")
            except Exception as exc:
                errors.append(f"CPU seed generation: {exc}")

            if cpu is not None and try_soscf(cpu, "CPU", "CPU SOSCF"):
                return
        message = f"GPU DF-KS({mf.xc}) SCF failed to converge"
        if errors:
            message += ": " + "; ".join(errors)
        raise DeePHFCapabilityError(message)
    except BaseException:
        mf.converged = False
        raise
    finally:
        mf.level_shift = mf.damp = 0.
        mf.diis_start_cycle, mf.max_cycle = original_start, original_cycles


def build_gpu_df_ks_reference(
    mol,
    *,
    xc: str = "wb97x",
    disp: str | None = "d3bj",
    auxbasis: str | dict = "def2-svp-jkfit",
    atom_grid: tuple[int, int] | dict = (75, 302),
    prune=None,
    conv_tol: float = 1e-10,
    conv_tol_grad: float | None = 1e-6,
    max_cycle: int = 150,
    dm0=None,
    soscf_fallback: bool = True,
    unrestricted: bool | None = None,
    initial_reference=None,
    verbose: int | None = None,
):
    """Build and converge a GPU4PySCF DF-RKS/UKS reference with robust SCF fallbacks."""
    spin = int(mol.spin)
    use_uks = spin != 0 if unrestricted is None else bool(unrestricted)
    if not use_uks and spin != 0:
        raise ValueError("restricted DF-KS requires molecular spin zero")
    if dm0 is not None and initial_reference is not None:
        raise ValueError("supply only one of dm0 and initial_reference")

    import cupy as cp
    from gpu4pyscf.dft import rks as gpu_rks, uks as gpu_uks

    family = "uks" if use_uks else "rks"
    cls = gpu_uks.UKS if use_uks else gpu_rks.RKS
    mf = cls(mol, xc=xc).density_fit(auxbasis=deepcopy(auxbasis))
    mf.grids.atom_grid = deepcopy(atom_grid)
    mf.grids.prune = prune
    mf.cphf_grids = None
    mf.disp = disp
    if use_uks and spin == 0:
        mf.init_guess_breaksym = 1
    if verbose is not None:
        mf.verbose = verbose
    mf.conv_tol = conv_tol
    mf.conv_tol_grad = conv_tol_grad
    mf.max_cycle = max_cycle
    if initial_reference is not None:
        from .backends.hf import projected_seed, validate_seed

        validate_seed(initial_reference, mf, family)
        dm0 = projected_seed(initial_reference, mol)
    if dm0 is not None:
        dm0 = cp.asarray(dm0)

    mf.kernel(dm0=dm0)
    if not mf.converged:
        _recover_gpu_df_ks(mf, soscf_fallback)
    cp.cuda.Stream.null.synchronize()
    mf._deepks_df_ks_spec = deepcopy({
        "family": family,
        "unrestricted": use_uks,
        "xc": xc,
        "disp": disp,
        "auxbasis": auxbasis,
        "atom_grid": atom_grid,
        "prune": prune,
        "conv_tol": conv_tol,
        "conv_tol_grad": conv_tol_grad,
        "max_cycle": max_cycle,
        "soscf_fallback": soscf_fallback,
        "verbose": mf.verbose,
    })
    return mf


def is_gpu_reference(reference) -> bool:
    """Return whether a reference belongs to the supported GPU-native tier."""
    return gpu_reference_family(reference) is not None


def _validate_response_options(options) -> dict:
    if options is None:
        return {}
    if not isinstance(options, dict):
        try:
            options = dict(options)
        except (TypeError, ValueError) as error:
            raise TypeError("response_options must be a mapping") from error
    unknown = sorted(set(options) - SUPPORTED_RESPONSE_OPTIONS)
    if unknown:
        raise ValueError(
            "unsupported GPU direct-response options: " + ", ".join(unknown)
        )
    return options


def _finite_real_scalar(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise DeePHFCapabilityError(f"{name} must be a real scalar") from error
    result = float(value)
    if not np.isfinite(result):
        raise DeePHFCapabilityError(f"{name} must be finite")
    return result


def _gpu_preconditioned_gmres(matvec, rhs, apply_precond, xp, *, rtol, max_iter, restart=None):
    """Solve a real system from zero with left-preconditioned GMRES.

    Return the solution, convergence flag, number of operator applications, and
    relative preconditioned residual (estimated by Givens rotations within a
    cycle). Explicit residual evaluations at restarts also count toward max_iter.
    """
    rhs = xp.asarray(rhs, dtype=xp.float64)
    solution = xp.zeros_like(rhs)
    residual = apply_precond(rhs)
    beta = rhs_norm = float(xp.linalg.norm(residual))
    if beta == 0.0:
        return solution, True, 0, 0.0
    if not np.isfinite(beta):
        return solution, False, 0, np.inf

    if restart is None:
        restart = min(max(max_iter, 200), rhs.size)
    if restart <= 0 or max_iter <= 0:
        raise ValueError("GMRES restart and max_iter must be positive")
    width = min(restart, max_iter, rhs.size)
    basis = xp.empty((width, rhs.size), dtype=rhs.dtype)
    hessenberg = np.zeros((width + 1, width))
    cosines, sines = np.empty(width), np.empty(width)
    rotated_rhs = np.empty(width + 1)

    matvecs = 0
    rel_res = 1.0
    while matvecs < max_iter and rel_res > rtol:
        steps = min(width, max_iter - matvecs)
        basis[0] = residual / beta
        rotated_rhs[0] = beta
        for j in range(steps):
            w = apply_precond(matvec(basis[j]))
            matvecs += 1
            # Two MGS passes (DGKS reorthogonalization). Accumulate both
            # projections on device before transferring the small column.
            projections = xp.zeros(j + 2, dtype=rhs.dtype)
            for _ in range(2):
                for i in range(j + 1):
                    dot = xp.dot(basis[i], w)
                    projections[i] += dot
                    w = w - dot * basis[i]
            projections[-1] = xp.linalg.norm(w)
            column = hessenberg[:j + 2, j]
            column[:] = projections.get() if hasattr(projections, "get") else projections
            if not np.isfinite(column).all():
                return solution, False, matvecs, np.inf
            h_next = column[-1]

            for i in range(j):
                a, b = column[i:i + 2]
                c, s = cosines[i], sines[i]
                column[i:i + 2] = (c * a + s * b, -s * a + c * b)
            radius = np.hypot(column[j], h_next)
            if radius == 0.0:
                # The operator supplied no new direction for this residual.
                return solution, False, matvecs, beta / rhs_norm
            c, s = column[j] / radius, h_next / radius
            cosines[j], sines[j] = c, s
            column[j:j + 2] = (radius, 0.0)
            rotated_rhs[j:j + 2] = (c * rotated_rhs[j], -s * rotated_rhs[j])
            rel_res = abs(rotated_rhs[j + 1]) / rhs_norm
            if rel_res <= rtol or h_next == 0.0:
                break
            if j + 1 < steps:
                basis[j + 1] = w / h_next

        used = j + 1
        weights = np.linalg.solve(hessenberg[:used, :used], rotated_rhs[:used])
        solution += xp.asarray(weights) @ basis[:used]
        if rel_res <= rtol or matvecs == max_iter:
            break
        residual = apply_precond(rhs - matvec(solution))
        matvecs += 1
        beta = float(xp.linalg.norm(residual))
        rel_res = beta / rhs_norm

    return solution, bool(rel_res <= rtol), matvecs, float(rel_res)


class GPUDeePHF:
    """Evaluate DeePHF energy and its complete direct derivative on CUDA."""

    reference_family = "rhf"

    def __init__(
        self,
        reference,
        model,
        projector_basis=None,
        device=DEFAULT_CUDA_DEVICE,
        response_options=None,
        adjoint_options=None,
    ):
        family = gpu_reference_family(reference)
        if family != self.reference_family:
            raise DeePHFCapabilityError(
                f"{type(self).__name__} requires an exact GPU4PySCF "
                f"{self.reference_family.upper()} reference"
            )
        if not bool(getattr(reference, "converged", False)):
            raise DeePHFCapabilityError("the GPU4PySCF reference must be converged")
        _validate_gpu_reference_contract(reference, family)
        self.device = require_cuda_device(device)
        if isinstance(model, str):
            model = CorrNet.load(model, strict=True).double()
        if isinstance(model, torch.nn.Module):
            model = model.to(self.device).eval()
        self.reference = reference
        self.model = model
        self._is_spin_model = isinstance(self.model, SpinEnergyModel)
        if projector_basis is None:
            projector_basis = (
                self.model.projector_basis
                if self._is_spin_model
                else getattr(model, "_pbas", None)
            )
        desc_device = "cpu" if self._is_spin_model else self.device
        self._descriptor = AtomicDensityDescriptor(
            reference.mol,
            projector_basis,
            device=desc_device,
        )
        if not self._is_spin_model:
            validate_model(
                self.model,
                self._descriptor.projector_basis,
                self._descriptor.n_features,
            )
        elif self.model.relative_cutoff_angstrom is not None:
            raise DeePHFCapabilityError(
                "relative-spin checkpoints support energy-only inference"
            )
        self.response_options = _validate_response_options(response_options)
        self.adjoint_options = {} if adjoint_options is None else dict(adjoint_options)
        self.converged = True
        self._operation_counts = {}
        self._clear_cached_results()

    def _clear_cached_results(self) -> None:
        self.e_base = None
        self.e_corr = None
        self.e_tot = None
        self._workspace = None
        self._cache_token = None
        self._descriptor_values = None
        self._sensitivity = None
        self._spin_potential = None
        self._spin_explicit = None
        self._density = None
        self._spin_density = None
        self._gradient = None
        self._gradient_options = None
        self._gradient_token = None
        self._operation_counts.clear()

    @property
    def mol(self):
        return self.reference.mol

    @property
    def n_descriptor_atoms(self) -> int:
        return self._descriptor.n_descriptor_atoms

    @property
    def n_descriptor_features(self) -> int:
        return self._descriptor.n_features

    @property
    def operation_counts(self) -> dict:
        return dict(self._operation_counts)

    def _model_cache_fingerprint(self) -> str:
        def mode_and_hooks(model):
            return (model.training, bool(model._forward_hooks), bool(model._forward_pre_hooks))

        def spin_fingerprint(model):
            digest = hashlib.sha256()
            update_digest(digest, (
                model_execution_state_fingerprint(model.network),
                model.local_spin, model.nominal_spin, model.spectrum_tau,
                model.relative_cutoff_angstrom, model.mask_relative_spin,
                model.shell_sizes, mode_and_hooks(model),
            ))
            return digest.hexdigest()

        if self.model is None:
            return "none"
        if isinstance(self.model, SpinCorrNet):
            return spin_fingerprint(self.model)
        if isinstance(self.model, SpinEnsemble):
            digest = hashlib.sha256()
            update_digest(digest, (
                mode_and_hooks(self.model),
                tuple(spin_fingerprint(member) for member in self.model.members),
            ))
            return digest.hexdigest()
        return model_state_fingerprint(self.model)

    def _state_cache_token(self) -> str:
        from .workflow import _reference_state_fingerprint

        digest = hashlib.sha256()
        update_digest(digest, (
            _reference_state_fingerprint(self.reference),
            self._model_cache_fingerprint(),
        ))
        return digest.hexdigest()

    @contextmanager
    def _controlled_calculation(self):
        initial_state = self._state_cache_token()
        changed_message = "the DeePHF scientific state changed during the controlled calculation"
        try:
            yield self
        finally:
            try:
                final_state = self._state_cache_token()
            except Exception as error:
                self._clear_cached_results()
                raise DeePHFCapabilityError(changed_message) from error
            if final_state != initial_state:
                self._clear_cached_results()
                raise DeePHFCapabilityError(changed_message)

    def _descriptor_rank_bound(self) -> int:
        occupations = as_numpy(self.reference.mo_occ)
        occupied_count = int(np.count_nonzero(occupations > 0))
        if self.reference_family in RESTRICTED_FAMILIES:
            return occupied_count
        return min(int(self.mol.nao), occupied_count)

    def _element_constant(self) -> float:
        if self.model is None:
            return 0.0
        if self._is_spin_model:
            from deepks.descriptor import descriptor_atom_indices

            elements = [
                int(self.mol.atom_charge(i)) for i in descriptor_atom_indices(self.mol)
            ]
            return _finite_real_scalar(
                self.model.element_offset(elements),
                "spin correction model element constant",
            )
        getter = getattr(self.model, "get_elem_const", None)
        if getter is None:
            return 0.0
        value = getter([int(charge) for charge in self.mol.atom_charges()])
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise DeePHFCapabilityError(
                    "the correction model element constant must be scalar"
                )
            value = value.detach().item()
        else:
            array = np.asarray(value)
            if array.shape != ():
                raise DeePHFCapabilityError(
                    "the correction model element constant must be scalar"
                )
            value = array.item()
        return _finite_real_scalar(value, "correction model element constant")

    def _evaluate_spin_model(self, ao_density):
        """Compute spin features, energy and its derivatives without publishing results."""
        density = torch.as_tensor(ao_density, dtype=torch.float64).requires_grad_(True)
        descriptor = copy(self._descriptor)
        overlaps = tuple(o.detach().clone().requires_grad_(True) for o in descriptor.overlap_shells)
        descriptor.overlap_shells = overlaps
        with torch.enable_grad():
            features = descriptor.spin_features(density, self.mol.spin)
            validate_differentiability(
                features[:, : descriptor.n_features].detach().cpu().numpy(),
                descriptor.shell_sizes,
                self._descriptor_rank_bound(),
                symmetric_function=bool(self.model.spectrum_tau),
                gap_atol=1e-13,
                gap_rtol=1e-12,
            )
            model_output = validate_model_output(self.model, features)
            if model_output.requires_grad:
                potential, *projector_slopes = torch.autograd.grad(
                    model_output,
                    (density, *overlaps),
                    allow_unused=True,
                )
            else:
                potential, projector_slopes = None, (None,) * len(overlaps)

        if potential is None:
            potential = torch.zeros_like(density)
        explicit = np.zeros((self.mol.natm, 3), dtype=np.float64)
        ao_atoms = np.repeat(
            np.arange(self.mol.natm),
            np.diff(self.mol.aoslice_by_atom()[:, 2:]).ravel(),
        )
        for slope, derivative in zip(
            projector_slopes, self._descriptor.derivative_overlap_shells()
        ):
            if slope is None:
                continue
            product = derivative.numpy() * slope.detach().cpu().numpy()[None, ...]
            np.add.at(
                explicit,
                list(self._descriptor.descriptor_atom_indices),
                product.sum((1, 3)).T,
            )
            np.add.at(explicit, ao_atoms, -product.sum((2, 3)).T)

        spin_potential = potential.detach().cpu().numpy()
        if not np.isfinite(spin_potential).all() or not np.isfinite(explicit).all():
            raise DeePHFCapabilityError("the spin correction derivatives are invalid")
        return model_output, features.detach(), spin_potential, explicit

    def _evaluate_scalar_model(self, total_density):
        """Compute a scalar correction and its descriptor sensitivity."""
        workspace = self._descriptor.derivative_workspace(total_density)
        descriptor_values = workspace.descriptor_values.detach()
        descriptor_values.requires_grad_(self.model is not None)
        if self.model is None:
            model_output = torch.zeros((), dtype=torch.float64, device=self.device)
            sensitivity = torch.zeros_like(descriptor_values)
        else:
            validate_force_model(self.model)
            with torch.enable_grad():
                model_output = validate_model_output(self.model, descriptor_values)
            if model_output.requires_grad:
                (sensitivity,) = torch.autograd.grad(
                    model_output,
                    descriptor_values,
                    torch.ones_like(model_output),
                    allow_unused=True,
                )
            else:
                sensitivity = None
            if sensitivity is None:
                sensitivity = torch.zeros_like(descriptor_values)
        if (
            sensitivity.shape != descriptor_values.shape
            or sensitivity.dtype != torch.float64
            or sensitivity.is_complex()
            or not bool(torch.isfinite(sensitivity).all().item())
        ):
            raise DeePHFCapabilityError(
                "the correction model descriptor sensitivity is invalid"
            )
        if self.model is not None:
            validate_differentiability(
                descriptor_values.detach().cpu().numpy(),
                self._descriptor.shell_sizes,
                self._descriptor_rank_bound(),
                sensitivity.detach().cpu().numpy(),
                symmetric_function=corrnet_is_shell_permutation_invariant(
                    self.model
                ),
            )
        return workspace, model_output, descriptor_values, sensitivity.detach()

    def _evaluate_model(self) -> None:
        try:
            _validate_gpu_reference_contract(self.reference, self.reference_family)
            token = self._state_cache_token()
        except Exception:
            self._clear_cached_results()
            raise
        if self._workspace is not None and self._cache_token == token:
            return
        self._clear_cached_results()
        e_base = _finite_real_scalar(self.reference.e_tot, "GPU4PySCF reference energy")
        ao_density = self.reference.make_rdm1()
        if self._is_spin_model:
            ao_density = as_numpy(ao_density)
        if ao_density.dtype.kind not in "biuf":
            raise DeePHFCapabilityError("the GPU4PySCF AO density must be real")
        nao = self.mol.nao
        expected_shape = (nao, nao) if self.reference_family in RESTRICTED_FAMILIES else (2, nao, nao)
        if ao_density.shape != expected_shape:
            raise DeePHFCapabilityError("the GPU4PySCF AO density has an invalid shape")
        total_density = spin_summed_ao_density(ao_density)
        density = torch_from_array(total_density, device=self.device)
        spin_density = (
            torch_from_array(ao_density, device=self.device) if ao_density.ndim == 3 else None
        )
        if not bool(torch.isfinite(density).all()) or (
            spin_density is not None and not bool(torch.isfinite(spin_density).all())
        ):
            raise DeePHFCapabilityError("the GPU4PySCF AO density must be finite")

        spin_potential = spin_explicit = None
        if self._is_spin_model:
            model_output, descriptor_values, spin_potential, spin_explicit = (
                self._evaluate_spin_model(ao_density)
            )
            workspace = True
            sensitivity = torch.ones((1,), dtype=torch.float64)
        else:
            workspace, model_output, descriptor_values, sensitivity = (
                self._evaluate_scalar_model(total_density)
            )
        if not bool(torch.isfinite(descriptor_values).all()):
            raise DeePHFCapabilityError("the GPU DeePHF descriptor is invalid")
        e_corr = _finite_real_scalar(
            model_output.detach().item() + self._element_constant(),
            "DeePHF correction energy",
        )
        e_tot = _finite_real_scalar(e_base + e_corr, "DeePHF total energy")

        self.e_base, self.e_corr, self.e_tot = e_base, e_corr, e_tot
        self._density, self._spin_density = density, spin_density
        self._descriptor_values, self._sensitivity = descriptor_values, sensitivity
        self._spin_potential, self._spin_explicit = spin_potential, spin_explicit
        self._workspace, self._cache_token = workspace, token

    def kernel(self) -> float:
        """Return the perturbatively corrected total energy in Hartree."""
        self._evaluate_model()
        return self.e_tot

    def ao_density(self) -> np.ndarray:
        self._evaluate_model()
        return as_numpy(self._density)

    def descriptor(self) -> np.ndarray:
        self._evaluate_model()
        return self._descriptor_values.detach().cpu().numpy().copy()

    def correction_sensitivity(self) -> np.ndarray:
        self._evaluate_model()
        return self._sensitivity.detach().cpu().numpy().copy()

    def _solver_controls(self, options) -> tuple[float, int, float]:
        tolerance = float(
            options.get(
                "cphf_tolerance",
                getattr(self.reference, "conv_tol_cpscf", 1.0e-12),
            )
        )
        max_cycle = int(options.get("max_cycle", 100))
        level_shift = float(options.get("level_shift", 0.0))
        if tolerance <= 0.0 or not np.isfinite(tolerance):
            raise ValueError("cphf_tolerance must be finite and positive")
        if max_cycle <= 0:
            raise ValueError("max_cycle must be positive")
        if level_shift < 0.0 or not np.isfinite(level_shift):
            raise ValueError("level_shift must be finite and nonnegative")
        return tolerance, max_cycle, level_shift

    def _overlap_mo_derivative_restricted(self, coefficient, occupation, shape):
        import cupy
        from gpu4pyscf.pbc.gto.int1e import int1e_ipovlp

        occupied = coefficient[:, occupation > 0]
        derivative = -int1e_ipovlp(self.mol)
        result = cupy.empty(shape, dtype=cupy.float64)
        for atom_index, (_shell0, _shell1, ao0, ao1) in enumerate(
            self.mol.aoslice_by_atom()
        ):
            ao_derivative = cupy.zeros(
                (3, self.mol.nao, self.mol.nao), dtype=cupy.float64
            )
            ao_derivative[:, ao0:ao1] += derivative[:, ao0:ao1]
            ao_derivative[:, :, ao0:ao1] += derivative[:, ao0:ao1].transpose(
                0, 2, 1
            )
            result[atom_index] = cupy.einsum(
                "mp,xmn,ni->xpi",
                coefficient,
                ao_derivative,
                occupied,
            )
        return result

    def _overlap_mo_derivative_unrestricted(self, coefficient, occupation, shapes):
        return tuple(
            self._overlap_mo_derivative_restricted(
                coefficient[spin], occupation[spin], shapes[spin]
            )
            for spin in range(2)
        )

    @staticmethod
    def _restricted_density_response(coefficient, occupation, mo_response):
        import cupy

        occupied = coefficient[:, occupation > 0]
        coefficient_response = cupy.einsum(
            "mp,bxpi->bxmi", coefficient, mo_response
        )
        one_sided = cupy.einsum(
            "bxmi,ni->bxmn", coefficient_response, occupied
        )
        return 2.0 * (one_sided + one_sided.transpose(0, 1, 3, 2))

    @staticmethod
    def _unrestricted_density_response(coefficient, occupation, mo_response):
        import cupy

        responses = []
        for spin in range(2):
            occupied = coefficient[spin][:, occupation[spin] > 0]
            coefficient_response = cupy.einsum(
                "mp,bxpi->bxmi", coefficient[spin], mo_response[spin]
            )
            one_sided = cupy.einsum(
                "bxmi,ni->bxmn", coefficient_response, occupied
            )
            responses.append(one_sided + one_sided.transpose(0, 1, 3, 2))
        return tuple(responses)

    def _prepare_hessian_driver(self):
        """Bind moving-grid and orbital response to the reference SCF quadrature."""
        hessian = self.reference.Hessian()
        if getattr(self.reference, "with_df", None) is not None:
            hessian.auxbasis_response = 1
        if self.reference_family not in DFT_FAMILIES:
            return hessian

        hessian.grid_response = True
        grids = getattr(self.reference, "grids", None)
        aligned_grids = None
        if grids is not None:
            aligned_grids = copy(grids)
            alignment = int(getattr(aligned_grids, "alignment", 128))
            if alignment <= 1 or alignment % 128:
                aligned_grids.alignment = 128
                aligned_grids.coords = aligned_grids.weights = None
                if hasattr(aligned_grids, "non0tab"):
                    aligned_grids.non0tab = None
            hessian.grids = aligned_grids

        # GPU4PySCF's gen_vind reads the grids from Hessian.base. Shallow-clone
        # via __dict__ because SCF.__getstate__ drops _numint, _eri, and caches.
        if hasattr(hessian, "base") and (
            getattr(self.reference, "cphf_grids", None) is not None or aligned_grids is not grids
        ):
            if hasattr(self.reference, "__dict__"):
                base = object.__new__(type(self.reference))
                base.__dict__.update(self.reference.__dict__)
            else:
                base = copy(self.reference)
            base.cphf_grids = None
            if aligned_grids is not None:
                base.grids = aligned_grids
            hessian.base = base
        return hessian

    def _density_response(self, options, *, return_spin_components: bool = False):
        import cupy

        tolerance, max_cycle, level_shift = self._solver_controls(options)
        coefficient = self.reference.mo_coeff
        occupation = self.reference.mo_occ
        hessian = self._prepare_hessian_driver()
        h1mo = hessian.make_h1(coefficient, occupation)
        vind = hessian.gen_vind(coefficient, occupation)
        if self.reference_family in RESTRICTED_FAMILIES:
            from gpu4pyscf.scf import cphf

            perturbation_shape = h1mo.shape[:2]
            overlap = self._overlap_mo_derivative_restricted(
                coefficient,
                occupation,
                h1mo.shape,
            )
            mo_response, _orbital_energy_response = cphf.solve(
                vind,
                self.reference.mo_energy,
                occupation,
                h1mo.reshape(-1, *h1mo.shape[-2:]),
                overlap.reshape(-1, *overlap.shape[-2:]),
                max_cycle=max_cycle,
                tol=tolerance,
                verbose=self.reference.verbose,
                level_shift=level_shift,
            )
            mo_response = mo_response.reshape(
                *perturbation_shape, *mo_response.shape[-2:]
            )
            result = self._restricted_density_response(
                coefficient, occupation, mo_response
            )
            if return_spin_components:
                return (result,)
        else:
            from gpu4pyscf.scf import ucphf

            overlap = self._overlap_mo_derivative_unrestricted(
                coefficient,
                occupation,
                (h1mo[0].shape, h1mo[1].shape),
            )
            perturbation_shape = h1mo[0].shape[:2]
            mo_response, _orbital_energy_response = ucphf.solve(
                vind,
                self.reference.mo_energy,
                occupation,
                tuple(
                    value.reshape(-1, *value.shape[-2:]) for value in h1mo
                ),
                tuple(
                    value.reshape(-1, *value.shape[-2:]) for value in overlap
                ),
                max_cycle=max_cycle,
                tol=tolerance,
                verbose=self.reference.verbose,
                level_shift=level_shift,
            )
            mo_response = tuple(
                value.reshape(*perturbation_shape, *value.shape[-2:])
                for value in mo_response
            )
            spin_response = self._unrestricted_density_response(
                coefficient, occupation, mo_response
            )
            if return_spin_components:
                self._operation_counts["gpu_direct_response_solves"] = 1
                return spin_response
            result = spin_response[0] + spin_response[1]
        if (
            result.shape
            != (self.mol.natm, 3, self.mol.nao, self.mol.nao)
            or result.dtype != cupy.float64
            or not bool(cupy.isfinite(result).all().item())
        ):
            raise DeePHFCapabilityError(
                "the GPU coupled-perturbed density response is invalid"
            )
        self._operation_counts["gpu_direct_response_solves"] = 1
        return result

    def _zvector_response_gradient(self, potentials_cp, options):
        """Single merged scalar Z-vector orbital-relaxation gradient on GPU.

        Handles both restricted (1 potential matrix, w=2) and unrestricted
        (2 spin potential matrices V_alpha, V_beta, w=1) references using
        GPU4PySCF Hessian().gen_vind and make_h1.
        """
        import cupy

        if "cphf_tolerance" not in options:
            default_rtol = min(float(getattr(self.reference, "conv_tol_cpscf", 1.0e-10)), 1.0e-10)
            options = {**options, "cphf_tolerance": default_rtol}
        rtol, max_cycle, level_shift = self._solver_controls(options)
        coefficient = self.reference.mo_coeff
        occupation = self.reference.mo_occ
        mo_energy = self.reference.mo_energy
        hessian = self._prepare_hessian_driver()
        # make_h1 includes the moving-grid XC response in the nuclear perturbation.
        h1mo = hessian.make_h1(coefficient, occupation)
        vind = hessian.gen_vind(coefficient, occupation)

        restricted = self.reference_family in RESTRICTED_FAMILIES
        weight = 2.0 if restricted else 1.0
        if restricted:
            coeffs = (coefficient,)
            occs = (occupation,)
            energies = (mo_energy,)
            h1s = (h1mo,)
            s1s = (
                self._overlap_mo_derivative_restricted(
                    coefficient, occupation, h1mo.shape
                ),
            )
            pots = (0.5 * (potentials_cp + potentials_cp.T),)
        else:
            coeffs = (coefficient[0], coefficient[1])
            occs = (occupation[0], occupation[1])
            energies = (mo_energy[0], mo_energy[1])
            h1s = (h1mo[0], h1mo[1])
            s1s = self._overlap_mo_derivative_unrestricted(
                coefficient, occupation, (h1mo[0].shape, h1mo[1].shape)
            )
            pots = tuple(0.5 * (p + p.T) for p in potentials_cp)

        occ_idx = [o > 0 for o in occs]
        vir_idx = [~idx for idx in occ_idx]
        nmo = [int(c.shape[1]) for c in coeffs]
        nocc = [int(cupy.count_nonzero(idx)) for idx in occ_idx]
        nvir = [nm - no for nm, no in zip(nmo, nocc)]
        vo_sizes = [nv * no for nv, no in zip(nvir, nocc)]
        full_sizes = [nm * no for nm, no in zip(nmo, nocc)]

        rhs_blocks = []
        gap_blocks = []
        for s in range(len(coeffs)):
            c_occ = coeffs[s][:, occ_idx[s]]
            c_vir = coeffs[s][:, vir_idx[s]]
            vo_v = c_vir.T @ pots[s] @ c_occ
            rhs_blocks.append((2.0 * weight * vo_v).ravel())
            e_occ = energies[s][occ_idx[s]]
            e_vir = energies[s][vir_idx[s]]
            gap_blocks.append((e_vir[:, None] - e_occ[None, :]).ravel())

        rhs_z = cupy.concatenate(rhs_blocks)
        gaps = cupy.concatenate(gap_blocks)
        diag = gaps + level_shift
        n_vo = int(rhs_z.size)

        def _embed_vo(vo_cp):
            full_blocks = []
            offset = 0
            for s in range(len(coeffs)):
                sz = vo_sizes[s]
                v_blk = vo_cp[offset : offset + sz].reshape(nvir[s], nocc[s])
                offset += sz
                f_blk = cupy.zeros((nmo[s], nocc[s]), dtype=cupy.float64)
                f_blk[vir_idx[s], :] = v_blk
                full_blocks.append(f_blk.reshape(1, full_sizes[s]))
            return cupy.concatenate(full_blocks, axis=1)

        def _extract_blocks(full_out):
            vo_list, oo_list = [], []
            foff = 0
            for s in range(len(coeffs)):
                fsz = full_sizes[s]
                f_blk = full_out[0, foff : foff + fsz].reshape(nmo[s], nocc[s])
                foff += fsz
                vo_list.append(f_blk[vir_idx[s], :])
                oo_list.append(f_blk[occ_idx[s], :])
            return vo_list, oo_list

        def _apply_response(x_cp):
            vo_list, oo_list = _extract_blocks(vind(_embed_vo(x_cp)))
            return gaps * x_cp + cupy.concatenate([v.ravel() for v in vo_list]), oo_list

        def _matvec_cp(x_cp):
            return _apply_response(x_cp)[0]

        diag_safe = cupy.where(
            cupy.abs(diag) >= 1.0e-3, diag, cupy.where(diag >= 0.0, 1.0e-3, -1.0e-3)
        )
        total_max_iter = max(max_cycle, 200)
        z_cp, converged, matvecs, rel_res = _gpu_preconditioned_gmres(
            _matvec_cp, rhs_z, lambda x: x / diag_safe, cupy,
            rtol=rtol, max_iter=total_max_iter, restart=min(total_max_iter, n_vo),
        )
        if not converged or not bool(cupy.isfinite(z_cp).all()):
            raise DeePHFCapabilityError(
                f"GPU scalar Z-vector GMRES failed (matvecs={matvecs}, "
                f"relative preconditioned residual={rel_res:.3e}, rtol={rtol:.3e})"
            )

        # The OO contraction already needs vind(z). Its VO block also checks
        # the true preconditioned residual without an extra Hessian application.
        az_cp, pi_oo_list = _apply_response(z_cp)
        residual_norm = cupy.linalg.norm((rhs_z - az_cp) / diag_safe)
        target_norm = rtol * cupy.linalg.norm(rhs_z / diag_safe)
        if not bool(residual_norm <= target_norm):
            raise DeePHFCapabilityError(
                f"GPU scalar Z-vector GMRES residual {float(residual_norm):.3e} "
                f"exceeds target {float(target_norm):.3e} after {matvecs} matvecs"
            )

        grad_resp = cupy.zeros((self.mol.natm, 3), dtype=cupy.float64)
        offset = 0
        for s in range(len(coeffs)):
            sz = vo_sizes[s]
            z_s = z_cp[offset : offset + sz].reshape(nvir[s], nocc[s])
            offset += sz
            c_occ = coeffs[s][:, occ_idx[s]]
            e_occ = energies[s][occ_idx[s]]
            h1_vo = h1s[s][:, :, vir_idx[s], :]
            s1_vo = s1s[s][:, :, vir_idx[s], :]
            s1_oo = s1s[s][:, :, occ_idx[s], :]

            # 1) VO response: -Tr[z^T (h1_vo - s1_vo * eps_occ)]
            grad_resp -= cupy.einsum("ai,bxai->bx", z_s, h1_vo - s1_vo * e_occ[None, None, None, :])
            # 2) OO Pulay and induced-potential response from S1_oo (0.5 factor matches PySCF/GPU4PySCF vind convention).
            oo_v = c_occ.T @ pots[s] @ c_occ
            grad_resp -= weight * cupy.einsum("ij,bxij->bx", oo_v, s1_oo)
            grad_resp += 0.5 * cupy.einsum("ij,bxij->bx", pi_oo_list[s], s1_oo)

        self._operation_counts["gpu_zvector_solves"] = 1
        self._operation_counts["gpu_zvector_matvecs"] = int(matvecs)
        return grad_resp

    def _analytic_gradient(
        self, atom_indices=None, response_options=None, *, backend="direct"
    ) -> np.ndarray:
        try:
            _validate_gpu_reference_contract(self.reference, self.reference_family)
        except DeePHFCapabilityError:
            self._clear_cached_results()
            raise
        self._evaluate_model()
        effective_options = {
            **self.response_options,
            **_validate_response_options(response_options),
        }
        option_key = (backend, tuple(sorted(effective_options.items())))
        if (
            self._gradient is None
            or self._gradient_options != option_key
            or self._gradient_token != self._cache_token
        ):
            import cupy

            native_driver = self._native_gradient_driver()
            native = cupy.asarray(native_driver.kernel(), dtype=cupy.float64)
            if self._is_spin_model:
                explicit = cupy.asarray(self._spin_explicit, dtype=cupy.float64)
                pot_cp = cupy.asarray(self._spin_potential, dtype=cupy.float64)
                if backend == "zvector":
                    response = self._zvector_response_gradient(pot_cp, effective_options)
                else:
                    spin_resp = self._density_response(
                        effective_options, return_spin_components=True
                    )
                    if self.reference_family in RESTRICTED_FAMILIES:
                        response = cupy.einsum("ij,bxij->bx", pot_cp, spin_resp[0])
                    else:
                        response = cupy.einsum(
                            "ij,bxij->bx", pot_cp[0], spin_resp[0]
                        ) + cupy.einsum("ij,bxij->bx", pot_cp[1], spin_resp[1])
                total = native + explicit + response
            elif bool(torch.count_nonzero(self._sensitivity).item()):
                explicit, objective = self._workspace.correction_derivatives_tensor(
                    self._sensitivity
                )
                obj_cp = cupy_from_torch(objective)
                if backend == "zvector":
                    pot_in = obj_cp if self.reference_family in RESTRICTED_FAMILIES else (obj_cp, obj_cp)
                    response = self._zvector_response_gradient(pot_in, effective_options)
                else:
                    response_density = self._density_response(effective_options)
                    response = cupy.einsum(
                        "ij,bxij->bx", obj_cp, response_density
                    )
                total = native + cupy_from_torch(explicit) + response
            else:
                total = native
            if (
                total.shape != (self.mol.natm, 3)
                or total.dtype != cupy.float64
                or not bool(cupy.isfinite(total).all().item())
            ):
                raise DeePHFCapabilityError("the GPU DeePHF gradient is invalid")
            self._gradient = total
            self._gradient_options = option_key
            self._gradient_token = self._cache_token
        selected = validate_atom_indices(self.mol, atom_indices)
        values = self._gradient if selected is None else self._gradient[list(selected)]
        return np.array(as_numpy(values), dtype=np.float64, copy=True, order="C")

    def _native_gradient_driver(self):
        """Build the complete native reference gradient on the active backend."""
        driver = self.reference.nuc_grad_method()
        if getattr(self.reference, "with_df", None) is not None:
            driver.auxbasis_response = True
        if self.reference_family not in DFT_FAMILIES:
            return driver
        driver.grid_response = True
        grids = self.reference.grids
        alignment = int(grids.alignment)
        if alignment <= 1 or alignment % 128:
            driver.grids = copy(grids)
            driver.grids.alignment = 128
        return driver

    def state_diagnostics(self, *, tracker: StateTracker | None = None, lam_min: float | None = None) -> dict:
        """Compute zero-overhead UNO/<S^2>/continuity diagnostics for this state."""
        if tracker is not None:
            return tracker.record(self.reference, lam_min=lam_min)
        diagnostics = compute_state_diagnostics(self.reference, lam_min=lam_min)
        diagnostics["s2"] = round(diagnostics["s2"], 5)
        return diagnostics

    def nuc_grad_method(
        self,
        *,
        backend="direct",
        retain_details=False,
        **backend_options,
    ):
        if backend not in ("direct", "zvector"):
            raise DeePHFCapabilityError(
                "GPU-native DeePHF supports 'direct' and 'zvector' analytic-gradient backends"
            )
        if backend_options:
            merged = {**self.response_options, **backend_options}
            _validate_response_options(merged)
        return GPUDeePHFGradients(self, backend=backend, options=backend_options)

    def gradient(self, *, backend="direct", **backend_options) -> np.ndarray:
        return self.nuc_grad_method(
            backend=backend, **backend_options
        ).kernel()

    def forces(self, *, backend="direct", **backend_options) -> np.ndarray:
        return -self.gradient(backend=backend, **backend_options)


class GPUUHFDeePHF(GPUDeePHF):
    """GPU-native perturbative DeePHF around an unrestricted HF reference."""

    reference_family = "uhf"


class GPURKSDeePHF(GPUDeePHF):
    """GPU-native perturbative DeePHF around a restricted KS reference."""

    reference_family = "rks"


class GPUUKSDeePHF(GPUDeePHF):
    """GPU-native perturbative DeePHF around an unrestricted KS reference."""

    reference_family = "uks"


GPU_METHOD_CLASSES = {
    "rhf": GPUDeePHF,
    "uhf": GPUUHFDeePHF,
    "rks": GPURKSDeePHF,
    "uks": GPUUKSDeePHF,
}


class GPUDeePHFGradients:
    """Complete GPU-native DeePHF analytic gradient (direct or scalar Z-vector)."""

    def __init__(self, method, *, backend="direct", options=None):
        if not isinstance(method, GPUDeePHF):
            raise TypeError("GPUDeePHFGradients requires a GPUDeePHF method")
        self.base = method
        self.backend = backend
        self.response_options = dict(options or {})
        self.mol = method.mol
        self.de = None

    def kernel(self, atmlst=None) -> np.ndarray:
        self.de = self.base._analytic_gradient(
            atmlst,
            response_options=self.response_options,
            backend=self.backend,
        )
        return self.de.copy()

    def run(self, atmlst=None):
        self.kernel(atmlst=atmlst)
        return self

    def as_scanner(self, **scanner_options):
        from .gpu_scanner import GPUDeePHFGradientScanner

        return GPUDeePHFGradientScanner.from_method(
            self.base,
            backend=self.backend,
            backend_options=self.response_options,
            **scanner_options,
        )


__all__ = [
    "GPUDeePHF",
    "GPUDeePHFGradients",
    "GPURKSDeePHF",
    "GPUUHFDeePHF",
    "GPUUKSDeePHF",
    "GPU_METHOD_CLASSES",
    "build_gpu_df_ks_reference",
    "gpu_reference_family",
    "is_gpu_reference",
]
