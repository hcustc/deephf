"""GPU DF-KS reference construction and native orbital-response solvers."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from functools import partial, wraps
import hashlib
import inspect
import os
import sys
from time import perf_counter

import numpy as np

from deepks.gpu import DEFAULT_CUDA_DEVICE, as_numpy, require_cuda_device

from .capabilities import DeePHFCapabilityError
from .contracts import integer_control, real_control, update_digest


def _qualified_name(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _gpu_setting_value(value):
    """Normalize grid callbacks and nested settings for update_digest."""
    if isinstance(value, partial):
        return (
            _gpu_setting_value(value.func),
            _gpu_setting_value(value.args),
            _gpu_setting_value(value.keywords),
        )
    if callable(value):
        name = _qualified_name(value if hasattr(value, "__qualname__") else type(value))
        code = getattr(value, "__code__", None)
        return (name, code.co_firstlineno if code is not None and "<" in name else None)
    if isinstance(value, Mapping):
        return {key: _gpu_setting_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_gpu_setting_value(item) for item in value)
    if hasattr(value, "__cuda_array_interface__"):
        return as_numpy(value)
    return value


def _gpu_hamiltonian_settings(reference) -> dict:
    """Capture geometry-independent settings for the SCF and response Hamiltonians."""
    def grid_settings(grid):
        if grid is None:
            return None
        return {
            name: getattr(grid, name, None)
            for name in (
                "atom_grid", "level", "prune", "radi_method", "becke_scheme",
                "alignment", "cutoff", "radii_adjust", "atomic_radii",
            )
        }

    with_df = getattr(reference, "with_df", None)
    return {
        "xc": getattr(reference, "xc", None),
        "disp": getattr(reference, "disp", None),
        "disp_with_3body": getattr(reference, "disp_with_3body", None),
        "with_df": with_df is not None,
        "auxbasis": getattr(with_df, "auxbasis", None),
        "grids": grid_settings(getattr(reference, "grids", None)),
        "cphf_grids": grid_settings(getattr(reference, "cphf_grids", None)),
        "nlc": getattr(reference, "nlc", None),
        "nlcgrids": grid_settings(getattr(reference, "nlcgrids", None)),
        "small_rho_cutoff": getattr(reference, "small_rho_cutoff", None),
    }


def _gpu_settings_fingerprint(settings) -> str:
    digest = hashlib.sha256()
    update_digest(digest, _gpu_setting_value(settings))
    return digest.hexdigest()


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
    device=DEFAULT_CUDA_DEVICE,
):
    """Build and converge a GPU4PySCF DF-RKS/UKS reference with robust SCF fallbacks."""
    spin = int(mol.spin)
    use_uks = spin != 0 if unrestricted is None else bool(unrestricted)
    if not use_uks and spin != 0:
        raise ValueError("restricted DF-KS requires molecular spin zero")
    if dm0 is not None and initial_reference is not None:
        raise ValueError("supply only one of dm0 and initial_reference")

    require_cuda_device(device)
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
    if not mf.converged or not _accept_stationary_gpu_ks(
        mf, mf.mo_coeff, mf.mo_occ, mf.e_tot
    ):
        mf.converged = False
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


def _solver_controls(reference, options) -> tuple[float, int, float]:
    """Validate the controls shared by direct and Z-vector response."""
    tolerance = float(
        options.get(
            "cphf_tolerance",
            getattr(reference, "conv_tol_cpscf", 1.0e-12),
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


def _validate_response_occupations(occupation, *, restricted) -> None:
    channels = np.atleast_2d(as_numpy(occupation))
    nocc = np.count_nonzero(channels > 0, axis=1)
    if not restricted:
        n_alpha, n_beta = nocc
        if not 0 < n_beta <= n_alpha:
            raise DeePHFCapabilityError(
                "GPU unrestricted orbital response requires N_alpha >= N_beta > 0; "
                f"got ({n_alpha}, {n_beta})"
            )
    if np.any(nocc == 0) or np.any(nocc == channels.shape[1]):
        raise DeePHFCapabilityError(
            "GPU orbital response requires occupied and virtual orbitals in each channel"
        )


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


@contextmanager
def _memoize_xc_kernel(reference):
    """Reuse XC derivatives while the solve's density and orbitals are fixed."""
    ni = getattr(reference, "_numint", None)
    original = getattr(ni, "cache_xc_kernel", None)
    if not callable(original):
        yield
        return

    signature = inspect.signature(original)
    cache = {}

    @wraps(original)
    def cached(*args, **kwargs):
        call = signature.bind(*args, **kwargs)
        call.apply_defaults()
        params = call.arguments
        xc = params["xc_code"] if "xc_code" in params else params["xc"]
        selector = params["deriv"] if "deriv" in params else params["spin"]
        key = (id(params["grids"]), str(xc), int(selector))
        if key not in cache:
            cache[key] = original(*args, **kwargs)
        return cache[key]

    inherited = "cache_xc_kernel" not in vars(ni)
    ni.cache_xc_kernel = cached
    try:
        yield
    finally:
        if inherited:
            del ni.cache_xc_kernel
        else:
            ni.cache_xc_kernel = original
        cache.clear()


def _validate_direct_h1(options):
    if "direct_h1" in options and not isinstance(options["direct_h1"], bool):
        raise ValueError("GPU zvector direct_h1 must be a bool")


def _use_direct_h1(reference, hessian, options):
    """Only native DF drivers expose the gradient kernels needed for contraction."""
    requested = options.get("direct_h1")
    if requested is False:
        return False
    fitting = getattr(getattr(hessian, "base", None), "with_df", None)
    supported = (
        fitting is getattr(reference, "with_df", None)
        and _qualified_name(type(fitting)) == "gpu4pyscf.df.df.DF"
        and not getattr(reference, "only_dfj", False)
    )
    if requested and not supported:
        raise DeePHFCapabilityError("direct_h1=True requires a GPU4PySCF DF reference")
    return supported


def _df_jk_zvector_contraction(reference, dm_plus, dm_minus, scale, *, restricted):
    """Polarize the quadratic DF energy gradient, sharing each range's integrals.

    Both spin kernels already differentiate the energy including its 1/2.
    Bypass the public wrapper, which resets the SCF fitting object on each call.
    """
    from gpu4pyscf.df.grad import rhf, uhf
    from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
    from gpu4pyscf.gto.mole import SortedMole

    fitting = reference.with_df
    mol, auxmol = fitting.mol, fitting.auxmol
    if auxmol is None:
        from pyscf.df.addons import make_auxmol

        auxmol = make_auxmol(mol, fitting.auxbasis)
    kernel = rhf._jk_energy_per_atom if restricted else uhf._jk_energy_per_atom

    def polarize(omega, j_factor, k_factor):
        with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
            sorted_mol = SortedMole.from_mol(mol, decontract=True)
            opt = Int3c2eOpt(sorted_mol, auxmol).build()
        kwargs = dict(j_factor=j_factor, k_factor=k_factor, hermi=1, auxbasis_response=True)
        return (kernel(opt, dm_plus, **kwargs) - kernel(opt, dm_minus, **kwargs)) / (2 * scale)

    if not hasattr(reference, "xc"):
        return polarize(0, 1, 1)
    ni = reference._numint
    omega, alpha, hybrid = ni.rsh_and_hybrid_coeff(reference.xc, spin=mol.spin)
    result = polarize(0, 1, hybrid)
    if omega != 0 and ni.libxc.is_hybrid_xc(reference.xc):
        result += polarize(omega, 0, alpha - hybrid)
    return result


def _xc_energy_gradient(gradient, dm, *, restricted):
    """Match the orbital and moving-grid weights of GPU4PySCF's DF energy_ee."""
    import cupy
    from gpu4pyscf.grad import rks, uks

    backend = rks if restricted else uks
    reference = gradient.base
    get_exc = backend.get_exc_full_response if gradient.grid_response else backend.get_exc
    grid, orbital = get_exc(reference._numint, gradient.mol, gradient.grids, reference.xc, dm)
    result = 2 * cupy.asarray(orbital)
    if gradient.grid_response:
        result = result + cupy.asarray(grid)
    if reference.do_nlc():
        orbital, grid = backend._get_denlc(gradient, gradient.mol, dm)
        result += 2 * cupy.asarray(orbital)
        if gradient.grid_response:
            result += cupy.asarray(grid)
    return result


def _direct_h1_zvector_contraction(
    reference, hessian, coeffs, occ_idx, vir_idx, z_blocks, *, restricted,
):
    """Contract Z with the fixed-density Fock derivative without forming H1.

    Symmetrization gives each VO/OV block half the amplitude. Only D0 carries
    the restricted occupation factor: the Z right-hand side already includes it.
    Zero padding permits batched alpha/beta products with unequal occupations.
    A zero energy-weighted density suppresses the overlap part of _hcore_energy;
    the solver handles all overlap terms separately.
    """
    import cupy

    weight = 2.0 if restricted else 1.0
    max_occ = max(block.shape[1] for block in z_blocks)
    occupied = cupy.zeros((len(coeffs), coeffs[0].shape[0], max_occ), dtype=cupy.float64)
    virtual_z = cupy.zeros_like(occupied)
    for spin, (coeff, occ, vir, block) in enumerate(zip(coeffs, occ_idx, vir_idx, z_blocks)):
        occupied[spin, :, :block.shape[1]] = coeff[:, occ]
        virtual_z[spin, :, :block.shape[1]] = coeff[:, vir] @ block
    if restricted:
        occupied, virtual_z = occupied[0], virtual_z[0]
    one_sided = virtual_z @ occupied.swapaxes(-1, -2)
    dz = 0.5 * (one_sided + one_sided.swapaxes(-1, -2))
    norm_z = float(cupy.linalg.norm(dz))
    if norm_z == 0:
        return cupy.zeros((reference.mol.natm, 3), dtype=cupy.float64)

    from gpu4pyscf.grad import rhf
    from gpu4pyscf.lib.cupy_helper import tag_array

    dm0 = weight * (occupied @ occupied.swapaxes(-1, -2))
    scale = float(cupy.linalg.norm(dm0)) / max(norm_z, 1e-30)
    gradient = reference.nuc_grad_method()
    total = dz if restricted else dz.sum(axis=0)
    result = rhf._hcore_energy(gradient, total, cupy.zeros_like(total))

    def jk_density(step):
        """Exact signed factors avoid eigenvalue truncation for indefinite D0 ± a dZ."""
        mixed = 0.5 * (weight * occupied + step * virtual_z)
        return tag_array(
            dm0 + step * dz,
            factor_l=cupy.concatenate((occupied, mixed), axis=-1),
            factor_r=cupy.concatenate((mixed, occupied), axis=-1),
        )

    result += _df_jk_zvector_contraction(
        reference, jk_density(scale), jk_density(-scale), scale, restricted=restricted
    )
    result = cupy.asarray(result)
    if hasattr(reference, "xc"):
        gradient.grids = hessian.grids if hessian.grids is not None else reference.grids
        gradient.grid_response = hessian.grid_response
        if not gradient.grid_response and gradient.grids.coords is None:
            gradient.grids.build()

        def xc_gradient(step):
            """Fixed-grid get_exc needs MOs reproducing D0 + step*dZ to first order."""
            dm = dm0 + step * dz
            if not gradient.grid_response:
                dm = tag_array(
                    dm, mo_coeff=occupied + (step / (2 * weight)) * virtual_z,
                    mo_occ=cupy.full(occupied.shape[:-2] + (max_occ,), weight),
                )
            return _xc_energy_gradient(gradient, dm, restricted=restricted)

        eps = 1e-5 * scale
        result += (xc_gradient(eps) - xc_gradient(-eps)) / (2 * eps)
    return result


def solve_gpu_zvector_response(
    reference, potentials_cp, options, *, restricted: bool, prepare_hessian, overlap_derivative,
):
    """Return the scalar Z-vector relaxation gradient and GMRES matvec count.

    The caller supplies the Hessian driver and overlap derivatives used by the
    native response, with one AO potential for RHF/RKS or two for UHF/UKS.
    """
    _validate_direct_h1(options)
    if "cphf_tolerance" not in options:
        default_rtol = min(float(getattr(reference, "conv_tol_cpscf", 1.0e-10)), 1.0e-10)
        options = {**options, "cphf_tolerance": default_rtol}
    max_cycle = integer_control(options.get("max_cycle", 200), "max_cycle", prefix="GPU zvector")
    rtol, max_cycle, level_shift = _solver_controls(reference, {**options, "max_cycle": max_cycle})
    residual_tolerance = None
    if "residual_tolerance" in options:
        residual_tolerance = real_control(
            options["residual_tolerance"], "residual_tolerance", prefix="GPU zvector"
        )
        if residual_tolerance <= 0:
            raise ValueError("GPU zvector residual_tolerance must be positive")
    coefficient = reference.mo_coeff
    occupation = reference.mo_occ
    _validate_response_occupations(occupation, restricted=restricted)
    import cupy

    mo_energy = reference.mo_energy
    hessian = prepare_hessian()
    direct_h1 = _use_direct_h1(reference, hessian, options)
    vind = hessian.gen_vind(coefficient, occupation)

    weight = 2.0 if restricted else 1.0
    if restricted:
        coeffs = (coefficient,)
        occs = (occupation,)
        energies = (mo_energy,)
        pots = (0.5 * (potentials_cp + potentials_cp.T),)
    else:
        coeffs = (coefficient[0], coefficient[1])
        occs = (occupation[0], occupation[1])
        energies = (mo_energy[0], mo_energy[1])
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

    def _vo_blocks(vector):
        offset = 0
        for size, nv, no in zip(vo_sizes, nvir, nocc):
            yield vector[offset : offset + size].reshape(nv, no)
            offset += size

    def _embed_vo(vo_cp):
        full_blocks = []
        for spin, block in enumerate(_vo_blocks(vo_cp)):
            f_blk = cupy.zeros((nmo[spin], nocc[spin]), dtype=cupy.float64)
            f_blk[vir_idx[spin], :] = block
            full_blocks.append(f_blk.reshape(1, full_sizes[spin]))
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
    with _memoize_xc_kernel(getattr(hessian, "base", reference)):
        z_cp, converged, matvecs, rel_res = _gpu_preconditioned_gmres(
            _matvec_cp, rhs_z, lambda x: x / diag_safe, cupy,
            rtol=rtol, max_iter=max_cycle, restart=min(max_cycle, 200, n_vo),
        )
        if not converged or not bool(cupy.isfinite(z_cp).all()):
            raise DeePHFCapabilityError(
                f"GPU scalar Z-vector GMRES failed (matvecs={matvecs}, "
                f"relative preconditioned residual={rel_res:.3e}, rtol={rtol:.3e})"
            )

        # The OO contraction already needs vind(z). Its VO block also checks
        # the true preconditioned residual without an extra Hessian application.
        az_cp, pi_oo_list = _apply_response(z_cp)
    physical_residual = rhs_z - az_cp
    residual_norm = cupy.linalg.norm(physical_residual / diag_safe)
    target_norm = rtol * cupy.linalg.norm(rhs_z / diag_safe)
    if not bool(residual_norm <= target_norm):
        raise DeePHFCapabilityError(
            f"GPU scalar Z-vector GMRES residual {float(residual_norm):.3e} "
            f"exceeds target {float(target_norm):.3e} after {matvecs} matvecs"
        )
    if residual_tolerance is not None:
        physical_norm = float(cupy.linalg.norm(physical_residual))
        physical_target = residual_tolerance * max(1.0, float(cupy.linalg.norm(rhs_z)))
        if not physical_norm <= physical_target:
            raise DeePHFCapabilityError(
                f"GPU scalar Z-vector physical residual {physical_norm:.3e} "
                f"exceeds target {physical_target:.3e} after {matvecs} matvecs"
            )

    z_blocks = tuple(_vo_blocks(z_cp))
    if direct_h1:
        grad_resp = -_direct_h1_zvector_contraction(
            reference, hessian, coeffs, occ_idx, vir_idx, z_blocks, restricted=restricted
        )
        shapes = tuple((reference.mol.natm, 3, nm, no) for nm, no in zip(nmo, nocc))
    else:
        h1mo = hessian.make_h1(coefficient, occupation)
        h1s = (h1mo,) if restricted else h1mo
        shapes = tuple(block.shape for block in h1s)
        grad_resp = cupy.zeros((reference.mol.natm, 3), dtype=cupy.float64)
    if restricted:
        s1s = (overlap_derivative(coefficient, occupation, shapes[0]),)
    else:
        s1s = overlap_derivative(coefficient, occupation, shapes)

    for s, z_s in enumerate(z_blocks):
        c_occ = coeffs[s][:, occ_idx[s]]
        e_occ = energies[s][occ_idx[s]]
        s1_vo = s1s[s][:, :, vir_idx[s], :]
        s1_oo = s1s[s][:, :, occ_idx[s], :]

        # 1) VO response: -Tr[z^T (h1_vo - s1_vo * eps_occ)]
        vo_term = s1_vo * e_occ
        if not direct_h1:
            vo_term = vo_term - h1s[s][:, :, vir_idx[s], :]
        grad_resp += cupy.einsum("ai,bxai->bx", z_s, vo_term)
        # 2) OO Pulay and induced-potential response. The 0.5 factor matches
        # the PySCF/GPU4PySCF vind convention for the S1_oo term.
        oo_v = c_occ.T @ pots[s] @ c_occ
        grad_resp -= weight * cupy.einsum("ij,bxij->bx", oo_v, s1_oo)
        grad_resp += 0.5 * cupy.einsum("ij,bxij->bx", pi_oo_list[s], s1_oo)

    return grad_resp, int(matvecs)
