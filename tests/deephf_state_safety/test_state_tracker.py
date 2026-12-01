"""CPU regressions for electronic-state diagnostics and GPU driver contracts."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pyscf import dft, gto, lib, mcscf, scf

from deepks.deephf.capabilities import DeePHFCapabilityError
from deepks.deephf.contracts import RootContinuityError
from deepks.deephf.gpu_method import (
    GPUDeePHF,
    _gpu_preconditioned_gmres,
    build_gpu_df_ks_reference,
    gpu_reference_family,
)
from deepks.deephf.state_tracker import StateTracker


@pytest.fixture(scope="module", autouse=True)
def use_single_pyscf_thread():
    # Serial PySCF builds warn when asked to change their thread count.
    with lib.with_omp_threads(1 if lib.num_threads() > 1 else None):
        yield


@pytest.fixture(scope="module", params=["rhf", "uhf", "rks", "uks"])
def reference(request):
    family = request.param
    water = "O 0 0 0; H 0.96 0 0; H -0.24 0.928 0"
    methyl = "C 0 0 0; H 1.08 0 0; H -0.54 0.9353 0; H -0.54 -0.9353 0"
    doublet = family in ("uhf", "uks")
    mol = gto.M(
        atom=methyl if doublet else water,
        basis="sto-3g",
        unit="Angstrom",
        spin=int(doublet),
        verbose=0,
    )
    methods = {"rhf": scf.RHF, "uhf": scf.UHF, "rks": dft.RKS, "uks": dft.UKS}
    mf = methods[family](mol)
    mf.chkfile = None
    mf.conv_tol = 1e-10
    if family in ("rks", "uks"):
        mf.xc = "lda,vwn"
        mf.grids.level = 0
    mf.kernel()
    assert mf.converged
    return mf


def test_spin_and_uno_against_pyscf(reference):
    entry = StateTracker().record(reference)
    occupations, _ = mcscf.addons.make_natural_orbitals(reference)
    n_alpha, n_beta = reference.mol.nelec
    excess = np.minimum(occupations, 2 - occupations).sum() - (n_alpha - n_beta)
    uno = entry["uno"]
    # Diagnostics are published to five decimal places.
    np.testing.assert_allclose(
        [entry["s2"], uno["n_HONO"], uno["n_LUNO"], uno["N_FOD_excess"]],
        [
            reference.spin_square()[0],
            occupations[n_beta - 1],
            occupations[n_alpha],
            excess,
        ],
        atol=5.1e-6,
        rtol=0,
    )
    if n_alpha == n_beta:
        assert uno["n_SOMO"] is None
    else:
        np.testing.assert_allclose(uno["n_SOMO"], 1.0, atol=5e-6, rtol=0)
        assert uno["N_FOD_excess"] > 0
    assert entry["healthy"] and entry["warnings"] == []


def test_occupied_transport_and_branch_warning(reference):
    tracker = StateTracker()
    first = tracker.record(reference)
    assert first["min_sigma_occ"] is None

    coords = reference.mol.atom_coords(unit="Angstrom")
    coords[1, 0] += 0.01
    displaced = reference.as_scanner()
    displaced(reference.mol.set_geom_(coords, unit="Angstrom", inplace=False))
    assert displaced.converged
    nearby = tracker.record(displaced)
    assert 0.999 < nearby["min_sigma_occ"] < 1.0
    assert nearby["healthy"] and nearby["warnings"] == []

    # Exchange one occupied orbital with an orthogonal virtual at fixed geometry.
    # In a doublet the unchanged alpha space still has unit overlap.
    flipped = displaced.copy()
    flipped.mo_occ = displaced.mo_occ.copy()
    occ = flipped.mo_occ if flipped.mo_occ.ndim == 1 else flipped.mo_occ[1]
    i, a = np.flatnonzero(occ > 0)[-1], np.flatnonzero(occ == 0)[0]
    occ[i], occ[a] = occ[a], occ[i]
    with pytest.raises(RootContinuityError, match="root_switch"):
        tracker.record(flipped, require_continuity=True)
    assert tracker.history == [first, nearby]
    # A cold retry on the original branch must still be compared to that branch.
    retry = tracker.record(displaced, require_continuity=True)
    assert retry["min_sigma_occ"] == 1.0
    switched = tracker.record(flipped)
    np.testing.assert_allclose(switched["min_sigma_occ"], 0.0, atol=1e-5, rtol=0)
    assert any(w.startswith("root_switch(") for w in switched["warnings"])
    assert not switched["healthy"]
    assert [entry["step"] for entry in tracker.history] == [0, 1, 2, 3]
    assert json.loads(json.dumps(tracker.history, allow_nan=False)) == [
        first,
        nearby,
        retry,
        switched,
    ]


def test_gpu_state_diagnostics_with_and_without_history(reference):
    # The diagnostics use only the converged reference, so no CUDA setup is needed.
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.reference = reference
    tracker = StateTracker()
    standalone = method.state_diagnostics(lam_min=-0.02)
    tracked = method.state_diagnostics(tracker=tracker, lam_min=-0.02)
    assert standalone == {key: tracked[key] for key in ("s2", "uno", "lam_min")}
    assert tracked["lam_min"] == -0.02
    assert any(w.startswith("near_singular_hessian(") for w in tracked["warnings"])
    assert not tracked["healthy"]
    assert tracker.history == [tracked]
    assert gpu_reference_family(reference) is None


def test_gpu_zvector_driver_forwards_backend_and_options():
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.reference = SimpleNamespace(mol=None)
    method.response_options = {}
    expected = np.ones((1, 3))
    method._analytic_gradient = Mock(return_value=expected)
    driver = method.nuc_grad_method(backend="zvector", max_cycle=30)
    np.testing.assert_array_equal(driver.kernel(atmlst=[1]), expected)
    method._analytic_gradient.assert_called_once_with(
        [1], backend="zvector", response_options={"max_cycle": 30}
    )


@pytest.mark.parametrize("diagonal", [[1., 2., 3.], [1.e-4, -5.e-4, 1.]])
def test_gpu_gmres_matches_dense_solution(diagonal):
    matrix = np.diag(diagonal) @ np.array([[1., .2, 0.], [.1, 1., .1], [0., .2, 1.]])
    rhs = np.array([1., -.5, .25])
    safe = np.copysign(np.maximum(np.abs(diagonal), 1.e-3), diagonal)
    x, converged, calls, rel_res = _gpu_preconditioned_gmres(
        matrix.__matmul__, rhs, lambda v: v / safe, np, rtol=1.e-12, max_iter=3
    )
    assert converged and 0 < calls <= 3 and rel_res <= 1.e-12
    np.testing.assert_allclose(x, np.linalg.solve(matrix, rhs), atol=1.e-10, rtol=0)
    assert np.linalg.norm((rhs - matrix @ x) / safe) <= 1.e-12 * np.linalg.norm(rhs / safe)


def test_gpu_gmres_exceeds_40_steps_without_restart():
    # With a source at the first site, each Krylov step reaches just one
    # more site of this chain. The exact solution has support at all 55.
    size = 55
    offdiag = np.ones(size - 1)
    matrix = 2 * np.eye(size) - np.diag(offdiag, 1) - np.diag(offdiag, -1)
    rhs = np.eye(size)[0]
    matvec = Mock(side_effect=matrix.__matmul__)
    x, converged, calls, rel_res = _gpu_preconditioned_gmres(
        matvec, rhs, lambda v: v / 2, np, rtol=1.e-10, max_iter=200
    )
    assert converged and rel_res <= 1.e-10
    assert 45 < calls == matvec.call_count <= size
    np.testing.assert_allclose(x, np.linalg.solve(matrix, rhs), atol=1.e-10, rtol=0)


@pytest.mark.parametrize("budget", [3, 100])
def test_gpu_gmres_explicit_restarts_respect_matvec_budget(budget):
    matrix = np.diag([1., 2., 3., 4.])
    rhs = np.ones(4)
    matvec = Mock(side_effect=matrix.__matmul__)
    x, converged, calls, rel_res = _gpu_preconditioned_gmres(
        matvec, rhs, lambda v: v, np, rtol=1.e-12, max_iter=budget, restart=2
    )
    actual = np.linalg.norm(rhs - matrix @ x) / np.linalg.norm(rhs)
    assert calls == matvec.call_count <= budget
    assert converged == (budget == 100)
    if converged:
        assert calls > 4
    else:
        assert calls == budget
    np.testing.assert_allclose(rel_res, actual, atol=1.e-15, rtol=1.e-12)


@pytest.mark.parametrize("rhs,calls", [([0., 0.], 0), ([3., 0.], 1)])
def test_gpu_gmres_zero_rhs_and_happy_breakdown(rhs, calls):
    matvec = Mock(side_effect=lambda v: 2 * v)
    x, converged, matvecs, rel_res = _gpu_preconditioned_gmres(
        matvec, np.array(rhs), lambda v: v, np, rtol=1.e-12, max_iter=1
    )
    assert converged and rel_res == 0. and matvecs == matvec.call_count == calls
    np.testing.assert_array_equal(x, np.array(rhs) / 2)


def _mock_zvector_method(monkeypatch, occupation, energy, vind):
    """Use identity MOs and fixed nuclear perturbations to isolate the GPU response."""
    monkeypatch.setitem(sys.modules, "cupy", np)
    method = GPUDeePHF.__new__(GPUDeePHF)
    restricted = occupation.ndim == 1
    method.reference_family = "rks" if restricted else "uks"
    nmo = occupation.shape[-1]
    rng = np.random.default_rng(41)
    h1 = [rng.normal(size=(1, 3, nmo, np.count_nonzero(o))) for o in np.atleast_2d(occupation)]
    hessian = Mock()
    hessian.make_h1.return_value = h1[0] if restricted else h1
    hessian.gen_vind.return_value = vind
    method.reference = SimpleNamespace(
        mol=SimpleNamespace(natm=1), with_df=True, Hessian=lambda: hessian,
        mo_coeff=np.eye(nmo) if restricted else np.stack([np.eye(nmo)] * 2),
        mo_occ=occupation, mo_energy=energy,
    )
    method._overlap_mo_derivative_restricted = lambda coeff, occ, shape: np.zeros(shape)
    method._operation_counts = {}
    return method


@pytest.mark.parametrize("restricted", [True, False], ids=["rks", "uks"])
def test_gpu_zvector_merged_gradient_matches_member_mean(monkeypatch, restricted):
    occupation = np.array([2, 0, 0]) if restricted else np.array([[1, 1, 0], [1, 0, 0]])
    energy = np.array([0., -5.e-4, .8] if restricted else [[-.4, 0., -5.e-4], [0., .2, .8]])
    rng = np.random.default_rng(47)
    size = 3 * np.count_nonzero(occupation)
    coupling = rng.normal(scale=.01, size=(size, size))
    coupling += coupling.T
    method = _mock_zvector_method(monkeypatch, occupation, energy, lambda x: x @ coupling)
    potentials = rng.normal(size=(3, *occupation.shape, 3))
    members = [method._zvector_response_gradient(p, {}) for p in potentials]
    merged = method._zvector_response_gradient(potentials.mean(axis=0), {})
    assert np.linalg.norm(merged) > 0.
    np.testing.assert_allclose(merged, np.mean(members, axis=0), atol=1.e-11, rtol=0)
    assert method.operation_counts["gpu_zvector_solves"] == 1
    assert method.operation_counts["gpu_zvector_matvecs"] > 0
    hessian = method.reference.Hessian()
    assert hessian.auxbasis_response == 1 and hessian.grid_response is True
    hessian.make_h1.assert_called_with(method.reference.mo_coeff, occupation)


def test_gpu_zvector_preserves_sign_when_flooring_small_gaps(monkeypatch):
    # The induced response makes the physical operator exactly the signed,
    # floored diagonal. Its preconditioned form should take a single step.
    occupation = np.array([2, 0, 0, 0])
    energy = np.array([0., -5.e-4, 1.e-4, .5])
    method = _mock_zvector_method(monkeypatch, occupation, energy,
                                  lambda x: x * [0., -5.e-4, 9.e-4, 0.])
    potential = np.ones((4, 4))
    gradient = method._zvector_response_gradient(potential, {})
    assert method.operation_counts["gpu_zvector_matvecs"] == 1
    shifted = method._zvector_response_gradient(potential, {"level_shift": .1})
    np.testing.assert_allclose(shifted, gradient, atol=1.e-10, rtol=0)


@pytest.mark.parametrize(("reference_tol", "options", "splitting", "steps"), [
    (None, {}, 5.e-11, 1),
    (1.e-6, {}, 5.e-8, 2),
    (1.e-12, {}, 5.e-11, 2),
    (1.e-12, {"cphf_tolerance": 1.e-6}, 5.e-8, 1),
])
def test_gpu_zvector_tolerance_selection(monkeypatch, reference_tol, options, splitting, steps):
    # The first-step relative residual is approximately half the splitting.
    method = _mock_zvector_method(monkeypatch, np.array([2, 0, 0]), np.array([0., 1., 1.]),
                                  lambda x: x * [0., 0., splitting])
    if reference_tol is not None:
        method.reference.conv_tol_cpscf = reference_tol
    method._zvector_response_gradient(np.ones((3, 3)), options)
    assert method.operation_counts["gpu_zvector_matvecs"] == steps


@pytest.mark.parametrize("bad_value", [np.nan, 0.], ids=["nonfinite", "nonzero-residual"])
def test_gpu_zvector_rejects_invalid_solution_flagged_converged(monkeypatch, bad_value):
    method = _mock_zvector_method(monkeypatch, np.array([2, 0]), np.array([0., 1.]),
                                  lambda x: np.zeros_like(x))
    monkeypatch.setattr("deepks.deephf.gpu_method._gpu_preconditioned_gmres",
                        Mock(return_value=(np.array([bad_value]), True, 1, 0.)))
    with pytest.raises(DeePHFCapabilityError, match="Z-vector GMRES"):
        method._zvector_response_gradient(np.ones((2, 2)), {})


def test_gpu_zvector_raises_when_matvec_budget_is_exhausted(monkeypatch):
    # max_cycle=1 still allows the production minimum of 200 matvecs.
    nvo = 201
    occupation = np.zeros(nvo + 1)
    occupation[0] = 2
    energy = np.full(nvo + 1, 2.)
    energy[0] = 0.

    def vind(x):
        induced = np.zeros_like(x)
        induced[:, 1:-1] -= x[:, 2:]
        induced[:, 2:] -= x[:, 1:-1]
        return induced

    method = _mock_zvector_method(monkeypatch, occupation, energy, vind)
    potential = np.zeros((nvo + 1, nvo + 1))
    potential[0, 1] = potential[1, 0] = 1.
    with pytest.raises(DeePHFCapabilityError, match="matvecs=200"):
        method._zvector_response_gradient(potential, {"max_cycle": 1})


@pytest.mark.parametrize(
    ("family", "module"),
    [("rhf", "scf.hf"), ("uhf", "scf.uhf"), ("rks", "dft.rks"), ("uks", "dft.uks")],
)
def test_gpu_family_with_df_wrappers(family, module):
    base = type(family.upper(), (), {"__module__": f"gpu4pyscf.{module}"})
    inherited = type("DFReference", (base,), {})
    assert gpu_reference_family(base()) == family
    assert gpu_reference_family(inherited()) == family
    assert gpu_reference_family(SimpleNamespace(undo_df=base)) == family


@pytest.fixture
def gpu_ks_factories(monkeypatch):
    rks, uks = Mock(), Mock()
    dft_module = SimpleNamespace(
        rks=SimpleNamespace(RKS=rks), uks=SimpleNamespace(UKS=uks)
    )
    monkeypatch.setitem(sys.modules, "gpu4pyscf.dft", dft_module)
    monkeypatch.setitem(sys.modules, "cupy", Mock())
    return rks, uks


@pytest.mark.parametrize("spin", [0, 1])
def test_gpu_df_ks_builder_forwards_settings(gpu_ks_factories, spin):
    mol = SimpleNamespace(spin=spin)
    factory = gpu_ks_factories[spin]
    mf = factory.return_value.density_fit.return_value
    mf.converged = True
    seed = np.eye(2)
    result = build_gpu_df_ks_reference(
        mol,
        xc="pbe",
        disp="d3bj",
        auxbasis="weigend",
        atom_grid=(30, 110),
        conv_tol=1e-9,
        conv_tol_grad=1e-5,
        max_cycle=35,
        dm0=seed,
    )
    assert result is mf
    factory.assert_called_once_with(mol, xc="pbe")
    factory.return_value.density_fit.assert_called_once_with(auxbasis="weigend")
    mf.kernel.assert_called_once_with(dm0=seed)
    assert mf.grids.atom_grid == (30, 110) and mf.grids.prune is None
    assert (mf.disp, mf.conv_tol, mf.conv_tol_grad, mf.max_cycle) == (
        "d3bj",
        1e-9,
        1e-5,
        35,
    )


def test_gpu_df_ks_builder_rejects_unconverged_reference(gpu_ks_factories):
    rks, _ = gpu_ks_factories
    mf = rks.return_value.density_fit.return_value
    mf.converged = False
    with pytest.raises(DeePHFCapabilityError, match="failed to converge"):
        build_gpu_df_ks_reference(SimpleNamespace(spin=0), soscf_fallback=False)
    mf.kernel.assert_any_call(dm0=mf.make_rdm1.return_value)
    mf.newton.assert_not_called()


@pytest.mark.parametrize("stationary", [True, False])
def test_shifted_convergence_requires_a_physical_gradient(gpu_ks_factories, stationary):
    mf = gpu_ks_factories[1].return_value.density_fit.return_value
    mf.level_shift, mf.diis_start_cycle, mf.e_tot = 0., 1, -10.
    shifts = []

    def oscillatory_kernel(dm0):
        shifts.append(mf.level_shift)
        mf.converged = mf.level_shift > 0  # Plain DIIS always oscillates.

    def residual(*args):
        assert mf.level_shift == mf.damp == 0.
        return [1e-8 if stationary and shifts[-1] == 0.05 else 1e-3]

    mf.kernel.side_effect = oscillatory_kernel
    mf.get_grad.side_effect = residual
    sys.modules["cupy"].linalg.norm = np.linalg.norm
    mf.energy_tot.return_value = mf.e_tot
    mf.canonicalize.return_value = (np.arange(2), np.eye(2))
    mol = SimpleNamespace(spin=1)
    if stationary:
        assert build_gpu_df_ks_reference(mol) is mf
        assert shifts == [0., 0.5, 0.2, 0.05]
        assert mf.converged and mf.diis_start_cycle == 1
        mf.canonicalize.assert_called_once()
        mf.newton.assert_not_called()
    else:
        with pytest.raises(DeePHFCapabilityError, match="failed to converge"):
            build_gpu_df_ks_reference(mol, soscf_fallback=False)
        assert shifts == [0., 0.5, 0.2, 0.05, 0.]
        assert not mf.converged
        mf.canonicalize.assert_not_called()


@pytest.mark.parametrize(("spin", "energy_mismatch"), [(0, False), (1, False), (1, True)])
def test_cpu_soscf_recovery_uses_physical_fock_on_target(gpu_ks_factories, spin, energy_mismatch):
    # Substitute a CPU DF-KS target for the GPU in this CPU-only test. The
    # Newton solve, Fock rebuild, energy, gradient and canonicalization are real.
    mol = gto.M(atom="O 0 0 0; H 0.96 0 0; H -0.24 0.93 0", basis="sto-3g",
                charge=spin, spin=spin, verbose=0)
    ks = dft.UKS if spin else dft.RKS
    mf = ks(mol, xc="lda,vwn").density_fit(auxbasis="weigend")
    mf.chkfile = None
    grid = (20, 50)
    mf.grids.atom_grid, mf.grids.prune = grid, None
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    expected_energy = mf.kernel()
    assert mf.converged
    cpu = mf.copy()
    # Newton starts from a nonstationary determinant after the DIIS failures.
    mf.mo_coeff = mf.mo_coeff.copy()
    orbitals = mf.mo_coeff[0] if spin else mf.mo_coeff
    indices = [mol.nelec[0] - 1, mol.nelec[0]]
    angle = 0.08
    orbitals[:, indices] = orbitals[:, indices] @ np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    mf.converged = False
    mf.kernel = Mock()  # Exercise the path where every DIIS retry fails.
    mf.newton = Mock(side_effect=NotImplementedError("GPU solver unavailable"))
    mf.to_cpu = Mock(return_value=cpu)
    gpu_ks_factories[spin].return_value.density_fit.return_value = mf
    cp = sys.modules["cupy"]
    cp.asnumpy, cp.asarray, cp.linalg.norm = np.asarray, np.asarray, np.linalg.norm

    options = dict(xc=mf.xc, disp=None, auxbasis="weigend", atom_grid=grid)
    if energy_mismatch:
        mf.energy_tot = Mock(return_value=expected_energy + 1e-7)
        with pytest.raises(DeePHFCapabilityError, match="failed unshifted GPU verification"):
            build_gpu_df_ks_reference(mol, **options)
        assert not mf.converged
        return
    result = build_gpu_df_ks_reference(mol, **options)
    assert result is mf and result.converged and result.level_shift == result.damp == 0.
    mf.to_cpu.assert_called_once()
    np.testing.assert_allclose(result.e_tot, expected_energy, atol=1e-10, rtol=0)
    fock = result.get_fock(dm=result.make_rdm1())
    residual = result.get_grad(result.mo_coeff, result.mo_occ, fock)
    assert np.linalg.norm(residual) <= result.conv_tol_grad
    canonical_fock = result.mo_coeff.swapaxes(-1, -2) @ fock @ result.mo_coeff
    np.testing.assert_allclose(canonical_fock.diagonal(axis1=-2, axis2=-1),
                               result.mo_energy, atol=1e-10, rtol=0)
