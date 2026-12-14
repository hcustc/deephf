"""CPU regressions for electronic-state diagnostics and GPU driver contracts."""

import builtins
import json
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from pyscf import dft, gto, lib, mcscf, scf

from deepks.deephf import gpu_df_ks, gpu_method, state_tracker, workflow
from deepks.deephf.capabilities import DeePHFCapabilityError
from deepks.deephf.contracts import RootContinuityError, occupied_coefficients
from deepks.deephf.gpu_method import (
    GPUDeePHF,
    _gpu_preconditioned_gmres,
    _recover_gpu_df_ks,
    build_gpu_df_ks_reference,
    gpu_reference_family,
)
from deepks.deephf.gpu_scanner import (
    GPUDeePHFFiniteDifferenceScanner,
    GPUDeePHFGradientScanner,
    GPUDeePHFScannerError,
)
from deepks.deephf.state_tracker import StateTracker, occupied_subspace_min_sigma
from deepks.model.model import CorrNet
from deepks.model.spin import SpinCorrNet, SpinEnsemble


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


def _assert_fused_parity(reference, monkeypatch):
    occupations, _ = mcscf.addons.make_natural_orbitals(reference)
    expected_spin = reference.spin_square()[0]
    major, minor = sorted(reference.mol.nelec, reverse=True)
    excess = np.minimum(occupations, 2 - occupations).sum() - (major - minor)
    with monkeypatch.context() as patch:
        summary = Mock(wraps=state_tracker._uno_summary)
        patch.setattr(state_tracker, "_uno_summary", summary)
        patch.setattr(state_tracker, "compute_spin_square", Mock(side_effect=AssertionError))
        patch.setattr(state_tracker, "compute_uno_diagnostics", Mock(side_effect=AssertionError))
        svd = Mock(wraps=np.linalg.svd)
        patch.setattr(np.linalg, "svd", svd)
        diagnostics = state_tracker.compute_state_diagnostics(reference, lam_min=0.123456789)
        assert svd.call_count == int(reference.mo_occ.ndim == 2)
    assert diagnostics["lam_min"] == 0.123456789
    # Observe the values before the five-decimal public formatting boundary.
    hono, somo, luno, fod, _ = summary.call_args.args
    np.testing.assert_allclose(
        [diagnostics["s2"], hono, luno, fod],
        [expected_spin, occupations[minor - 1], occupations[major], excess],
        atol=1e-12, rtol=0,
    )
    if major == minor:
        assert somo is None
    else:
        np.testing.assert_allclose(somo, occupations[minor], atol=1e-12, rtol=0)


def test_spin_and_uno_against_pyscf(reference, monkeypatch):
    _assert_fused_parity(reference, monkeypatch)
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


@pytest.mark.parametrize("spin_family", ["uhf", "uks"])
def test_broken_symmetry_singlet_reports_spin_contamination(spin_family, monkeypatch):
    mol = gto.M(atom="H 0 0 0; H 0 0 4", unit="Angstrom", basis="sto-3g", verbose=0)
    unrestricted, restricted = (
        (scf.UHF(mol), scf.RHF(mol)) if spin_family == "uhf" else (dft.UKS(mol), dft.RKS(mol))
    )
    if spin_family == "uks":
        unrestricted.grids.level = restricted.grids.level = 0
    unrestricted.kernel(dm0=np.array([np.diag([1., 0.]), np.diag([0., 1.])]))
    restricted.kernel()
    assert unrestricted.converged and restricted.converged
    assert unrestricted.mo_occ.ndim == 2 and mol.spin == 0
    expected = unrestricted.spin_square()[0]
    assert expected == pytest.approx(1.0, abs=1e-3)
    _assert_fused_parity(unrestricted, monkeypatch)

    # Embed the restricted solution in the same two-channel representation.
    closed_shell = unrestricted.copy()
    closed_shell.mo_coeff = np.stack([restricted.mo_coeff] * 2)
    closed_shell.mo_occ = np.stack([restricted.mo_occ / 2] * 2)
    tracker = StateTracker(min_sigma_warn=0.0)
    first = tracker.record(closed_shell)
    assert first["s2"] == 0.0
    with pytest.raises(RootContinuityError, match="s2_jump"):
        tracker.record(unrestricted, require_continuity=True)
    assert tracker.history == [first]
    tracked = tracker.record(unrestricted)
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.reference = unrestricted
    assert method.state_diagnostics()["s2"] == tracked["s2"] == pytest.approx(expected, abs=5.1e-6)
    assert any(w.startswith("s2_jump(") for w in tracked["warnings"])


@pytest.mark.parametrize("empty_channel", [False, True], ids=["lost-orbital", "empty-channel"])
def test_state_tracker_rejects_occupied_rank_loss(empty_channel):
    element = "H" if empty_channel else "He"
    mol = gto.M(atom=f"{element} 0 0 0; {element} 0 0 2", basis="sto-3g", verbose=0)
    previous = (scf.UHF(mol) if empty_channel else scf.RHF(mol)).run()
    candidate = previous.copy()
    candidate.mo_occ = previous.mo_occ.copy()
    candidate.mo_occ[1] = 0  # Remove one spatial orbital or the entire beta channel.
    with pytest.raises(ValueError, match="occupied channel"):
        occupied_subspace_min_sigma(
            mol, previous.mo_coeff, previous.mo_occ, mol, candidate.mo_coeff, candidate.mo_occ
        )

    tracker = StateTracker()
    first = tracker.record(previous)
    with pytest.raises(RootContinuityError, match="root_switch.*occupied_rank_change"):
        tracker.record(candidate, require_continuity=True)
    assert tracker.history == [first]
    assert tracker.record(previous, require_continuity=True)["min_sigma_occ"] == 1.0
    recorded = tracker.record(candidate)
    assert recorded["min_sigma_occ"] == 0.0
    assert recorded["healthy"] is False
    assert any(w.startswith("root_switch(occupied_rank_change=") for w in recorded["warnings"])


def test_state_tracker_gates_on_unrounded_overlap():
    mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
    previous = scf.RHF(mol).run()
    candidate = previous.copy()
    cosine = 0.699996
    sine = np.sqrt(1 - cosine**2)
    candidate.mo_coeff = previous.mo_coeff @ np.array([[cosine, -sine], [sine, cosine]])
    raw = occupied_subspace_min_sigma(
        mol, previous.mo_coeff, previous.mo_occ, mol, candidate.mo_coeff, candidate.mo_occ
    )
    assert raw == pytest.approx(cosine, abs=1e-12)
    tracker = StateTracker(min_sigma_warn=0.70)
    first = tracker.record(previous)
    with pytest.raises(RootContinuityError, match="root_switch"):
        tracker.record(candidate, require_continuity=True)
    assert tracker.history == [first]
    recorded = tracker.record(candidate)
    assert recorded["min_sigma_occ"] == 0.70
    assert recorded["healthy"] is False


@pytest.mark.parametrize(("setting", "value"), [
    ("overlap_mode", "unknown"), ("overlap_mode", None),
    ("auto_lowdin_disp_A", -0.01), ("auto_lowdin_disp_A", np.inf),
    ("auto_lowdin_disp_A", np.nan), ("auto_lowdin_disp_A", True),
    ("min_sigma_warn", np.nan), ("min_sigma_warn", 1.01), ("min_sigma_warn", -0.01),
    ("delta_s2_warn", np.inf), ("delta_s2_warn", -0.01),
    ("max_pair_dev_warn", np.nan), ("max_pair_dev_warn", 2.01), ("max_pair_dev_warn", -0.01),
])
def test_state_tracker_rejects_invalid_thresholds(setting, value):
    with pytest.raises(ValueError, match=setting):
        StateTracker(**{setting: value})


@pytest.mark.parametrize("invalid", ["converged", "lam_min", "s2", "min_sigma_occ", "density"])
def test_state_tracker_rejects_invalid_record_before_advancing(h2, monkeypatch, invalid):
    reference = scf.UHF(h2).run()
    tracker = StateTracker()
    first = tracker.record(reference)
    anchor = tracker._prev_mol, tracker._prev_occupied, tracker._prev_s2
    candidate = reference.copy()
    options = {}
    if invalid == "converged":
        candidate.converged = False
    elif invalid == "lam_min":
        options["lam_min"] = np.nan
    elif invalid == "s2":
        candidate.spin_square = lambda: (np.inf, 1.0)
    elif invalid == "min_sigma_occ":
        monkeypatch.setattr(state_tracker, "occupied_subspace_overlaps", lambda *args: (1., np.nan))
    else:
        candidate.make_rdm1 = lambda: np.full_like(reference.make_rdm1(), np.nan)
    with pytest.raises(ValueError, match=invalid):
        tracker.record(candidate, **options)
    assert tracker.history == [first]
    assert tracker._prev_mol is anchor[0] and tracker._prev_occupied is anchor[1]
    assert tracker._prev_s2 == anchor[2]


def test_state_tracker_uses_custom_unrounded_uno_threshold(h2):
    reference = scf.RHF(h2).run()
    # Specify the occupation spectrum in the orthonormal MO basis.
    reference.make_rdm1 = lambda: (reference.mo_coeff * [1.799996, 0.200004]) @ reference.mo_coeff.T
    default = StateTracker().record(reference)
    strict = StateTracker(max_pair_dev_warn=0.20).record(reference)
    relaxed = StateTracker(max_pair_dev_warn=0.25).record(reference)
    assert default["uno"]["max_pair_dev"] == strict["uno"]["max_pair_dev"] == 0.20
    assert not default["uno"]["single_ref_healthy"] and not strict["healthy"]
    assert relaxed["uno"]["single_ref_healthy"] and relaxed["healthy"]
    assert not relaxed["warnings"]


def test_cholesky_uno_matches_clipped_spectrum(h2, monkeypatch):
    metric = h2.intor("int1e_ovlp")
    density = np.array([[1.1, -0.3], [-0.3, 0.8]])
    eigvalsh = np.linalg.eigvalsh
    spectra = []

    def spectrum(matrix):
        spectra.append(eigvalsh(matrix))
        return spectra[-1]

    monkeypatch.setattr(h2, "intor", Mock(side_effect=AssertionError))
    monkeypatch.setattr(np.linalg, "eigvalsh", spectrum)
    eigh = Mock(wraps=np.linalg.eigh)
    monkeypatch.setattr(np.linalg, "eigh", eigh)
    fast = state_tracker.compute_uno_diagnostics(h2, density, 0, ovlp=metric)
    eigh.assert_not_called()
    monkeypatch.setattr(np.linalg, "cholesky", Mock(side_effect=np.linalg.LinAlgError))
    assert fast == state_tracker.compute_uno_diagnostics(h2, density, 0, ovlp=metric)
    eigh.assert_called_once()
    np.testing.assert_allclose(spectra[0], spectra[1], atol=1e-12, rtol=0)


@pytest.mark.parametrize("small", [0.0, 1e-14, 1e-12])
def test_uno_clips_singular_and_weak_pivots(h2, small, monkeypatch):
    eigh = Mock(wraps=np.linalg.eigh)
    monkeypatch.setattr(np.linalg, "eigh", eigh)
    result = state_tracker.compute_uno_diagnostics(
        h2, np.diag([1.8, 2e11]), 0, ovlp=np.diag([1.0, small]),
    )
    eigh.assert_called_once()
    assert result["n_LUNO"] == 0.2


@pytest.mark.parametrize("case", ["nonorthogonal", "fractional", "spin_square", "make_rdm1"])
def test_fused_path_respects_general_references(h2, monkeypatch, case):
    candidate = scf.UHF(h2).run()
    if case == "nonorthogonal":
        candidate.mo_coeff[0, :, 0] *= 0.9
    elif case == "fractional":
        candidate.mo_occ[0, 0] = 0.8
    elif case == "spin_square":
        candidate.spin_square = lambda: (0.123456789, 1.0)
    else:
        density = 0.8 * candidate.make_rdm1()
        candidate.make_rdm1 = lambda: density
    expected = state_tracker.compute_uno_diagnostics(h2, candidate.make_rdm1(), 0)
    fallback = Mock(wraps=state_tracker.compute_spin_square)
    monkeypatch.setattr(state_tracker, "compute_spin_square", fallback)
    result = state_tracker.compute_state_diagnostics(candidate)
    fallback.assert_called_once_with(candidate)
    assert result["uno"] == expected
    assert result["s2"] == candidate.spin_square()[0]


def _translated(reference, distance):
    moved = reference.copy()
    coords = reference.mol.atom_coords(unit="Angstrom") + [0, 0, distance]
    moved.mol = reference.mol.set_geom_(coords, unit="Angstrom", inplace=False)
    return moved


@pytest.mark.parametrize("mode", ["lowdin", "auto"])
def test_atom_following_translation_and_switch_rollback(reference, mode):
    moved = _translated(reference, 0.5)
    original = reference.mol, reference.mo_coeff, reference.mo_occ
    compare = state_tracker.occupied_subspace_lowdin_min_sigma
    assert occupied_subspace_min_sigma(*original, moved.mol, moved.mo_coeff, moved.mo_occ) < 0.70
    assert compare(*original, moved.mol, moved.mo_coeff, moved.mo_occ) > 0.95
    cartesian = StateTracker()
    cartesian.record(reference)
    with pytest.raises(RootContinuityError, match="root_switch"):
        cartesian.record(moved, require_continuity=True)
    tracker = StateTracker(overlap_mode=mode)
    tracker.record(reference)
    for anchor, candidate in [(reference, moved), (moved, reference)]:
        flipped = candidate.copy()
        flipped.mo_occ = candidate.mo_occ.copy()
        channel = flipped.mo_occ if flipped.mo_occ.ndim == 1 else flipped.mo_occ[1]
        pair = [np.flatnonzero(channel > 0)[-1], np.flatnonzero(channel == 0)[0]]
        channel[pair] = channel[pair[::-1]]
        raw = compare(anchor.mol, anchor.mo_coeff, anchor.mo_occ,
                      flipped.mol, flipped.mo_coeff, flipped.mo_occ)
        np.testing.assert_allclose(raw, 0.0, atol=1e-12, rtol=0)
        saved = vars(tracker).copy()
        history = tracker.history.copy()
        with pytest.raises(RootContinuityError, match="root_switch"):
            tracker.record(flipped, require_continuity=True)
        invalid = candidate.copy()
        invalid.spin_square = lambda: (np.nan, 1.0)
        invalid.make_rdm1 = lambda: np.full_like(candidate.make_rdm1(), np.nan)
        with pytest.raises(ValueError, match="density"):
            tracker.record(invalid)
        assert tracker.history == history
        assert all(vars(tracker)[key] is value for key, value in saved.items())
        accepted = tracker.record(candidate, require_continuity=True)
        assert accepted["healthy"] and accepted["min_sigma_occ"] > 0.95


def test_auto_lazy_metric_and_cache_invalidation(h2, monkeypatch):
    reference = scf.UHF(h2).run()
    steps = [_translated(reference, distance) for distance in (0, 0.01, 0.51, 1.01, 1.02, 0)]
    tracker = StateTracker(overlap_mode="auto")
    overlap = Mock(wraps=state_tracker._overlap)
    eigh = Mock(wraps=np.linalg.eigh)
    monkeypatch.setattr(state_tracker, "_overlap", overlap)
    monkeypatch.setattr(np.linalg, "eigh", eigh)
    monkeypatch.setattr(np.linalg, "eigvalsh", Mock(side_effect=AssertionError))
    for index, (step, count) in enumerate(zip(steps, [0, 0, 2, 3, 3, 5]), 1):
        tracker.record(step, require_continuity=True)
        assert overlap.call_count == index
        assert eigh.call_count == count


def test_lowdin_rejects_rank_and_ao_mismatch(h2):
    reference = scf.RHF(h2).run()
    original = h2, reference.mo_coeff, reference.mo_occ
    compare = state_tracker.occupied_subspace_lowdin_min_sigma
    with pytest.raises(ValueError, match="occupied channel"):
        compare(*original, h2, reference.mo_coeff, np.zeros_like(reference.mo_occ))
    larger = scf.RHF(gto.M(atom=h2.atom, basis="6-31g", verbose=0)).run()
    with pytest.raises(ValueError, match="AO count"):
        compare(*original, larger.mol, larger.mo_coeff, larger.mo_occ)
    tracker = StateTracker(overlap_mode="lowdin")
    first = tracker.record(reference)
    with pytest.raises(ValueError, match="AO count"):
        tracker.record(larger)
    assert tracker.history == [first]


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


@pytest.mark.parametrize("family", ["rks", "uks"])
@pytest.mark.parametrize("alignment", [1, 128, 192])
def test_hessian_driver_uses_aligned_scf_quadrature(family, alignment):
    cache = object()
    primary = SimpleNamespace(
        alignment=alignment, coords=cache, weights=cache, non0tab=cache,
        atom_grid={"H": (20, 50)}, prune=None, level=3, cutoff=1e-15,
    )
    coarse = SimpleNamespace(atom_grid=(50, 194))
    class MockKS:
        def __getstate__(self):
            state = dict(self.__dict__)
            state["_numint"] = None
            return state

    reference = MockKS()
    numint = object()
    reference.grids = primary
    reference.cphf_grids = coarse
    reference.with_df = True
    reference._numint = numint
    driver = SimpleNamespace(base=reference)
    reference.Hessian = lambda: driver
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.reference, method.reference_family = reference, family

    assert method._prepare_hessian_driver() is driver
    assert driver.auxbasis_response == 1 and driver.grid_response is True
    assert driver.base is not reference and driver.base.cphf_grids is None
    assert driver.base._numint is numint
    assert driver.base.grids is driver.grids and driver.grids is not primary
    assert driver.grids.alignment == 128
    for name in ("atom_grid", "prune", "level", "cutoff"):
        assert getattr(driver.grids, name) == getattr(primary, name)
    for name in ("coords", "weights", "non0tab"):
        assert getattr(primary, name) is cache
        assert getattr(driver.grids, name) is (cache if alignment == 128 else None)
    assert reference.grids is primary and primary.alignment == alignment
    assert reference.cphf_grids is coarse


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
    monkeypatch.setattr(
        gpu_df_ks, "_gpu_preconditioned_gmres",
        Mock(return_value=(np.array([bad_value]), True, 1, 0.)),
    )
    with pytest.raises(DeePHFCapabilityError, match="Z-vector GMRES"):
        method._zvector_response_gradient(np.ones((2, 2)), {})
    method.reference.Hessian().make_h1.assert_not_called()


@pytest.mark.parametrize(("options", "budget"), [({"max_cycle": 1}, 1), ({}, 200)])
def test_gpu_zvector_raises_when_matvec_budget_is_exhausted(monkeypatch, options, budget):
    nvo = budget + 1
    occupation = np.zeros(nvo + 1)
    occupation[0] = 2
    energy = np.full(nvo + 1, 2.)
    energy[0] = 0.

    def vind(x):
        induced = np.zeros_like(x)
        induced[:, 1:-1] -= x[:, 2:]
        induced[:, 2:] -= x[:, 1:-1]
        return induced

    response = Mock(side_effect=vind)
    method = _mock_zvector_method(monkeypatch, occupation, energy, response)
    potential = np.zeros((nvo + 1, nvo + 1))
    potential[0, 1] = potential[1, 0] = 1.
    with pytest.raises(DeePHFCapabilityError, match=rf"matvecs={budget},"):
        method._zvector_response_gradient(potential, options)
    assert response.call_count == budget


def test_gpu_zvector_checks_the_physical_residual(monkeypatch):
    method = _mock_zvector_method(monkeypatch, np.array([2, 0, 0]), np.array([0., 1., 1.]),
                                  lambda x: x * [0., 0., 5e-4])
    potential = np.ones((3, 3))
    options = {"cphf_tolerance": 1e-3, "max_cycle": 1}
    method._zvector_response_gradient(potential, {**options, "residual_tolerance": 1e-3})
    assert method.operation_counts["gpu_zvector_matvecs"] == 1
    with pytest.raises(DeePHFCapabilityError, match="physical residual"):
        method._zvector_response_gradient(potential, {**options, "residual_tolerance": 1e-6})


@pytest.mark.parametrize("tolerance", [0., -1., np.nan, np.inf])
def test_gpu_zvector_rejects_invalid_residual_tolerance(monkeypatch, tolerance):
    method = _mock_zvector_method(monkeypatch, np.array([2, 0]), np.array([0., 1.]), None)
    with pytest.raises(ValueError, match="residual_tolerance"):
        method._zvector_response_gradient(np.ones((2, 2)), {"residual_tolerance": tolerance})
    method.reference.Hessian().make_h1.assert_not_called()


def _mock_gpu_types(family):
    module = {"rhf": "scf.hf", "uhf": "scf.uhf", "rks": "dft.rks", "uks": "dft.uks"}[family]
    base = type(family.upper(), (), {"__module__": f"gpu4pyscf.{module}"})
    df_base = type("_DFHF", (), {"__module__": "gpu4pyscf.df.df_jk"})
    wrapped = type(f"DF{base.__name__}", (df_base, base), {
        "with_df": object(),
        "undo_df": lambda self: base(),
    })
    return base, wrapped


@pytest.mark.parametrize("family", ["rhf", "uhf", "rks", "uks"])
def test_gpu_family_with_df_wrappers(family):
    base, wrapped = _mock_gpu_types(family)
    assert gpu_reference_family(base()) == family
    assert gpu_reference_family(wrapped()) == family
    assert gpu_reference_family(type("Custom", (base,), {})()) is None
    assert gpu_reference_family(type("Smearing", (wrapped,), {})()) is None
    assert gpu_reference_family(SimpleNamespace(with_df=True, undo_df=base)) is None
    for cls in (base, wrapped):
        only_dfj = cls()
        only_dfj.only_dfj = True
        assert gpu_reference_family(only_dfj) is None


@pytest.mark.parametrize(("name", "module", "parent"), [
    ("ROHF", "scf.rohf", "rhf"), ("ROKS", "dft.roks", "rks"),
])
def test_gpu_family_rejects_restricted_open_shell(name, module, parent):
    base, wrapped = _mock_gpu_types(parent)
    open_shell = type(name, (base,), {"__module__": f"gpu4pyscf.{module}"})
    df_open_shell = type(f"DF{name}", (wrapped.__bases__[0], open_shell), {
        "with_df": object(),
        "undo_df": lambda self: open_shell(),
    })
    assert gpu_reference_family(open_shell()) is None
    assert gpu_reference_family(df_open_shell()) is None


def _mock_gpu_ks(mol, family, xc="pbe", auxbasis="weigend"):
    # CPU orbitals supply valid densities and continuity evidence for the GPU API tests.
    orbitals = (scf.RHF(mol) if family == "rks" else scf.UHF(mol)).run()
    _, wrapped = _mock_gpu_types(family)
    reference = wrapped()
    reference.mol, reference.converged, reference.e_tot = mol, orbitals.converged, orbitals.e_tot
    reference.mo_coeff, reference.mo_occ = orbitals.mo_coeff, orbitals.mo_occ
    reference.mo_energy = orbitals.mo_energy
    reference.xc, reference.verbose = xc, 0
    reference.with_df = SimpleNamespace(auxbasis=auxbasis)
    reference.grids = SimpleNamespace(alignment=128)
    reference.make_rdm1 = lambda: orbitals.make_rdm1(reference.mo_coeff, reference.mo_occ)
    reference.kernel = Mock()
    return reference


@pytest.fixture
def h2():
    return gto.M(atom="H 0 0 0; H 0 0 0.8", basis="sto-3g", verbose=0)


@pytest.fixture
def gpu_spin_on_cpu(monkeypatch):
    monkeypatch.setattr(gpu_method, "require_cuda_device", lambda device: torch.device("cpu"))
    monkeypatch.setattr(workflow, "require_cuda_device", lambda device: torch.device("cpu"))
    monkeypatch.setattr(gpu_method, "torch_from_array", lambda array, *, device: torch.as_tensor(array))
    monkeypatch.setitem(sys.modules, "cupy", np)


def _spin_model(*, ensemble=False, elem_table=None, relative_cutoff_angstrom=None):
    torch.manual_seed(23)

    def member():
        return SpinCorrNet(
            [[0, [0.6, 1.0]]], (5,), elem_table=elem_table,
            relative_cutoff_angstrom=relative_cutoff_angstrom,
        ).double().eval()

    return SpinEnsemble([member(), member()]) if ensemble else member()


@pytest.mark.parametrize(("family", "occupation"), [
    ("rks", [1.75, .25]),
    ("rks", [2., 2.]),
    ("rks", [[2., 0.]]),
    ("uks", [[.9, .1], [1., 0.]]),
    ("uks", [[1., 1.], [0., 0.]]),
    ("uks", [[1., 0.], [1., np.nan]]),
    ("uks", [[1. + 0j, 0.], [1., 0.]]),
    ("uks", [2., 0.]),
])
def test_gpu_method_rejects_invalid_occupations(h2, gpu_spin_on_cpu, family, occupation):
    reference = _mock_gpu_ks(h2, family)
    method = workflow.make_deephf(reference, _spin_model())
    reference.mo_occ = np.array(occupation)
    for evaluate in (method.kernel, method.gradient):
        with pytest.raises(DeePHFCapabilityError, match="integer occupations"):
            evaluate()
    with pytest.raises(DeePHFCapabilityError, match="integer occupations"):
        workflow.make_deephf(reference, _spin_model())


def test_gpu_method_rechecks_only_dfj_after_construction(h2, gpu_spin_on_cpu):
    reference = _mock_gpu_ks(h2, "rks")
    method = workflow.make_deephf(reference, _spin_model())
    reference.only_dfj = True
    for evaluate in (method.kernel, method.gradient):
        with pytest.raises(DeePHFCapabilityError, match="Coulomb and exchange"):
            evaluate()


@pytest.mark.parametrize("change", ["family", "convergence"])
def test_gpu_method_rechecks_reference_before_reusing_cached_results(h2, gpu_spin_on_cpu, change):
    method = workflow.make_deephf(_mock_gpu_ks(h2, "rks"), _spin_model())
    method.kernel()
    if change == "family":
        method.reference = _mock_gpu_ks(h2, "uks")
        error = "exact GPU4PySCF RKS"
    else:
        method.reference.converged = False
        error = "must be converged"
    with pytest.raises(DeePHFCapabilityError, match=error):
        method.kernel()
    assert method.e_tot is method._cache_token is None


@pytest.mark.parametrize("spin_model", [False, True], ids=["scalar", "spin"])
def test_gpu_method_rebuilds_descriptor_for_a_new_reference_geometry(h2, gpu_spin_on_cpu, spin_model):
    basis = [[0, [0.6, 1.0]]]
    model = _spin_model() if spin_model else CorrNet(1, (5,), proj_basis=basis).double().eval()
    method = workflow.make_deephf(_mock_gpu_ks(h2, "rks"), model)
    before = method.descriptor()
    previous_descriptor = method._descriptor
    previous_token = method._descriptor_token
    displaced = h2.set_geom_(h2.atom_coords() * 1.4, unit="Bohr", inplace=False)
    method.reference = _mock_gpu_ks(displaced, "rks")
    fresh = workflow.make_deephf(method.reference, model)

    assert method.kernel() == pytest.approx(fresh.kernel(), abs=1e-13, rel=0)
    assert method._descriptor is not previous_descriptor and method._descriptor.mol is displaced
    assert method._descriptor_token == fresh._descriptor_token != previous_token
    assert not np.allclose(method.descriptor(), before)
    np.testing.assert_allclose(method.descriptor(), fresh.descriptor(), atol=1e-13, rtol=0)


def test_gpu_method_revalidates_scalar_model_when_projector_changes(h2, gpu_spin_on_cpu):
    model = CorrNet(1, (5,), proj_basis=[[0, [0.6, 1.0]]]).double().eval()
    method = workflow.make_deephf(_mock_gpu_ks(h2, "rks"), model)
    method.kernel()
    method._projector_basis[0][1][0] = 0.7
    with pytest.raises(DeePHFCapabilityError, match="projector metadata"):
        method.kernel()
    assert method.e_tot is method._cache_token is None


@pytest.mark.parametrize(("owner", "attribute", "value"), [
    (None, "disp", "d3bj"), ("with_df", "auxbasis", {"H": "weigend"}),
    ("grids", "atom_grid", {"H": (30, 110)}), ("grids", "level", 2),
    ("grids", "prune", dft.gen_grid.nwchem_prune),
    ("grids", "radi_method", dft.radi.treutler),
    ("grids", "becke_scheme", dft.gen_grid.original_becke), ("grids", "alignment", 192),
])
def test_gpu_cache_tracks_live_hamiltonian_settings(h2, gpu_spin_on_cpu, owner, attribute, value):
    reference = _mock_gpu_ks(h2, "rks")
    method = workflow.make_deephf(reference, _spin_model())
    method.kernel()
    before = method._cache_token
    descriptor = method._descriptor
    setattr(reference if owner is None else getattr(reference, owner), attribute, value)
    method.kernel()
    assert method._cache_token != before
    assert method._descriptor is descriptor


@pytest.mark.parametrize("backend", ["direct", "zvector"])
@pytest.mark.parametrize("nelec", [(1, 0), (0, 1), (1, 2)])
def test_gpu_response_rejects_unsupported_uks_spin_populations(gpu_spin_on_cpu, nelec, backend):
    atom = "H 0 0 0" if sum(nelec) == 1 else "H 0 0 0; H 0 0 1.4; H 1.3 0 0"
    mol = gto.M(atom=atom, spin=nelec[0] - nelec[1], basis="sto-3g", verbose=0)
    reference = _mock_gpu_ks(mol, "uks")
    assert mol.nelec == nelec
    reference.Hessian = Mock(side_effect=AssertionError("GPU Hessian must not be called"))
    method = workflow.make_deephf(reference, _spin_model())
    method._native_gradient_driver = Mock(**{"return_value.kernel.return_value": np.zeros((mol.natm, 3))})
    assert np.isfinite(method.kernel())
    with pytest.raises(DeePHFCapabilityError, match="N_alpha >= N_beta > 0"):
        method.gradient(backend=backend)
    reference.Hessian.assert_not_called()


def test_gpu_zvector_honors_supported_adjoint_options_and_rejects_others(h2, gpu_spin_on_cpu):
    reference = _mock_gpu_ks(h2, "rks")
    method = workflow.make_deephf(
        reference, _spin_model(), response_options={"max_cycle": 20},
        adjoint_options={"max_cycle": 2, "residual_tolerance": 1e-8},
    )
    gradient = np.zeros((h2.natm, 3))
    method._native_gradient_driver = Mock(**{"return_value.kernel.return_value": gradient})
    method._zvector_response_gradient = Mock(return_value=gradient)
    method.gradient(backend="zvector", max_cycle=1)
    assert method._zvector_response_gradient.call_args.args[1] == {
        "max_cycle": 1, "residual_tolerance": 1e-8,
    }
    method.adjoint_options["krylov_restart"] = 10
    with pytest.raises(ValueError, match="zvector adjoint options: krylov_restart"):
        method.nuc_grad_method(backend="zvector")
    method.adjoint_options.clear()
    with pytest.raises(ValueError, match="zvector response options: coordinate_block_size"):
        method.nuc_grad_method(backend="zvector", coordinate_block_size=2)
    method.nuc_grad_method(backend="direct", coordinate_block_size=2)


@pytest.mark.parametrize("family", ["rks", "uks"])
@pytest.mark.parametrize("ensemble", [False, True], ids=["corrnet", "ensemble"])
def test_public_gpu_df_ks_spin_factory_and_evaluator(h2, gpu_spin_on_cpu, monkeypatch, family, ensemble):
    reference = _mock_gpu_ks(h2, family)
    model = _spin_model(ensemble=ensemble)
    expected_energy = reference.e_tot + model.correction_from_density(h2, reference.make_rdm1())
    native_gradient = np.full((h2.natm, 3), 0.25)
    monkeypatch.setattr(
        GPUDeePHF, "_native_gradient_driver", lambda self: Mock(**{"kernel.return_value": native_gradient})
    )
    monkeypatch.setattr(
        GPUDeePHF, "_zvector_response_gradient", lambda self, potential, opts: np.zeros_like(native_gradient)
    )
    options = {"cphf_tolerance": 1e-9}
    method = workflow.make_deephf(reference, model, response_options=options)
    assert type(method) is gpu_method.GPU_METHOD_CLASSES[family]
    assert method.response_options == options
    assert method.kernel() == pytest.approx(expected_energy)
    expected_gradient = native_gradient + method._spin_explicit
    with pytest.raises(ValueError, match="projector basis differs"):
        workflow.make_deephf(reference, model, projector_basis=[[0, [0.7, 1.0]]])
    energy = workflow._evaluate_reference(reference, model, energy_only=True)
    result = workflow._evaluate_reference(reference, model, backend="zvector")
    assert energy["e_tot"] == pytest.approx(expected_energy)
    assert set(energy) == {"converged", "e_base", "e_corr", "e_tot"}
    assert result["e_tot"] == pytest.approx(expected_energy)
    np.testing.assert_allclose(result["descriptor"], method.descriptor())
    np.testing.assert_allclose(result["gradient"], expected_gradient, atol=1e-14)
    np.testing.assert_allclose(result["force"], -expected_gradient, atol=1e-14)


@pytest.mark.parametrize("family", ["rks", "uks"])
def test_gpu_df_ks_relative_spin_uses_forward_only_energy_path(h2, gpu_spin_on_cpu, monkeypatch, family):
    reference = _mock_gpu_ks(h2, family)
    model = _spin_model(relative_cutoff_angstrom=3.)
    expected = reference.e_tot + model.correction_from_density(h2, reference.make_rdm1())
    flags = []
    model.register_forward_pre_hook(lambda module, args: flags.append((module.training, torch.is_grad_enabled())))
    model.train()
    monkeypatch.setattr(workflow, "build_gpu_df_ks_reference", Mock(return_value=reference))
    differentiability = Mock(side_effect=AssertionError("energy-only must skip force checks"))
    monkeypatch.setattr(gpu_method, "validate_differentiability", differentiability)
    options = {"family": family, "density_fit": True}
    result = workflow.evaluate_molecule(h2, model, energy_only=True, **options)
    assert result["e_tot"] == pytest.approx(expected)
    assert set(result) == {"converged", "e_base", "e_corr", "e_tot"}
    assert flags == [(False, False)]
    differentiability.assert_not_called()
    with pytest.raises(DeePHFCapabilityError, match="relative-spin checkpoints support energy-only"):
        workflow.evaluate_molecule(h2, model, energy_only=False, **options)


@pytest.mark.parametrize(("attribute", "value", "error"), [
    ("converged", False, "converged"), ("e_tot", np.nan, "energy must be finite"),
    ("e_tot", np.complex128(1j), "energy must be a real scalar"),
    ("make_rdm1", lambda: np.ones((1, 1)), "AO density"),
    ("make_rdm1", lambda: np.full((2, 2), np.inf), "AO density"),
])
def test_gpu_spin_forward_energy_validates_the_reference(h2, gpu_spin_on_cpu, attribute, value, error):
    reference = _mock_gpu_ks(h2, "rks")
    setattr(reference, attribute, value)
    with pytest.raises(DeePHFCapabilityError, match=error):
        workflow._evaluate_reference(reference, _spin_model(), energy_only=True)


@pytest.mark.parametrize("mutation", ["member", "orbitals", "energy"])
def test_gpu_spin_cache_tracks_ensemble_and_reference_state(h2, gpu_spin_on_cpu, mutation):
    reference = _mock_gpu_ks(h2, "rks")
    model = _spin_model(ensemble=True)
    method = workflow.make_deephf(reference, model)
    first_gradient = np.zeros((h2.natm, 3))
    second_gradient = np.full_like(first_gradient, 0.25)
    driver = Mock()
    driver.kernel.side_effect = [first_gradient, second_gradient]
    method._native_gradient_driver = Mock(return_value=driver)
    method._zvector_response_gradient = Mock(return_value=np.zeros_like(first_gradient))
    energy = method.kernel()
    initial = first_gradient + method._spin_explicit
    np.testing.assert_allclose(method.gradient(backend="zvector"), initial, atol=1e-14)
    np.testing.assert_allclose(method.gradient(backend="zvector"), initial, atol=1e-14)
    assert driver.kernel.call_count == 1

    if mutation == "member":
        with torch.no_grad():
            model.members[0].network.energy_const.add_(2.0)
        expected_energy = energy + 1.0
    elif mutation == "energy":
        reference.e_tot += 0.75
        expected_energy = energy + 0.75
    else:
        reference.mo_coeff = reference.mo_coeff @ np.array([[0.8, -0.6], [0.6, 0.8]])
        expected_energy = reference.e_tot + model.correction_from_density(h2, reference.make_rdm1())
        assert abs(expected_energy - energy) > 1e-6
    assert method.kernel() == pytest.approx(expected_energy)
    assert method._gradient is None and method._gradient_token is None
    # Rotating the orbitals can also change the explicit projector contribution.
    updated = method.gradient(backend="zvector")
    np.testing.assert_allclose(updated, second_gradient + method._spin_explicit, atol=1e-14)
    assert driver.kernel.call_count == 2


def test_gpu_spin_failed_evaluation_leaves_cache_empty(h2, gpu_spin_on_cpu):
    reference = _mock_gpu_ks(h2, "rks")
    model = _spin_model(elem_table=([2], [0.1]))
    method = workflow.make_deephf(reference, model)
    with pytest.raises(KeyError):
        method.kernel()
    assert method._workspace is method.e_tot is method._cache_token is None
    assert method._density is method._spin_potential is method._descriptor_values is None
    model.network.elem_dict[1] = 0.2
    expected = reference.e_tot + model.correction_from_density(h2, reference.make_rdm1())
    assert method.kernel() == pytest.approx(expected)


def test_gpu_scalar_failed_evaluation_leaves_cache_empty(h2, gpu_spin_on_cpu):
    reference = _mock_gpu_ks(h2, "rks")
    method = workflow.make_deephf(reference, None, projector_basis=[[0, [0.6, 1.0]]])
    method._element_constant = Mock(side_effect=[KeyError(1), 0.0])
    with pytest.raises(KeyError):
        method.kernel()
    assert (method.e_base, method.e_corr, method.e_tot) == (None, None, None)
    assert method._workspace is method._density is method._cache_token is None
    assert method.kernel() == pytest.approx(reference.e_tot)


def test_gpu_controlled_calculation_rejects_model_mutation(h2, gpu_spin_on_cpu):
    reference = _mock_gpu_ks(h2, "rks")
    model = _spin_model(ensemble=True)
    method = workflow.make_deephf(reference, model)
    with pytest.raises(DeePHFCapabilityError, match="scientific state changed"):
        with method._controlled_calculation():
            initial = method.kernel()
            with torch.no_grad():
                model.members[0].network.energy_const.add_(2.0)
    assert method._workspace is method.e_tot is method._cache_token is None
    assert method.kernel() == pytest.approx(initial + 1.0)


@pytest.fixture
def gpu_ks_factories(monkeypatch):
    rks, uks = Mock(), Mock()
    for factory in (rks, uks):
        mf = factory.return_value.density_fit.return_value
        mf.e_tot = mf.energy_tot.return_value = -1.
        mf.get_grad.return_value = np.zeros(1)
        mf.mo_coeff = np.eye(2)
        mf.canonicalize.return_value = np.zeros(2), mf.mo_coeff
    dft_module = SimpleNamespace(
        rks=SimpleNamespace(RKS=rks), uks=SimpleNamespace(UKS=uks)
    )
    monkeypatch.setitem(sys.modules, "gpu4pyscf.dft", dft_module)
    cupy = Mock()
    cupy.asarray.side_effect = np.asarray
    cupy.linalg.norm = np.linalg.norm
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    monkeypatch.setattr(gpu_df_ks, "require_cuda_device", Mock(return_value=torch.device("cpu")))
    return rks, uks


@pytest.mark.parametrize("spin", [0, 1])
def test_gpu_df_ks_builder_forwards_settings(gpu_ks_factories, spin, monkeypatch, capsys):
    monkeypatch.setenv("DEEPHF_SCF_DEBUG", "1")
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
    mf.get_init_guess.assert_not_called()
    mf.to_cpu.assert_not_called()
    fock = mf.get_fock.return_value
    mf.get_grad.assert_called_once_with(mf.mo_coeff, mf.mo_occ, fock)
    mf.canonicalize.assert_called_once_with(mf.mo_coeff, mf.mo_occ, fock=fock)
    assert capsys.readouterr().err == ""
    assert mf.grids.atom_grid == (30, 110) and mf.grids.prune is None
    assert mf.cphf_grids is None
    assert (mf.disp, mf.conv_tol, mf.conv_tol_grad, mf.max_cycle) == (
        "d3bj",
        1e-9,
        1e-5,
        35,
    )


def test_gpu_df_ks_builder_accepts_unrestricted_singlet(gpu_ks_factories, h2):
    rks, uks = gpu_ks_factories
    mf = uks.return_value.density_fit.return_value
    mf.converged = True
    result = build_gpu_df_ks_reference(h2, unrestricted=True, verbose=4)
    assert result is mf
    uks.assert_called_once_with(h2, xc="wb97x")
    rks.assert_not_called()
    assert mf.init_guess_breaksym == 1 and mf.verbose == 4
    assert mf._deepks_df_ks_spec["unrestricted"] is True
    assert mf._deepks_df_ks_spec["family"] == "uks"
    mf.get_grad.assert_called_once()
    mf.canonicalize.assert_called_once()
    with pytest.raises(ValueError, match="restricted DF-KS requires molecular spin zero"):
        build_gpu_df_ks_reference(SimpleNamespace(spin=1), unrestricted=False)


def test_gpu_df_ks_builder_initializes_cuda_before_backend_imports(gpu_ks_factories, h2, monkeypatch):
    events = []
    original_import = builtins.__import__

    def trace_import(name, *args, **kwargs):
        if name in {"cupy", "gpu4pyscf.dft"}:
            events.append(name)
        return original_import(name, *args, **kwargs)

    gpu_ks_factories[0].return_value.density_fit.return_value.converged = True
    gpu_df_ks.require_cuda_device.side_effect = lambda device: events.append(("cuda", device))
    monkeypatch.setattr(builtins, "__import__", trace_import)
    build_gpu_df_ks_reference(h2, device="cuda:1")
    assert events[:3] == [("cuda", "cuda:1"), "cupy", "gpu4pyscf.dft"]


def test_gpu_df_ks_first_pass_rejects_excessive_physical_fock_residual(gpu_ks_factories, h2, monkeypatch):
    mf = gpu_ks_factories[0].return_value.density_fit.return_value
    mf.kernel.side_effect = lambda **kwargs: setattr(mf, "converged", True)
    mf.get_grad.return_value = np.array([1e-3])

    def recover(reference, soscf_fallback):
        assert reference is mf and not mf.converged
        assert soscf_fallback is False
        mf.converged = True

    fallback = Mock(side_effect=recover)
    monkeypatch.setattr(gpu_df_ks, "_recover_gpu_df_ks", fallback)
    assert build_gpu_df_ks_reference(h2, soscf_fallback=False) is mf
    mf.get_grad.assert_called_once_with(mf.mo_coeff, mf.mo_occ, mf.get_fock.return_value)
    mf.canonicalize.assert_not_called()
    fallback.assert_called_once_with(mf, False)


@pytest.mark.parametrize(("family", "seed_kind", "backend", "device"), [
    ("rks", "dm0", None, None),
    ("uks", "initial_reference", "gpu4pyscf", "cuda"),
    ("uks", "dm0", "gpu4pyscf", "cuda:1"),
])
def test_evaluate_molecule_routes_to_gpu_df_ks_builder(
    h2, gpu_spin_on_cpu, monkeypatch, family, seed_kind, backend, device,
):
    reference = _mock_gpu_ks(h2, family)
    native_build = Mock(return_value=reference)
    monkeypatch.setattr(workflow, "build_gpu_df_ks_reference", native_build)
    seed = reference.make_rdm1() if seed_kind == "dm0" else reference
    model = _spin_model()
    dft_args = {"xc": "pbe", "disp": None, "atom_grid": {"H": (30, 110)}}
    scf_args = {"conv_tol": 1e-9, "conv_tol_grad": 1e-6, "max_cycle": 50}
    result = workflow.evaluate_molecule(
        h2, model, family=family, density_fit=True, scf_backend=backend, scf_device=device,
        energy_only=True, dft_args=dft_args, scf_args=scf_args, verbose=3, **{seed_kind: seed},
    )
    native_build.assert_called_once_with(
        h2, unrestricted=(family == "uks"), auxbasis="def2-svp-jkfit",
        dm0=None if seed_kind != "dm0" else seed,
        initial_reference=None if seed_kind != "initial_reference" else seed,
        verbose=3, **dft_args, **scf_args,
        **({"device": device} if device == "cuda:1" else {}),
    )
    expected_energy = reference.e_tot + model.correction_from_density(h2, reference.make_rdm1())
    assert result["e_tot"] == pytest.approx(expected_energy)


def _use_mock_uks_factory(factory, generated):
    def create(mol, *, xc):
        reference = _mock_gpu_ks(mol, "uks", xc=xc)
        original_make_rdm1 = reference.make_rdm1
        reference.make_rdm1 = Mock(side_effect=lambda *args: original_make_rdm1())
        reference.get_hcore, reference.get_veff, reference.get_fock = Mock(), Mock(), Mock()
        reference.energy_tot = Mock(return_value=reference.e_tot)
        reference.get_grad = Mock(return_value=np.zeros(1))
        reference.canonicalize = Mock(return_value=(reference.mo_energy, reference.mo_coeff))
        generated.append(reference)

        def density_fit(*, auxbasis):
            reference.with_df.auxbasis = auxbasis
            return reference

        return SimpleNamespace(density_fit=density_fit)

    factory.side_effect = create


def test_gpu_df_ks_builder_validates_and_projects_an_initial_reference(h2, gpu_ks_factories):
    _, uks = gpu_ks_factories
    generated = []
    _use_mock_uks_factory(uks, generated)
    seed = _mock_gpu_ks(h2, "uks", xc="pbe", auxbasis="weigend")
    molecule = h2.set_geom_(h2.atom_coords() * 1.1, unit="Bohr", inplace=False)
    target = workflow.build_reference(
        molecule, "uks", density_fit=True, auxbasis="weigend", dft_args={"xc": "pbe"},
        initial_reference=seed,
    )
    expected = scf.addons.project_dm_nr2nr(h2, seed.make_rdm1(), molecule)
    np.testing.assert_allclose(target.kernel.call_args.kwargs["dm0"], expected)
    with pytest.raises(ValueError, match="functional mismatch"):
        build_gpu_df_ks_reference(
            molecule, xc="b3lyp", unrestricted=True, auxbasis="weigend", initial_reference=seed,
        )
    assert generated[-1].kernel.call_count == 0
    with pytest.raises(ValueError, match="supply only one"):
        build_gpu_df_ks_reference(molecule, dm0=expected, initial_reference=seed)


@pytest.mark.parametrize("backend", ["direct", "zvector", "finite_difference"])
def test_gpu_scanner_preserves_df_ks_hamiltonian(
    h2, gpu_spin_on_cpu, gpu_ks_factories, monkeypatch, backend,
):
    _, uks = gpu_ks_factories
    generated = []
    _use_mock_uks_factory(uks, generated)
    grids = {"H": (30, 110)}
    reference = build_gpu_df_ks_reference(
        h2, unrestricted=True, xc="b3lyp", disp="d3bj", auxbasis="weigend",
        atom_grid=grids, conv_tol=1e-9, conv_tol_grad=1e-6, max_cycle=30,
        soscf_fallback=False, verbose=3,
    )
    spec = reference._deepks_df_ks_spec.copy()
    grids["H"] = (20, 50)
    assert spec["atom_grid"] == {"H": (30, 110)}
    gradient = Mock(return_value=np.zeros((h2.natm, 3)))
    monkeypatch.setattr(GPUDeePHF, "_analytic_gradient", gradient)
    rebuild = Mock(wraps=build_gpu_df_ks_reference)
    monkeypatch.setattr("deepks.deephf.gpu_scanner.build_gpu_df_ks_reference", rebuild)
    adjoint_options = {"response_grid": 1} if backend == "zvector" else {}
    backend_options = {"cphf_grid": (50, 194)} if backend == "zvector" else {}
    driver_options = {"cphf_tolerance": 1e-6} if backend == "zvector" else {}
    method = workflow.make_deephf(reference, _spin_model(), adjoint_options=adjoint_options)
    if backend == "finite_difference":
        scanner = GPUDeePHFFiniteDifferenceScanner.from_method(method)
    else:
        driver = method.nuc_grad_method(backend=backend, **driver_options)
        scanner = driver.as_scanner(backend_options=backend_options)
    reference._deepks_df_ks_spec["xc"] = "lda"
    scanner(h2)
    displaced = h2.set_geom_(h2.atom_coords() * 1.02, unit="Bohr", inplace=False)
    scanner(displaced)
    assert len(scanner.records) == 2 and scanner.converged
    assert scanner.reference is not reference and scanner.reference.mol is displaced
    assert all(call.kwargs["device"] == scanner.device for call in rebuild.call_args_list)
    assert all(ref._deepks_df_ks_spec == spec for ref in generated[1:])
    for ref in generated[1:]:
        assert ref.xc == "b3lyp" and ref.disp == "d3bj"
        assert ref.with_df.auxbasis == "weigend" and ref.grids.atom_grid == spec["atom_grid"]
        assert gpu_reference_family(ref) == "uks" and ref.init_guess_breaksym == 1
        assert ref.kernel.call_args.kwargs["dm0"] is not None
    if backend == "finite_difference":
        assert len(generated) > 2
        gradient.assert_not_called()
    else:
        assert len(generated) == gradient.call_count == 2
        assert all(call.kwargs["backend"] == backend for call in gradient.call_args_list)
        expected_options = {**driver_options, **backend_options}
        assert all(call.kwargs["response_options"] == expected_options for call in gradient.call_args_list)
        assert scanner.method.adjoint_options == adjoint_options


@pytest.mark.parametrize(("owner", "attribute", "value"), [
    (None, "xc", "pbe"), (None, "disp", None), ("with_df", "auxbasis", "def2-universal-jkfit"),
    ("grids", "atom_grid", (20, 50)), ("grids", "prune", dft.gen_grid.nwchem_prune),
    (None, "cphf_grids", SimpleNamespace(atom_grid=(20, 50))),
])
def test_gpu_scanner_rejects_mutated_initial_df_ks_hamiltonian(
    h2, gpu_spin_on_cpu, gpu_ks_factories, owner, attribute, value,
):
    _use_mock_uks_factory(gpu_ks_factories[1], [])
    reference = build_gpu_df_ks_reference(h2, unrestricted=True)
    method = workflow.make_deephf(reference, _spin_model())
    setattr(reference if owner is None else getattr(reference, owner), attribute, value)
    with pytest.raises(DeePHFCapabilityError, match="Hamiltonian differs"):
        GPUDeePHFGradientScanner.from_method(method)


@pytest.mark.parametrize("mutation", ["disp", "atom_grid"])
def test_gpu_scanner_rejects_mutated_initial_non_df_ks_hamiltonian(h2, gpu_spin_on_cpu, mutation):
    base, _ = _mock_gpu_types("rks")

    def initialize(reference, mol):
        reference.mol = mol
        reference.grids = dft.gen_grid.Grids(mol)
        reference.cphf_grids = dft.gen_grid.Grids(mol)
        reference.cphf_grids.atom_grid = (50, 194)
        reference.disp = None

    base.__init__ = initialize
    reference = base(h2)
    reference._deepks_dft_args = workflow._configure_gpu_dft(reference, h2, None, build_grids=False)
    orbitals = _mock_gpu_ks(h2, "rks")
    for name in ("converged", "e_tot", "mo_coeff", "mo_occ", "mo_energy", "make_rdm1"):
        setattr(reference, name, getattr(orbitals, name))
    method = workflow.make_deephf(reference, _spin_model())
    GPUDeePHFGradientScanner.from_method(method)
    if mutation == "disp":
        reference.disp = "d3bj"
    else:
        reference.grids.atom_grid = (30, 110)
    with pytest.raises(DeePHFCapabilityError, match="Hamiltonian differs"):
        GPUDeePHFGradientScanner.from_method(method)


@pytest.mark.parametrize("scanner_type", [GPUDeePHFGradientScanner, GPUDeePHFFiniteDifferenceScanner])
def test_gpu_scanner_rejects_changed_hamiltonian_in_rebuilt_reference(
    h2, gpu_spin_on_cpu, gpu_ks_factories, monkeypatch, scanner_type,
):
    _use_mock_uks_factory(gpu_ks_factories[1], [])
    reference = build_gpu_df_ks_reference(h2, unrestricted=True)
    method = workflow.make_deephf(reference, _spin_model())
    scanner = scanner_type.from_method(method)
    build = scanner._build_reference

    def altered_build(molecule, **options):
        result = build(molecule, **options)
        result.grids.atom_grid = (20, 50)
        return result

    monkeypatch.setattr(scanner, "_build_reference", altered_build)
    if scanner_type is GPUDeePHFFiniteDifferenceScanner:
        molecule, label = h2, "finite-difference reference"
    else:
        molecule = h2.set_geom_(h2.atom_coords() * 1.02, unit="Bohr", inplace=False)
        label = "candidate reference"
    with pytest.raises(GPUDeePHFScannerError, match=f"{label} changed the GPU reference Hamiltonian"):
        scanner(molecule)
    assert scanner._anchor_reference is reference and not scanner.records
    assert not scanner.converged and scanner.reference is None


@pytest.mark.parametrize(("family", "with_df"), [("rhf", True), ("rks", False), ("uks", True)])
def test_gpu_scanner_rejects_undocumented_df_or_ks_reference(family, with_df):
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.reference_family = family
    method.reference = SimpleNamespace(with_df=object() if with_df else None)
    for scanner_type in (GPUDeePHFGradientScanner, GPUDeePHFFiniteDifferenceScanner):
        with pytest.raises(DeePHFCapabilityError, match="reproducible DF or KS settings"):
            scanner_type.from_method(method)


def test_gpu_df_ks_builder_rejects_unconverged_reference(gpu_ks_factories):
    rks, _ = gpu_ks_factories
    mf = rks.return_value.density_fit.return_value
    mf.converged = False
    with pytest.raises(DeePHFCapabilityError, match="failed to converge"):
        build_gpu_df_ks_reference(SimpleNamespace(spin=0), soscf_fallback=False)
    mf.kernel.assert_any_call(dm0=mf.make_rdm1.return_value)
    mf.newton.assert_not_called()


@pytest.mark.parametrize("stationary_guess", ["current", "fresh", None])
def test_shifted_convergence_requires_a_physical_gradient(gpu_ks_factories, stationary_guess):
    mf = gpu_ks_factories[1].return_value.density_fit.return_value
    mf.level_shift, mf.diis_start_cycle, mf.e_tot = 0., 1, -10.
    mf.newton.return_value.converged = False
    mf.newton.return_value.mo_coeff = None
    shifts = []

    def oscillatory_kernel(dm0):
        shifts.append(mf.level_shift)
        mf.converged = mf.level_shift > 0  # Plain DIIS always oscillates.

    def residual(*args):
        assert mf.level_shift == mf.damp == 0.
        guess = "fresh" if mf.get_init_guess.called else "current"
        return [1e-8 if stationary_guess == guess and shifts[-1] == 0.05 else 1e-3]

    mf.kernel.side_effect = oscillatory_kernel
    mf.get_grad.side_effect = residual
    sys.modules["cupy"].linalg.norm = np.linalg.norm
    mf.energy_tot.return_value = mf.e_tot
    mf.canonicalize.return_value = (np.arange(2), np.eye(2))
    mol = SimpleNamespace(spin=1)
    schedule = [0.5, 0.2, 0.05, 0.]
    if stationary_guess:
        assert build_gpu_df_ks_reference(mol) is mf
        assert shifts == [0.] + (schedule if stationary_guess == "fresh" else []) + schedule[:3]
        assert mf.converged
        mf.canonicalize.assert_called_once()
        assert mf.newton.call_count == int(stationary_guess == "fresh")
    else:
        with pytest.raises(DeePHFCapabilityError, match="failed to converge"):
            build_gpu_df_ks_reference(mol, soscf_fallback=False)
        assert shifts == [0.] + schedule * 2
        assert not mf.converged
        mf.canonicalize.assert_not_called()
    if stationary_guess != "current":
        mf.get_init_guess.assert_called_once_with()
        assert mf.kernel.call_args_list[5].kwargs["dm0"] is mf.get_init_guess.return_value
    assert (mf.level_shift, mf.damp, mf.diis_start_cycle, mf.max_cycle) == (0., 0., 1, 150)


def test_annealing_restores_controls_after_kernel_errors(gpu_ks_factories, monkeypatch, capsys):
    monkeypatch.setenv("DEEPHF_SCF_DEBUG", "1")
    mf = gpu_ks_factories[1].return_value.density_fit.return_value
    mf.diis_start_cycle, mf.max_cycle = 3, 17
    mf.kernel.side_effect = np.linalg.LinAlgError("invalid seed")
    with pytest.raises(DeePHFCapabilityError, match="fresh guess: invalid seed"):
        _recover_gpu_df_ks(mf, soscf_fallback=False)
    assert mf.kernel.call_count == 2
    assert not mf.converged
    assert (mf.level_shift, mf.damp, mf.diis_start_cycle, mf.max_cycle) == (0., 0., 3, 17)
    current, fresh = capsys.readouterr().err.splitlines()
    for label, line in (("current", current), ("fresh", fresh)):
        assert line.startswith(f"[SCF] GPU {label} ")
        assert "converged=False e_tot=n/a residual=n/a dt=" in line
        assert line.endswith("error=LinAlgError")


@pytest.mark.parametrize("fresh_min", [0.001, 0.01, 0.1], ids=["improved", "tied", "worse"])
def test_fresh_annealing_retries_gpu_newton_only_on_improvement(gpu_ks_factories, fresh_min):
    mf = gpu_ks_factories[1].return_value.density_fit.return_value
    mf.diis_start_cycle, mf.max_cycle = 2, 19
    # Encode each trial's residual in its mock orbital coefficient. Both
    # schedules end with a poorer iterate than the best one they produced.
    trials = iter([0.2, 0.01, 0.25, 0.3, 0.2, fresh_min, 0.25, 0.3])
    events = []

    def kernel(dm0):
        mf.mo_coeff = np.array([next(trials)])
        mf.converged = False
        events.append(("anneal", mf.level_shift))

    mf.kernel.side_effect = kernel
    mf.get_grad.side_effect = lambda coeff, occ, fock: coeff
    sys.modules["cupy"].linalg.norm = np.linalg.norm
    mf.get_init_guess.side_effect = lambda: events.append("fresh")
    nr = mf.newton.return_value
    nr.converged = False
    nr.mo_coeff = None
    nr.kernel.side_effect = lambda coeff, occ: events.append(("Newton", float(coeff[0])))

    def to_cpu():
        events.append("CPU")
        raise RuntimeError("no CPU backend")

    mf.to_cpu.side_effect = to_cpu
    with pytest.raises(DeePHFCapabilityError, match="no CPU backend"):
        _recover_gpu_df_ks(mf, soscf_fallback=True)
    schedule = [("anneal", shift) for shift in (0.5, 0.2, 0.05, 0.)]
    expected = [*schedule, ("Newton", 0.01), "fresh", *schedule]
    if fresh_min < 0.01:
        expected.append(("Newton", fresh_min))
    assert events == [*expected, "CPU"]
    assert (mf.level_shift, mf.damp, mf.diis_start_cycle, mf.max_cycle) == (0., 0., 2, 19)


@pytest.mark.parametrize("first_polish_converges", [True, False])
def test_shifted_scf_immediately_polishes_a_near_stationary_root(
        gpu_ks_factories, monkeypatch, capsys, first_polish_converges):
    monkeypatch.setenv("DEEPHF_SCF_DEBUG", "1")
    mf = gpu_ks_factories[1].return_value.density_fit.return_value
    mf.diis_start_cycle, mf.max_cycle = 2, 31
    mf.conv_tol, mf.conv_tol_grad, mf.e_tot = 1e-10, 1e-6, -10.
    mf.energy_tot.return_value = mf.e_tot
    mf.canonicalize.side_effect = lambda coeff, occ, **kw: (np.zeros(1), coeff)
    sys.modules["cupy"].asarray = np.asarray
    sys.modules["cupy"].linalg.norm = np.linalg.norm
    mf.get_grad.side_effect = lambda coeff, occ, fock: coeff
    events = []

    def anneal(dm0):
        events.append(("anneal", mf.level_shift))
        mf.mo_coeff, mf.mo_occ = np.array([1e-5]), np.ones(1)
        mf.converged = True

    nr = mf.newton.return_value
    nr.e_tot, nr.mo_occ = mf.e_tot, np.ones(1)

    def polish(coeff, occ):
        assert mf.level_shift == mf.damp == 0.
        events.append(("SOSCF", float(coeff[0])))
        nr.converged = first_polish_converges or nr.kernel.call_count > 1
        nr.mo_coeff = np.array([1.5e-7 if nr.converged else 2e-6])

    mf.kernel.side_effect = anneal
    nr.kernel.side_effect = polish
    _recover_gpu_df_ks(mf, soscf_fallback=True)
    expected = [("anneal", 0.5), ("SOSCF", 1e-5)]
    if not first_polish_converges:
        # The first Newton solve hit its limit but improved the determinant.
        expected.extend([("anneal", 0.2), ("SOSCF", 2e-6)])
    assert events == expected
    assert mf.converged and mf.max_cycle == 31
    mf.get_init_guess.assert_not_called()
    mf.to_cpu.assert_not_called()
    mf.canonicalize.assert_called_once()
    trace = capsys.readouterr().err.splitlines()
    assert "residual=1.000e-05" in trace[0] and "rejected de=0.000e+00" in trace[0]
    assert "GPU SOSCF (current shift=0.5)" in trace[1]


@pytest.mark.parametrize("improving_seed", ["ADIIS", "EDIIS"])
def test_cpu_seed_triggers_gpu_polish_only_after_improvement(
        gpu_ks_factories, monkeypatch, capsys, improving_seed):
    monkeypatch.setenv("DEEPHF_SCF_DEBUG", "1")
    mf = gpu_ks_factories[1].return_value.density_fit.return_value
    mf.diis_start_cycle, mf.max_cycle = 1, 21
    mf.conv_tol, mf.conv_tol_grad, mf.e_tot = 1e-10, 1e-6, -10.
    mf.energy_tot.return_value = mf.e_tot
    mf.canonicalize.side_effect = lambda coeff, occ, **kw: (np.zeros(1), coeff)
    cp = sys.modules["cupy"]
    cp.asarray, cp.asnumpy, cp.linalg.norm = np.asarray, np.asarray, np.linalg.norm
    mf.get_grad.side_effect = lambda coeff, occ, fock: coeff
    events = []

    def kernel(dm0):
        if isinstance(dm0, np.ndarray):
            events.append(("refine", float(dm0[0])))
            mf.mo_coeff, mf.converged = dm0, True
        else:
            mf.mo_coeff, mf.converged = np.array([1e-3]), False
        mf.mo_occ = np.ones(1)

    nr = mf.newton.return_value
    nr.e_tot, nr.mo_occ = mf.e_tot, np.ones(1)

    def polish(coeff, occ):
        events.append(("SOSCF", float(coeff[0])))
        nr.converged = float(coeff[0]) == 4.25e-6
        nr.mo_coeff = np.array([1.5e-7]) if nr.converged else None

    def seeds(cpu, dm, errors):
        for label in ("ADIIS", "EDIIS"):
            events.append(label)
            residual = 4.25e-6 if label == improving_seed else 1e-3
            yield label, np.array([residual]), None
        pytest.fail("GPU polishing should finish recovery before another CPU seed")

    monkeypatch.setattr(gpu_df_ks, "_cpu_ks_seeds", seeds)
    mf.kernel.side_effect = kernel
    nr.kernel.side_effect = polish
    _recover_gpu_df_ks(mf, soscf_fallback=True)
    expected = [("SOSCF", 1e-3)]
    if improving_seed == "EDIIS":
        expected.extend(["ADIIS", ("refine", 1e-3)])
    assert events == [*expected, improving_seed, ("refine", 4.25e-6), ("SOSCF", 4.25e-6)]
    assert mf.converged and mf.max_cycle == 21
    mf.to_cpu.return_value.newton.assert_not_called()
    mf.canonicalize.assert_called_once()
    trace = capsys.readouterr().err.splitlines()
    assert f"GPU refinement from CPU {improving_seed}" in trace[-2]
    assert f"GPU SOSCF (CPU {improving_seed})" in trace[-1]


@pytest.mark.parametrize("setting", [None, "0", "true", "1"])
def test_recovery_debug_reports_stationarity_only_when_enabled(gpu_ks_factories, monkeypatch,
                                                              capsys, setting):
    if setting is None:
        monkeypatch.delenv("DEEPHF_SCF_DEBUG", raising=False)
    else:
        monkeypatch.setenv("DEEPHF_SCF_DEBUG", setting)
    mf = gpu_ks_factories[1].return_value.density_fit.return_value
    mf.diis_start_cycle, mf.max_cycle = 2, 21
    mf.conv_tol, mf.conv_tol_grad = 1e-10, 1e-6
    mf.e_tot = -10.
    mf.kernel.side_effect = lambda dm0: setattr(mf, "converged", True)
    mf.energy_tot.side_effect = [-9.875, -10.]
    mf.get_grad.side_effect = [[0.01], [1e-8]]
    sys.modules["cupy"].linalg.norm = np.linalg.norm
    mf.canonicalize.return_value = (np.arange(2), np.eye(2))
    _recover_gpu_df_ks(mf, soscf_fallback=True)
    assert mf.converged and mf.e_tot == -10. and mf.max_cycle == 21
    mf.canonicalize.assert_called_once()
    assert mf.get_grad.call_count == 2
    out, err = capsys.readouterr()
    assert out == ""
    if setting != "1":
        assert err == ""
        return
    rejected, accepted = err.splitlines()
    assert re.fullmatch(r"\[SCF\] GPU current shift=0\.5 damp=0\.5 converged=True e_tot=-10\.0 "
                        r"residual=1\.000e-02 dt=\d+\.\d+s rejected de=1\.250e-01 "
                        r"grad_tol=1\.000e-06", rejected)
    assert "shift=0.2 damp=0.25 converged=True" in accepted
    assert "residual=1.000e-08" in accepted and "rejected" not in accepted


@pytest.mark.parametrize("accepted_stage", ["GPU SOSCF", "ADIIS", "EDIIS", "Fermi 0.01", "Fermi 0.002"])
def test_gpu_soscf_before_bounded_cpu_seed_refinements(gpu_ks_factories, monkeypatch, capsys,
                                                       accepted_stage):
    # Real CPU mixers and fixed-spin smearing; a CPU UKS stands in for the
    # target so its integer occupations and physical verification are observable.
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4; H 1.3 0 0", spin=1, basis="sto-3g", verbose=0)
    cpu = dft.UKS(mol, xc="lda,vwn").density_fit()
    cpu.grids.level, cpu.chkfile = 0, None
    cpu.conv_tol, cpu.conv_tol_grad = 1e-10, 1e-6
    expected_energy = cpu.kernel()
    mf = cpu.copy()
    mf.max_cycle, mf.converged = 31, False
    mf.to_cpu = Mock(return_value=cpu)
    gpu_nr = Mock(converged=(accepted_stage == "GPU SOSCF"),
                  mo_coeff=cpu.mo_coeff if accepted_stage == "GPU SOSCF" else None,
                  mo_occ=cpu.mo_occ, e_tot=expected_energy)
    mf.newton = Mock(return_value=gpu_nr)
    cpu.newton = Mock()
    order = Mock()
    order.attach_mock(gpu_nr.kernel, "gpu_soscf")
    order.attach_mock(mf.to_cpu, "to_cpu")
    mf.canonicalize = Mock(wraps=mf.canonicalize)
    cp = sys.modules["cupy"]
    cp.asnumpy, cp.asarray, cp.linalg.norm = np.asarray, np.asarray, np.linalg.norm
    stages, refinements, annealing = [], [], []
    if accepted_stage == "Fermi 0.002":
        monkeypatch.setenv("DEEPHF_SCF_DEBUG", "1")
    real_kernel = type(cpu).kernel

    def cpu_kernel(solver, dm0):
        energy = real_kernel(solver, dm0=dm0)
        sigma = getattr(solver, "sigma", None)
        label = f"Fermi {sigma}" if sigma else solver.DIIS.__name__
        stages.append((label, sigma, solver.level_shift, solver.damp, solver.max_cycle,
                       getattr(solver, "fix_spin", None), dm0, solver.make_rdm1()))
        return energy

    def target_kernel(dm0):
        if not stages:
            annealing.append((mf.level_shift, mf.max_cycle))
            mf.converged = False  # Exhaust both target DIIS schedules.
            return
        label = stages[-1][0]
        refinements.append((label, dm0, mf.level_shift, mf.damp))
        # PySCF relaxes its final-cycle convergence thresholds. Solve the CPU
        # stand-in to tighter tolerances so we can select the first passing seed.
        with lib.temporary_env(mf, conv_tol=1e-12, conv_tol_grad=1e-8):
            real_kernel(mf, dm0=dm0)
        if label != accepted_stage:
            mf.e_tot += 0.1  # A solver convergence flag cannot bypass verification.

    monkeypatch.setattr(type(cpu), "kernel", cpu_kernel)
    mf.kernel = target_kernel
    _recover_gpu_df_ks(mf, soscf_fallback=True)

    schedule = [(0.5, 60), (0.2, 60), (0.05, 60), (0., 100)]
    assert annealing == schedule * (1 if accepted_stage == "GPU SOSCF" else 2)
    assert gpu_nr.max_cycle == 60
    cpu.newton.assert_not_called()
    assert mf.converged and mf.max_cycle == 31
    mf.canonicalize.assert_called_once()
    if accepted_stage == "GPU SOSCF":
        gpu_nr.kernel.assert_called_once()
        mf.to_cpu.assert_not_called()
        assert not stages and not refinements
        return
    events = [event[0] for event in order.mock_calls]
    assert events[:2] == ["gpu_soscf", "to_cpu"]
    assert all(event == "gpu_soscf" for event in events[2:])
    labels = ["ADIIS", "EDIIS", "Fermi 0.01", "Fermi 0.002"]
    expected = labels[:labels.index(accepted_stage) + 1]
    assert [s[0] for s in stages] == [r[0] for r in refinements] == expected
    for label, dm, shift, damp in refinements:
        assert shift == damp == 0.
        np.testing.assert_array_equal(dm, [s[-1] for s in stages if s[0] == label][-1])
    assert stages[0][2:5] == (0., 0., 50)
    if len(stages) > 1:
        assert stages[1][2:5] == (0., 0., 50)
        np.testing.assert_array_equal(stages[1][-2], stages[0][-1])
    for stage, previous, sigma in zip(stages[2:], stages[1:], (0.01, 0.002)):
        assert stage[1:6] == (sigma, 0., 0., 50, True)
        np.testing.assert_array_equal(stage[-2], previous[-1])
    np.testing.assert_array_equal(mf.mo_occ, mf.mo_occ.round())
    np.testing.assert_array_equal(mf.mo_occ.sum(axis=1), mol.nelec)
    np.testing.assert_allclose(mf.e_tot, expected_energy, atol=1e-9, rtol=0)
    if accepted_stage == "Fermi 0.002":
        lines = [line for line in capsys.readouterr().err.splitlines()
                 if not line.startswith("[SCF] GPU SOSCF (CPU ")]
        assert "GPU SOSCF (current)" in lines[4]
        assert "GPU fresh" in lines[5]
        labels = ("ADIIS", "EDIIS", "Fermi smearing (sigma=0.01)", "Fermi smearing (sigma=0.002)")
        assert len(lines) == 9 + 2 * len(labels)
        for seed, refine, label in zip(lines[9::2], lines[10::2], labels):
            assert seed.startswith(f"[SCF] CPU {label} converged=")
            assert refine.startswith(f"[SCF] GPU refinement from CPU {label} converged=")
            assert "residual=n/a" not in seed and "residual=n/a" not in refine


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
    orbitals_before_recovery = mf.mo_coeff.copy()
    mf.converged = False
    mf.kernel = Mock()  # Exercise the path where every DIIS retry fails.
    gpu_nr = Mock(converged=False, mo_coeff=None)
    mf.newton = Mock(return_value=gpu_nr)
    cpu_nr = cpu.newton()
    cpu_nr.kernel = Mock(wraps=cpu_nr.kernel)
    cpu.newton = Mock(return_value=cpu_nr)
    mf.to_cpu = Mock(return_value=cpu)
    gpu_ks_factories[spin].return_value.density_fit.return_value = mf
    cp = sys.modules["cupy"]
    cp.asnumpy, cp.asarray, cp.linalg.norm = np.asarray, np.asarray, np.linalg.norm

    options = dict(xc=mf.xc, disp=None, auxbasis="weigend", atom_grid=grid)
    if energy_mismatch:
        mf.energy_tot = Mock(return_value=expected_energy + 1e-7)
        with pytest.raises(DeePHFCapabilityError, match="failed unshifted GPU verification"):
            build_gpu_df_ks_reference(mol, **options)
        assert not mf.converged and mf.max_cycle == 150
        assert (gpu_nr.max_cycle, cpu_nr.max_cycle, cpu_nr.ah_max_cycle) == (60, 15, 12)
        return
    result = build_gpu_df_ks_reference(mol, **options)
    assert result is mf and result.converged and result.level_shift == result.damp == 0.
    mf.to_cpu.assert_called_once()
    assert (gpu_nr.max_cycle, cpu_nr.max_cycle, cpu_nr.ah_max_cycle) == (60, 15, 12)
    np.testing.assert_array_equal(gpu_nr.kernel.call_args_list[0].args[0], orbitals_before_recovery)
    coeff, occ = cpu_nr.kernel.call_args.args
    fock = result.get_fock(dm=result.make_rdm1(coeff, occ))
    assert np.linalg.norm(result.get_grad(coeff, occ, fock)) < 1e-5
    np.testing.assert_allclose(result.e_tot, expected_energy, atol=1e-10, rtol=0)
    fock = result.get_fock(dm=result.make_rdm1())
    residual = result.get_grad(result.mo_coeff, result.mo_occ, fock)
    assert np.linalg.norm(residual) <= result.conv_tol_grad
    canonical_fock = result.mo_coeff.swapaxes(-1, -2) @ fock @ result.mo_coeff
    np.testing.assert_allclose(canonical_fock.diagonal(axis1=-2, axis2=-1),
                               result.mo_energy, atol=1e-10, rtol=0)
