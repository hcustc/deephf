"""Solve-local XC caching and opt-in response quadrature for GPU KS gradients."""

from contextlib import nullcontext
from functools import wraps
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from pyscf import gto

from deepks.deephf import gpu_df_ks
from deepks.deephf.gpu_method import GPUDeePHF, GPURKSDeePHF, GPUUKSDeePHF
from deepks.model import SpinCorrNet


class NumInt:
    def __init__(self):
        self.calls = 0

    def cache_xc_kernel(self, mol, grids, xc_code, mo_coeff, mo_occ, spin=0):
        self.calls += 1
        return np.array([0., .1, .5])


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("instance_override", [False, True])
def test_memoize_xc_kernel(fail, instance_override):
    ni = NumInt()
    if instance_override:
        def override(mol, grids, xc, mo_coeff, mo_occ, deriv=0):
            ni.calls += 1
            return object()
        ni.cache_xc_kernel = override

    original = ni.cache_xc_kernel
    reference = SimpleNamespace(_numint=ni)
    grids, other = object(), object()
    xc, selector = ("xc", "deriv") if instance_override else ("xc_code", "spin")
    outcome = pytest.raises(RuntimeError, match="interrupted") if fail else nullcontext()
    with outcome:
        with gpu_df_ks._memoize_xc_kernel(reference):
            first = ni.cache_xc_kernel(None, grids, "pbe", None, None)
            assert ni.cache_xc_kernel(mol=None, grids=grids, mo_coeff=None, mo_occ=None,
                                      **{xc: "pbe", selector: 0}) is first
            assert ni.cache_xc_kernel(None, grids, "pbe", None, None, 1) is not first
            assert ni.cache_xc_kernel(None, other, "pbe", None, None) is not first
            assert ni.cache_xc_kernel(None, grids, "lda", None, None) is not first
            assert ni.calls == 4
            if fail:
                raise RuntimeError("interrupted")

    if instance_override:
        assert vars(ni)["cache_xc_kernel"] is original
    else:
        assert "cache_xc_kernel" not in vars(ni)
        assert ni.cache_xc_kernel == original
    assert ni.cache_xc_kernel(None, grids, "pbe", None, None) is not first


def test_zvector_reuses_kernel_through_final_contraction(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", np)
    coeff, occ = np.eye(3), np.array([2, 0, 0])
    mol = SimpleNamespace(natm=1)
    ref = SimpleNamespace(mol=mol, mo_coeff=coeff, mo_occ=occ, mo_energy=np.arange(3.))
    ni, grids = NumInt(), object()

    def response(x):
        return x * ni.cache_xc_kernel(mol, grids, "pbe", coeff, occ)

    vind = Mock(side_effect=response)
    h1 = np.arange(9.).reshape(1, 3, 3, 1)
    hessian = SimpleNamespace(base=SimpleNamespace(_numint=ni), make_h1=lambda *_: h1,
                              gen_vind=lambda *_: vind)

    def solve():
        return gpu_df_ks.solve_gpu_zvector_response(
            ref, np.ones((3, 3)), {}, restricted=True, prepare_hessian=lambda: hessian,
            overlap_derivative=lambda *_: np.zeros_like(h1),
        )

    gradient, matvecs = solve()
    assert matvecs > 1 and vind.call_count == matvecs + 1
    assert ni.calls == 1
    monkeypatch.setattr(gpu_df_ks, "_memoize_xc_kernel", nullcontext)
    uncached, steps = solve()
    assert steps == matvecs and ni.calls == 1 + steps + 1
    np.testing.assert_array_equal(gradient, uncached)


@pytest.mark.parametrize("name", ["cphf_grid", "response_grid"])
def test_grid_validation(name):
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.response_options = {}
    method.reference = SimpleNamespace(mol=None)
    for family in ("rks", "uks", "rhf", "uhf"):
        method.reference_family = family
        method.nuc_grad_method(backend="zvector", **{name: None})
        if family in ("rhf", "uhf"):
            with pytest.raises(ValueError, match=f"{name}.*RKS or UKS"):
                method.nuc_grad_method(backend="zvector", **{name: 1})
            continue
        for spec in (0, 1, 9, (50, 194)):
            method.nuc_grad_method(backend="zvector", **{name: spec})
        for spec in (True, False, -1, 10, 1., "1", [50, 194], (), (1,), (1, 2, 3),
                     (0, 2), (2, -1), (True, 1), (3, False), (1, 2.5)):
            with pytest.raises(ValueError, match=name):
                method.nuc_grad_method(backend="zvector", **{name: spec})


@pytest.mark.parametrize(("options", "make_grid", "cphf_grid"), [
    ({}, None, None),
    ({"cphf_grid": 0}, None, 0),
    ({"response_grid": 1}, 1, 1),
    ({"response_grid": (50, 194), "cphf_grid": (50, 194)}, (50, 194), (50, 194)),
    ({"response_grid": 1, "cphf_grid": (50, 194)}, 1, (50, 194)),
    ({"response_grid": 1, "cphf_grid": None}, 1, None),
])
def test_response_grid_routing(monkeypatch, options, make_grid, cphf_grid):
    primary = SimpleNamespace(level=4, alignment=128, coords=object())
    original_cphf = object()
    ref = SimpleNamespace(grids=primary, cphf_grids=original_cphf, mol=object())
    ref.Hessian = lambda: SimpleNamespace(base=ref)
    method = GPUUKSDeePHF.__new__(GPUUKSDeePHF)
    method.reference, method._operation_counts = ref, {}

    built = []
    default_prune = object()

    class Grids:
        prune = default_prune

        def __init__(self, mol):
            assert mol is ref.mol

        def build(self, *, with_non0tab, sort_grids):
            assert with_non0tab is False and sort_grids is True
            assert self.alignment == 128 and self.prune is default_prune
            built.append(self)

    monkeypatch.setitem(sys.modules, "gpu4pyscf.dft.gen_grid", SimpleNamespace(Grids=Grids))

    def check_driver(*args, prepare_hessian, **kwargs):
        driver = prepare_hessian()
        assert driver.base is not ref
        assert driver.base.grids.coords is primary.coords
        if make_grid is None:
            assert driver.grids is driver.base.grids
        if cphf_grid is None:
            assert driver.base.cphf_grids is None
        for grid, spec in ((driver.grids, make_grid), (driver.base.cphf_grids, cphf_grid)):
            if spec is not None:
                assert grid in built
                assert (grid.atom_grid if isinstance(spec, tuple) else grid.level) == spec
        assert len(built) == len({make_grid, cphf_grid} - {None})
        if make_grid is not None and make_grid == cphf_grid:
            assert driver.grids is driver.base.cphf_grids
        return None, 0

    monkeypatch.setattr("deepks.deephf.gpu_method.solve_gpu_zvector_response", check_driver)
    method._zvector_response_gradient(None, options)
    assert ref.grids is primary and primary.level == 4 and ref.cphf_grids is original_cphf


def test_gradient_cache_tracks_effective_grid_and_tolerance(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", np)
    method = GPUUKSDeePHF.__new__(GPUUKSDeePHF)
    method.reference = SimpleNamespace(mol=SimpleNamespace(natm=1))
    method.response_options = {}
    method._gradient = None
    method._cache_token = object()
    method._evaluate_model = Mock()
    method._is_spin_model = True
    method._spin_potential = method._spin_explicit = np.zeros((1, 3))
    method._native_gradient_driver = Mock(return_value=SimpleNamespace(kernel=lambda: np.zeros((1, 3))))
    method._zvector_response_gradient = Mock(side_effect=[np.full((1, 3), i) for i in range(5)])
    for i, options in enumerate(({}, {"response_grid": 1}, {"cphf_grid": (50, 194)},
                                 {"cphf_grid": (50, 194), "cphf_tolerance": 1e-6}, {})):
        for _ in range(2):
            np.testing.assert_array_equal(method.gradient(backend="zvector", **options), i)
        assert method._zvector_response_gradient.call_count == i + 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_oh_df_uks_gradient(monkeypatch):
    pytest.importorskip("gpu4pyscf")
    mol = gto.M(atom="O 0 0 0; H 0.97 0 0", basis="def2-svp", spin=1, verbose=0)
    mf = gpu_df_ks.build_gpu_df_ks_reference(mol, xc="wb97x", disp="d3bj")
    torch.manual_seed(23)
    method = GPUUKSDeePHF(mf, SpinCorrNet([[0, [0.6, 1.0]]], (5,)).double())
    with monkeypatch.context() as uncached_scope:
        uncached_scope.setattr(gpu_df_ks, "_memoize_xc_kernel", nullcontext)
        uncached = method.gradient(backend="zvector", direct_h1=False)
    direct = method.gradient(backend="direct")
    original = mf._numint.cache_xc_kernel
    calls = 0

    @wraps(original)
    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(mf._numint, "cache_xc_kernel", counted)
    exact = method.gradient(backend="zvector", direct_h1=False)
    assert calls == 1 and method.operation_counts["gpu_zvector_matvecs"] > 1
    np.testing.assert_allclose(exact, uncached, rtol=0, atol=1e-13)
    assert np.max(np.abs(exact - direct)) < 1e-7

    # Exercise the two public scanner option routes on the same SCF solution.
    for source, option in (("backend", "cphf_grid"), ("adjoint", "response_grid")):
        controls = {option: 1, "cphf_tolerance": 1e-6}
        driver = method.nuc_grad_method(backend="zvector")
        if source == "adjoint":
            method.adjoint_options = controls
            scanner = driver.as_scanner()
        else:
            scanner = driver.as_scanner(backend_options=controls)
        calls = 0
        _, coarse = scanner(mol)
        assert calls == 1
        assert method._gradient_options == ("zvector", tuple(sorted(controls.items())))
        assert mf.cphf_grids is None
        assert np.max(np.abs(coarse - exact)) < 1e-3


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("driver, atom, spin", [
    (GPURKSDeePHF, "O 0 0 0; H 0.96 0 0; H -0.24 0.93 0", 0),
    (GPUUKSDeePHF, "O 0 0 0; H 0.97 0 0", 1),
])
def test_df_ks_direct_h1_accuracy_and_timing(driver, atom, spin, record_property):
    """Time warmed, alternating gradients so neither path hits the result cache."""
    pytest.importorskip("gpu4pyscf")
    import cupy

    mol = gto.M(atom=atom, basis="def2-svp", spin=spin, verbose=0)
    reference = gpu_df_ks.build_gpu_df_ks_reference(mol, xc="wb97x", disp="d3bj")
    torch.manual_seed(23)
    method = driver(reference, SpinCorrNet([[0, [0.6, 1.0]]], (5,)).double())
    timings = {False: [], True: []}
    max_error = 0.0
    for trial in range(4):
        gradients = {}
        for direct_h1 in (False, True):
            cupy.cuda.runtime.deviceSynchronize()
            start = perf_counter()
            gradients[direct_h1] = method.gradient(backend="zvector", direct_h1=direct_h1)
            cupy.cuda.runtime.deviceSynchronize()
            if trial:
                timings[direct_h1].append(perf_counter() - start)
        error = np.max(np.abs(gradients[True] - gradients[False]))
        assert error < 1e-6, f"max gradient difference: {error:.3e} Eh/Bohr"
        max_error = max(max_error, float(error))
    legacy, direct = (np.median(timings[flag]) for flag in (False, True))
    record_property("max_error_eh_per_bohr", max_error)
    record_property("make_h1_seconds", float(legacy))
    record_property("direct_h1_seconds", float(direct))
    print(f"{driver.__name__}: make_h1={legacy:.4f}s direct_h1={direct:.4f}s "
          f"speedup={legacy / direct:.2f}x max_error={max_error:.3e} Eh/Bohr")
