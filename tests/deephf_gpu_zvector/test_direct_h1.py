"""CPU checks of fixed-density nuclear contractions and GPU solver routing."""

from contextlib import contextmanager
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pyscf.lib import tag_array

from deepks.deephf import gpu_df_ks
from deepks.deephf.capabilities import DeePHFCapabilityError
from deepks.deephf.gpu_method import GPUDeePHF, _validate_response_options


@pytest.mark.parametrize("value", [None, 0, 1, 1.0, "auto", "false", np.bool_(True)])
def test_direct_h1_requires_bool(value):
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.response_options = {}
    options = {"direct_h1": value}
    with pytest.raises(ValueError, match="direct_h1.*bool"):
        _validate_response_options(options)
    with pytest.raises(ValueError, match="direct_h1.*bool"):
        method._gradient_solver_options("zvector", options)
    method.adjoint_options = options
    with pytest.raises(ValueError, match="direct_h1.*bool"):
        method._gradient_solver_options("zvector", {})


def test_direct_h1_option_precedence():
    method = GPUDeePHF.__new__(GPUDeePHF)
    method.response_options = _validate_response_options({"direct_h1": False})
    method.adjoint_options = {"direct_h1": True}
    assert method._gradient_solver_options("zvector", {}) == {"direct_h1": True}
    assert method._gradient_solver_options("zvector", {"direct_h1": False}) == method.response_options


@pytest.mark.parametrize("fitting", [None, True, Mock()])
def test_direct_h1_unsupported_driver(monkeypatch, fitting):
    monkeypatch.setitem(sys.modules, "cupy", np)
    reference = SimpleNamespace(mol=SimpleNamespace(natm=1), mo_coeff=np.eye(2),
                                mo_occ=np.array([2, 0]), mo_energy=np.arange(2.))
    h1 = np.ones((1, 3, 2, 1))
    hessian = SimpleNamespace(base=SimpleNamespace(with_df=fitting),
                              gen_vind=Mock(return_value=np.zeros_like), make_h1=Mock(return_value=h1))
    reference.with_df = fitting

    def solve(options):
        return gpu_df_ks.solve_gpu_zvector_response(
            reference, np.ones((2, 2)), options, restricted=True,
            prepare_hessian=lambda: hessian, overlap_derivative=lambda *_: np.zeros_like(h1),
        )[0]

    with pytest.raises(DeePHFCapabilityError, match="direct_h1=True.*DF"):
        solve({"direct_h1": True})
    hessian.gen_vind.assert_not_called()
    np.testing.assert_allclose(solve({}), -4., atol=1e-14, rtol=0)
    hessian.make_h1.assert_called_once_with(reference.mo_coeff, reference.mo_occ)


@pytest.mark.parametrize("restricted", [True, False])
def test_zero_density_skips_gradient_kernels(monkeypatch, restricted):
    monkeypatch.setitem(sys.modules, "cupy", np)
    reference = SimpleNamespace(mol=SimpleNamespace(natm=3), nuc_grad_method=Mock())
    spins = 1 if restricted else 2
    result = gpu_df_ks._direct_h1_zvector_contraction(
        reference, None, [np.eye(2)] * spins, [[0]] * spins, [[1]] * spins,
        [np.zeros((1, 1))] * spins, restricted=restricted,
    )
    np.testing.assert_array_equal(result, np.zeros((3, 3)))
    reference.nuc_grad_method.assert_not_called()


class _Molecule:
    natm = 2
    omega = 0

    @contextmanager
    def with_range_coulomb(self, omega):
        previous, self.omega = self.omega, omega
        try:
            yield self
        finally:
            self.omega = previous


def _install_kernels(monkeypatch, restricted, hcore, jk, xc, builds):
    """Emulate the GPU4PySCF gradient API without requiring CUDA or CuPy."""
    def build_opt(mol, auxmol):
        assert mol.omega == auxmol.omega
        opt = SimpleNamespace(omega=mol.omega)
        builds.append(opt)
        return SimpleNamespace(build=lambda: opt)

    jk_module = SimpleNamespace(_jk_energy_per_atom=jk)
    grad = SimpleNamespace(rhf=SimpleNamespace(_hcore_energy=hcore),
                           rks=xc if restricted else None, uks=None if restricted else xc)
    modules = {
        "cupy": np,
        "gpu4pyscf.grad": grad,
        "gpu4pyscf.df.grad": SimpleNamespace(rhf=jk_module if restricted else None,
                                           uhf=None if restricted else jk_module),
        "gpu4pyscf.lib.cupy_helper": SimpleNamespace(tag_array=tag_array),
        "gpu4pyscf.df.int3c2e_bdiv": SimpleNamespace(Int3c2eOpt=build_opt),
        "gpu4pyscf.gto.mole": SimpleNamespace(SortedMole=SimpleNamespace(
            from_mol=lambda mol, *, decontract: mol)),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize("restricted", [True, False], ids=["restricted", "unrestricted"])
@pytest.mark.parametrize("kind", ["hf", "ks", "ks_nlc", "fixed_grid"])
def test_direct_h1_matches_explicit_fock_derivatives(monkeypatch, restricted, kind):
    """Compare analytic AO derivatives projected to MO space with polarized gradients.

    Each coordinate has a different symmetric probe. Coulomb couples both
    densities, exchange is spin diagonal, and XC includes a nonlinear grid term.
    The orbitals are rectangular, with unequal alpha/beta occupation counts.
    """
    rng = np.random.default_rng(371)
    weight = 2 if restricted else 1
    spins = 1 if restricted else 2
    mol = _Molecule()
    mol.spin = 0 if restricted else 1
    fitting = type("DF", (), {"__module__": "gpu4pyscf.df.df"})()
    fitting.mol, fitting.auxmol, fitting.reset = mol, _Molecule(), Mock()
    coeffs = np.linalg.qr(rng.normal(size=(spins, 5, 4)))[0]
    occs = np.array([[1, 0, 1, 0], [0, 1, 0, 0]])[:spins] * weight
    energies = np.where(occs, -1., 1.) + np.arange(4) * 0.1
    potentials = rng.normal(size=(spins, 5, 5))
    potentials += potentials.swapaxes(-1, -2)

    def pack(blocks):
        return blocks[0] if restricted else blocks

    reference = SimpleNamespace(mol=mol, with_df=fitting, mo_coeff=pack(coeffs),
                                mo_occ=pack(occs), mo_energy=pack(energies))
    reference.nuc_grad_method = lambda: SimpleNamespace(base=reference, mol=mol)
    grid_response = kind != "fixed_grid"
    has_nlc = kind == "ks_nlc"
    hessian = SimpleNamespace(base=reference, gen_vind=lambda *_: np.zeros_like,
                              grids=SimpleNamespace(coords=object()), grid_response=grid_response)
    if kind != "hf":
        reference.xc, reference.grids = "rsh", object()
        reference.do_nlc = lambda: has_nlc
        reference._numint = SimpleNamespace(
            rsh_and_hybrid_coeff=lambda xc, spin: (0.3, 1., 0.2),
            libxc=SimpleNamespace(is_hybrid_xc=lambda xc: True),
        )

    probes = rng.normal(scale=0.1, size=(4, mol.natm, 3, 5, 5))
    core, short, long, local = probes + probes.swapaxes(-1, -2)
    dm0 = (coeffs * occs[:, None, :]) @ coeffs.swapaxes(-1, -2)

    def project(probe, density):
        return np.einsum("bxij,sij->sbx", probe, density.reshape(spins, 5, 5))

    def hcore(gradient, density, energy_weighted):
        np.testing.assert_array_equal(energy_weighted, np.zeros((5, 5)))
        return np.einsum("bxij,ij->bx", core, density)

    builds, evaluations = [], []

    def jk(opt, density, *, j_factor, k_factor, hermi, auxbasis_response):
        assert hermi == 1 and auxbasis_response and opt is builds[-1]
        np.testing.assert_allclose(density.factor_l @ density.factor_r.swapaxes(-1, -2),
                                   density, rtol=0, atol=2e-15)
        np.testing.assert_allclose(np.linalg.norm(density - pack(dm0)), np.linalg.norm(dm0),
                                   rtol=1e-14, atol=0)
        evaluations.append(opt.omega)
        values = project(long if opt.omega else short, density)
        return 0.5 * (j_factor * values.sum(0)**2 - k_factor / weight * (values**2).sum(0))

    def exc(ni, molecule, grids, xc, density):
        assert grids is hessian.grids and molecule is mol
        np.testing.assert_allclose(np.linalg.norm(density - pack(dm0)), 1e-5 * np.linalg.norm(dm0),
                                   rtol=1e-10, atol=0)
        if not grid_response:
            density = (density.mo_coeff * density.mo_occ[..., None, :]) @ density.mo_coeff.swapaxes(-1, -2)
        values = project(local, density)
        return np.sin(values.sum(0)), (values**3).sum(0) / 6

    def nlc(gradient, molecule, density):
        assert gradient.grid_response and gradient.grids is hessian.grids
        values = project(local, density).sum(0)
        return np.cos(values) / 2, values**2

    xc = SimpleNamespace(**{"get_exc_full_response" if grid_response else "get_exc": exc})
    if has_nlc:
        xc._get_denlc = nlc
    _install_kernels(monkeypatch, restricted, hcore, jk, xc, builds)

    values = project(short, dm0)
    hybrid = 1. if kind == "hf" else 0.2
    fock = core + (values.sum(0) - hybrid / weight * values)[..., None, None] * short
    if kind != "hf":
        fock -= 0.8 / weight * project(long, dm0)[..., None, None] * long
        values = project(local, dm0)
        slope = values**2
        if grid_response:
            slope += np.cos(values.sum(0))
        if has_nlc:
            slope += 2 * values.sum(0) - np.sin(values.sum(0))
        fock += slope[..., None, None] * local
    h1 = tuple(np.einsum("mp,bxmn,ni->bxpi", coeff, derivative, coeff[:, occ > 0])
               for coeff, occ, derivative in zip(coeffs, occs, fock))
    overlap = tuple(rng.normal(size=block.shape) for block in h1)
    hessian.make_h1 = Mock(return_value=pack(h1))

    def overlap_derivative(coeff, occ, shapes):
        assert shapes == pack(tuple(block.shape for block in h1))
        return pack(overlap)

    def solve(options):
        return gpu_df_ks.solve_gpu_zvector_response(
            reference, pack(potentials), options, restricted=restricted,
            prepare_hessian=lambda: hessian, overlap_derivative=overlap_derivative,
        )[0]

    legacy = solve({"direct_h1": False})
    hessian.make_h1.assert_called_once_with(reference.mo_coeff, reference.mo_occ)
    assert not builds
    hessian.make_h1 = Mock(side_effect=AssertionError("direct path materialized H1"))
    for options in ({"direct_h1": True}, {}):
        builds.clear()
        evaluations.clear()
        direct = solve(options)
        np.testing.assert_allclose(direct, legacy, rtol=0, atol=2e-13 if kind == "hf" else 2e-9)
        assert [opt.omega for opt in builds] == ([0] if kind == "hf" else [0, 0.3])
        assert evaluations == ([0, 0] if kind == "hf" else [0, 0, 0.3, 0.3])
    hessian.make_h1.assert_not_called()
    fitting.reset.assert_not_called()
