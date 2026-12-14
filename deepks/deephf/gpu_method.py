"""GPU-native perturbative DeePHF energy and analytic-gradient methods."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy, deepcopy
import hashlib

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
from deepks.utils import load_basis

from .capabilities import (
    DeePHFCapabilityError,
    model_state_fingerprint,
    validate_force_model,
    validate_model,
    validate_model_output,
)
from .contracts import update_digest
from .driver import validate_atom_indices
from .gpu_df_ks import (
    _accept_stationary_gpu_ks as _accept_stationary_gpu_ks,
    _gpu_hamiltonian_settings as _gpu_hamiltonian_settings,
    _gpu_preconditioned_gmres as _gpu_preconditioned_gmres,
    _gpu_settings_fingerprint as _gpu_settings_fingerprint,
    _qualified_name,
    _recover_gpu_df_ks as _recover_gpu_df_ks,
    _solver_controls,
    _validate_direct_h1,
    _validate_response_occupations,
    build_gpu_df_ks_reference,
    solve_gpu_zvector_response,
)
from .pyscf_rhf_reference import _molecule_static_fingerprint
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
        "direct_h1",
    )
)
_ZVECTOR_RESPONSE_OPTIONS = frozenset(
    ("cphf_tolerance", "residual_tolerance", "max_cycle", "level_shift",
     "cphf_grid", "response_grid", "direct_h1")
)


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
    """Require converged orbitals with the native integer occupation layout."""
    if getattr(reference, "only_dfj", False):
        raise DeePHFCapabilityError("GPU DeePHF requires fitting both Coulomb and exchange")
    if not bool(getattr(reference, "converged", False)):
        raise DeePHFCapabilityError("the GPU4PySCF reference must be converged")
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
    _validate_direct_h1(options)
    return options


def _validate_response_grid_option(value, name, *, family):
    if value is None:
        return
    if family not in DFT_FAMILIES:
        raise ValueError(f"{name} requires an RKS or UKS reference")
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 9:
        return
    if isinstance(value, tuple) and len(value) == 2 and all(
        isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in value
    ):
        return
    raise ValueError(
        f"{name} must be None, an integer level from 0 to 9, "
        "or a tuple (n_rad, n_ang) of positive integers"
    )


def _build_response_grid(mol, spec):
    """Build an aligned GPU response quadrature with the backend's default pruning."""
    from gpu4pyscf.dft.gen_grid import Grids

    grids = Grids(mol)
    grids.alignment = 128
    if isinstance(spec, tuple):
        grids.atom_grid = spec
    else:
        grids.level = spec
    grids.build(with_non0tab=False, sort_grids=True)
    return grids


def _finite_real_scalar(value, name: str) -> float:
    value = as_numpy(value)
    if value.shape != () or value.dtype.kind not in "iuf":
        raise DeePHFCapabilityError(f"{name} must be a real scalar")
    result = float(value)
    if not np.isfinite(result):
        raise DeePHFCapabilityError(f"{name} must be finite")
    return result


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
        self.reference = reference
        self._validate_reference()
        self.device = require_cuda_device(device)
        if isinstance(model, str):
            model = CorrNet.load(model, strict=True).double()
        if isinstance(model, torch.nn.Module):
            model = model.to(self.device).eval()
        self.model = model
        self._is_spin_model = isinstance(self.model, SpinEnergyModel)
        if projector_basis is None:
            projector_basis = (
                self.model.projector_basis
                if self._is_spin_model
                else getattr(model, "_pbas", None)
            )
        self._projector_basis = deepcopy(load_basis(projector_basis))
        if self._is_spin_model and self.model.relative_cutoff_angstrom is not None:
            raise DeePHFCapabilityError(
                "relative-spin checkpoints support energy-only inference"
            )
        self._descriptor = None
        self._descriptor_token = None
        self.response_options = _validate_response_options(response_options)
        self.adjoint_options = {} if adjoint_options is None else dict(adjoint_options)
        self.converged = True
        self._operation_counts = {}
        self._refresh_descriptor()

    def _validate_reference(self) -> None:
        family = gpu_reference_family(self.reference)
        if family != self.reference_family and not getattr(self.reference, "only_dfj", False):
            raise DeePHFCapabilityError(
                f"{type(self).__name__} requires an exact GPU4PySCF "
                f"{self.reference_family.upper()} reference"
            )
        _validate_gpu_reference_contract(self.reference, family)

    def _descriptor_state_token(self) -> tuple[str, str | torch.device]:
        device = "cpu" if self._is_spin_model else self.device
        digest = hashlib.sha256()
        update_digest(digest, (
            _molecule_static_fingerprint(self.mol), self.mol.atom_coords(unit="Bohr"),
            self._projector_basis, str(device),
        ))
        return digest.hexdigest(), device

    def _refresh_descriptor(self) -> str:
        """Keep projection and derivative integrals bound to the current molecule."""
        token, device = self._descriptor_state_token()
        if token != self._descriptor_token or self._descriptor.mol is not self.mol:
            self._clear_cached_results()
            descriptor = AtomicDensityDescriptor(self.mol, self._projector_basis, device=device)
            if not self._is_spin_model:
                validate_model(self.model, descriptor.projector_basis, descriptor.n_features)
            self._descriptor, self._descriptor_token = descriptor, token
        return token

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
        self._validate_reference()
        self._refresh_descriptor()
        return self._descriptor.n_descriptor_atoms

    @property
    def n_descriptor_features(self) -> int:
        self._validate_reference()
        self._refresh_descriptor()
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

    def _state_cache_token(self, descriptor_token=None) -> str:
        from .workflow import _reference_state_fingerprint

        if descriptor_token is None:
            descriptor_token, _ = self._descriptor_state_token()
        digest = hashlib.sha256()
        update_digest(digest, (
            _reference_state_fingerprint(self.reference),
            descriptor_token,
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
            self._validate_reference()
            token = self._state_cache_token(self._refresh_descriptor())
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

    def _prepare_hessian_driver(self, *, make_h1_grid=None, cphf_grid=None):
        """Use the primary quadrature unless a response step has its own grid."""
        hessian = self.reference.Hessian()
        if getattr(self.reference, "with_df", None) is not None:
            hessian.auxbasis_response = 1
        if self.reference_family not in DFT_FAMILIES:
            return hessian

        hessian.grid_response = True
        # GPU4PySCF's gen_vind reads the grids from Hessian.base. Shallow-clone
        # via __dict__ because SCF.__getstate__ drops _numint, _eri, and caches.
        ref = self.reference
        if hasattr(ref, "__dict__"):
            base = type(ref).__new__(type(ref))
            base.__dict__.update(ref.__dict__)
        else:
            base = copy(ref)
        hessian.base = base
        base.cphf_grids = None

        grids = getattr(ref, "grids", None)
        if grids is not None:
            aligned_grids = copy(grids)
            alignment = int(getattr(aligned_grids, "alignment", 128))
            if alignment <= 1 or alignment % 128:
                aligned_grids.alignment = 128
                aligned_grids.coords = aligned_grids.weights = None
                if hasattr(aligned_grids, "non0tab"):
                    aligned_grids.non0tab = None
            base.grids = hessian.grids = aligned_grids

        if make_h1_grid is not None:
            hessian.grids = _build_response_grid(self.mol, make_h1_grid)
        if cphf_grid is not None:
            base.cphf_grids = (
                hessian.grids if cphf_grid == make_h1_grid
                else _build_response_grid(self.mol, cphf_grid)
            )
        return hessian

    def _density_response(self, options, *, return_spin_components: bool = False):
        tolerance, max_cycle, level_shift = _solver_controls(self.reference, options)
        coefficient = self.reference.mo_coeff
        occupation = self.reference.mo_occ
        restricted = self.reference_family in RESTRICTED_FAMILIES
        _validate_response_occupations(occupation, restricted=restricted)
        import cupy

        hessian = self._prepare_hessian_driver()
        h1mo = hessian.make_h1(coefficient, occupation)
        vind = hessian.gen_vind(coefficient, occupation)
        if restricted:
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
        """Evaluate one merged orbital-relaxation gradient and record its cost."""
        restricted = self.reference_family in RESTRICTED_FAMILIES
        overlap_derivative = (
            self._overlap_mo_derivative_restricted if restricted
            else self._overlap_mo_derivative_unrestricted
        )
        make_h1_grid = options.get("response_grid")
        cphf_grid = options.get("cphf_grid", make_h1_grid)
        grad_resp, matvecs = solve_gpu_zvector_response(
            self.reference,
            potentials_cp,
            options,
            restricted=restricted,
            prepare_hessian=lambda: self._prepare_hessian_driver(
                make_h1_grid=make_h1_grid, cphf_grid=cphf_grid
            ),
            overlap_derivative=overlap_derivative,
        )
        self._operation_counts["gpu_zvector_solves"] = 1
        self._operation_counts["gpu_zvector_matvecs"] = matvecs
        return grad_resp

    def _analytic_gradient(
        self, atom_indices=None, response_options=None, *, backend="direct"
    ) -> np.ndarray:
        effective_options = self._gradient_solver_options(backend, response_options)
        self._evaluate_model()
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

    def _gradient_solver_options(self, backend, overrides) -> dict:
        options = {**self.response_options, **(overrides or {})}
        if backend == "direct":
            return _validate_response_options(options)
        adjoint_options = getattr(self, "adjoint_options", {})
        for source, controls in (("response", options), ("adjoint", adjoint_options)):
            _validate_direct_h1(controls)
            unknown = sorted(set(controls) - _ZVECTOR_RESPONSE_OPTIONS)
            if unknown:
                raise ValueError(f"unsupported GPU zvector {source} options: {', '.join(unknown)}")
        # Keep supported response settings as defaults for existing GPU callers.
        effective = {**self.response_options, **adjoint_options, **(overrides or {})}
        for name in ("cphf_grid", "response_grid"):
            _validate_response_grid_option(effective.get(name), name, family=self.reference_family)
        return effective

    def nuc_grad_method(
        self,
        *,
        backend="direct",
        retain_details=False,
        **backend_options,
    ):
        """Build an analytic gradient driver.

        Z-vector gradients contract H1 directly for GPU4PySCF DF references,
        using a central density difference for XC and NLC. Set direct_h1=False
        to use make_h1, or True to require the DF contraction.
        For KS Z-vector gradients, response_grid selects the quadrature for
        H1 and vind. An explicit cphf_grid overrides it for vind alone.
        Each accepts a grid level (0–9), a (radial, angular) point-count tuple,
        or None for the primary SCF grid.
        """
        if backend not in ("direct", "zvector"):
            raise DeePHFCapabilityError(
                "GPU-native DeePHF supports 'direct' and 'zvector' analytic-gradient backends"
            )
        self._gradient_solver_options(backend, backend_options)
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

    def as_scanner(self, *, backend_options=None, **scanner_options):
        from .gpu_scanner import GPUDeePHFGradientScanner

        return GPUDeePHFGradientScanner.from_method(
            self.base,
            backend=self.backend,
            backend_options={**self.response_options, **(backend_options or {})},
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
