import logging
from typing import Optional

import numpy as np
import scipy as sp
from pyscf import gto

from pythc.decomp.cholesky import AccelRPCholesky
from pythc.decomp.cholesky import Cholesky
from pythc.decomp.cholesky import SymMetric, AsymMetric
from pythc.grid import GridProvider, BeckeGrid
from pythc.thc.checkpoints import GRID_BUILD, BASIS_FUNCTION_EVAL, GRID_PRUNING, FITTING_MATRIX, METRIC_INVERSION
from pythc.thc.ls_thc_funcs import build_auxmol, build_aux_coulomb_inv, eval_basefuncs, contract_codensity_df_eri
from pythc.thc.mode import _mode_blocks, Mode, validate_mode, mode_metric
from pythc.thc.thc_base import THC_ERI, THC
from pythc.thc.thc_base import THC_ERI_Unrestricted
from pythc._tracking import observe

logger = logging.getLogger()


def _symmetric_df_factor(mode: Mode, X: np.ndarray, mo_coeff: np.ndarray, n_occ: int) -> np.ndarray:
    """Return the AO-space fitting factor for modes with identical left/right blocks."""
    if mode == "ov":
        raise ValueError("'ov' requires distinct occupied and virtual factors")
    left, _ = _mode_blocks(mode, X.shape[1], n_occ)
    return X[:, left] @ mo_coeff[:, left].T


def _contract_codensity_df_eri(mode: Mode, X, mo_coeff, mol, auxmol, j2c_inv, n_occ, n_vir):
    """Contract the mode-selected pair density with the DF three-center integrals."""
    if mode in ("ao", "ov"):
        return contract_codensity_df_eri(mode, X, mo_coeff, mol, auxmol, j2c_inv, n_occ, n_vir)

    # oo/vv/mo use the same AO-space factor on both sides, so delegate to the
    # AO contraction after transforming the selected MO block back to AO space.
    factor = _symmetric_df_factor(mode, X, mo_coeff, n_occ)
    return contract_codensity_df_eri("ao", factor, mo_coeff, mol, auxmol, j2c_inv, n_occ, n_vir)


class LS_RI_Cholesky(THC):
    """
    Implements Least-Squares Fitted Tensor Hypercontraction (THC) with Cholesky Decomposition
    following Matthews (2020 - DOI: 10.1021/acs.jctc.9b01205).

    This class extends THC applying a pivoted Cholesky decomposition
    to the metric matrix. This identifies a linear dependency threshold and prunes
    the grid, effectively reducing the number of grid points and the dimensionality
    of the fitting matrices to improve computational efficiency and numerical stability.
    """

    def __init__(self,
                 mol: gto.Mole,
                 auxbasis: Optional[str] = None,
                 grid: Optional[GridProvider] = None,
                 mo_coeff: Optional[np.ndarray] = None,
                 cholesky_decomp: Optional[Cholesky] = None,
                 cholesky_threshold: float = 1e-5,
                 seed: Optional[int] = None):

        super().__init__()
        self.mol = mol
        self.N = mol.nao_nr()

        self.auxbasis = auxbasis if auxbasis is not None else f'{self.mol.basis}-ri'
        self.cholesky_decomp = cholesky_decomp if cholesky_decomp is not None else AccelRPCholesky(seed=seed)
        self.cholesky_threshold = cholesky_threshold
        self.grid = grid if grid is not None else BeckeGrid(mol)
        self.mo_coeff = mo_coeff if mo_coeff is not None and len(mo_coeff) > 0 else np.eye(mol.nao_nr())

    def build(self, mode: Mode = "ao") -> THC_ERI:
        """
        Builds a spin-restricted Tensor Hypercontraction (THC) representation with grid pruning.

        Workflow summary:
        1. Generate grid points and integration weights.
        2. Evaluate basis functions to construct the collocation matrix (X).
        3. Form an implicit representation of the metric matrix (A) and perform
           pivoted Cholesky decomposition to obtain the lower triangular factor (L)
           and pivot indices.
        4. Prune the location matrix (X) using the selected pivots.
        5. Construct the fitting matrix (E) using the pruned collocation matrix.
        6. Solve for the Coulomb kernel matrix (Z) efficiently using triangular solvers.

        Supported modes are ``ao``, ``ov``, ``oo``, ``vv``, and ``mo``.

        Returns:
            THC_ERI: Dataclass containing the number of electrons, pruned X, and Z.

        Raises:
            ValueError: If the fitting mode is unknown or selects an empty pair space.
        """

        validate_mode(mode)
        grid, weigths = self.grid.build()
        observe.checkpoint(GRID_BUILD)

        logger.info("building LS-RI-Cholesky THC: mode=%s, grid=%d, nao=%d", mode, len(grid), self.N)

        R = eval_basefuncs(self.mol, grid)  # (grid, N)
        logger.info("evaluated basis functions on grid: R=%s", R.shape)

        X = (np.sqrt(np.sqrt(weigths))[:, np.newaxis] * R)
        if mode != 'ao':
            X = X @ self.mo_coeff

        observe.checkpoint(BASIS_FUNCTION_EVAL)
        logger.info("pruning grid: threshold=%.1e", self.cholesky_threshold)

        n_occ = self.mol.nelectron // 2
        n_virt = self.N - n_occ

        A = mode_metric(mode, X, n_occ)
        if A is None:
            raise ValueError(f"fitting mode {mode!r} selects an empty pair space")

        n_grid = X.shape[0]
        L, piv, num_rank = self.cholesky_decomp.decompose(A, n_grid, self.cholesky_threshold)
        piv = piv[:num_rank]
        L = L[:, piv]

        X_pruned = X[piv, :]

        observe.checkpoint(GRID_PRUNING)
        logger.info("pruned grid: %d -> %d points", n_grid, num_rank)

        auxmol = build_auxmol(self.mol, self.auxbasis)
        j2c_inv = build_aux_coulomb_inv(auxmol)
        logger.info("building fitting matrix: n_aux=%d, X=%s", auxmol.nao_nr(), X_pruned.shape)

        Y = _contract_codensity_df_eri(mode, X_pruned, self.mo_coeff, self.mol, auxmol, j2c_inv, n_occ, n_virt)
        observe.checkpoint(FITTING_MATRIX)

        D = self.build_coulomb_matrix_sep(L, Y)
        observe.checkpoint(METRIC_INVERSION)
        logger.info("solved Coulomb metric: D=%s", D.shape)

        Z = D @ D.T
        logger.info("built THC: X=%s, Z=%s", X_pruned.shape, Z.shape)

        return THC_ERI(self.mol.nelectron, X_pruned, Z, D)

    def build_unrestricted(self, mode: Mode = "ao") -> THC_ERI_Unrestricted:
        """
        Builds a spin-unrestricted Tensor Hypercontraction (THC) representation with grid pruning.

        Supported modes are ``ov``, ``oo``, ``vv``, and ``mo``; unrestricted
        ``ao`` fitting is not supported.

        Workflow summary:
        1. Extract alpha/beta molecular orbital coefficients and occupations.
        2. Evaluate basis functions to construct separate alpha and beta collocation matrices (X_alpha, X_beta).
        3. Perform matrix-free pivoted Cholesky decompositions on the alpha and beta
           metric matrices to obtain respective factors (L_aa, L_bb) and pivot indices.
        4. Prune the alpha and beta location matrices based on their specific pivots.
        5. Construct symmetric (E_aa, E_bb) and asymmetric (E_ab) fitting matrices using pruned grids.
        6. Compute the unrestricted Coulomb kernel matrices (Z_aa, Z_bb, Z_ab) via triangular solvers.

        Returns:
            THC_ERI_Unrestricted: Dataclass containing the number of electrons, pruned collocation
                                matrices, and Coulomb kernels.

        Raises:
            NotImplementedError: If the fitting mode is 'ao'.
            ValueError: If the fitting mode is unknown.
        """
        validate_mode(mode)
        if mode == 'ao':
            raise NotImplementedError("fitting an unrestricted THC in AO mode is currently not supported")

        S = self.mol.spin
        N = self.mol.nao_nr()
        nocc_alpha = (self.mol.nelectron + S) // 2
        nocc_beta = (self.mol.nelectron - S) // 2
        nvir_alpha = N - nocc_alpha
        nvir_beta = N - nocc_beta

        mo_coeff_alpha = self.mo_coeff[0]
        mo_coeff_beta = self.mo_coeff[1]

        grid, weights = self.grid.build()
        observe.checkpoint(GRID_BUILD)
        logger.info("building LS-RI-Cholesky THC unrestricted: grid=%d, nao=%d", len(grid), N)

        R = eval_basefuncs(self.mol, coords=grid)
        logger.info("evaluated basis functions on grid: R=%s", R.shape)

        X = np.sqrt(np.sqrt(weights))[:, np.newaxis] * R

        X_alpha = X @ mo_coeff_alpha
        X_beta = X @ mo_coeff_beta
        observe.checkpoint(BASIS_FUNCTION_EVAL)

        n_grid = X.shape[0]

        logger.info("pruning grids: threshold=%.1e", self.cholesky_threshold)
        L_aa, X_alpha_pruned_aa = self.prune_grid(X_alpha, n_grid, nocc_alpha, mode)
        logger.info("pruned alpha grid: %d -> %d points", n_grid, X_alpha_pruned_aa.shape[0])
        L_bb, X_beta_pruned_bb = self.prune_grid(X_beta, n_grid, nocc_beta, mode)
        logger.info("pruned beta grid: %d -> %d points", n_grid, X_beta_pruned_bb.shape[0])

        observe.checkpoint(GRID_PRUNING)

        auxmol = build_auxmol(self.mol, self.auxbasis)
        j2c_inv = build_aux_coulomb_inv(auxmol)
        logger.info("building fitting matrices: n_aux=%d, X_alpha=%s, X_beta=%s",
                    auxmol.nao_nr(), X_alpha_pruned_aa.shape, X_beta_pruned_bb.shape)

        Y_alpha = _contract_codensity_df_eri(mode, X_alpha_pruned_aa, mo_coeff_alpha, self.mol, auxmol, j2c_inv, nocc_alpha, nvir_alpha)
        Y_beta = _contract_codensity_df_eri(mode, X_beta_pruned_bb, mo_coeff_beta, self.mol, auxmol, j2c_inv, nocc_beta, nvir_beta)
        observe.checkpoint(FITTING_MATRIX)

        Z_aa = Z_bb = np.zeros((n_grid, n_grid))
        if L_aa.shape[0] > 0:
            Z_aa = self.build_coulomb_matrix_sym(L_aa, Y_alpha)

        if L_bb.shape[0] > 0:
            Z_bb = self.build_coulomb_matrix_sym(L_bb, Y_beta)

        Z_ab = self.build_coulomb_matrix_asym(L_aa, Y_alpha, L_bb, Y_beta)
        observe.checkpoint(METRIC_INVERSION)
        logger.info("built unrestricted THC: X_alpha=%s, X_beta=%s, Z_aa=%s, Z_bb=%s",
                    X_alpha_pruned_aa.shape, X_beta_pruned_bb.shape, Z_aa.shape, Z_bb.shape)

        return THC_ERI_Unrestricted(self.mol.nelectron, X_alpha_pruned_aa, X_beta_pruned_bb, Z_aa, Z_bb, Z_ab)

    def prune_grid(self, X: np.ndarray, n_grid: int, n_occ: int, mode: Mode) -> tuple[np.ndarray, np.ndarray]:
        A = mode_metric(mode, X, n_occ)
        if A is not None:
            L, piv, num_rank_a = self.cholesky_decomp.decompose(A, n_grid, self.cholesky_threshold)
            piv = piv[:num_rank_a]
            L = L[:, piv]
            X_pruned = X[piv, :]
        else:
            L = np.zeros((0, n_grid))
            X_pruned = X

        return L, X_pruned

    def build_coulomb_matrix_sep(self, L, Y):
        A = sp.linalg.solve_triangular(L.T, Y.T, lower=True)
        D = sp.linalg.solve_triangular(L, A, lower=False)
        return D

    def build_coulomb_matrix_sym(self, L, Y):
        B = self.build_coulomb_matrix_sep(L, Y)
        return B @ B.T

    def build_coulomb_matrix_asym(self, L, Y_alpha, R, Y_beta):
        orb_a, _ = L.shape
        orb_b, _ = R.shape

        if orb_a == 0 or orb_b == 0:
            return np.empty((0, 0))

        B_alpha = self.build_coulomb_matrix_sep(L, Y_alpha)
        B_beta = self.build_coulomb_matrix_sep(R, Y_beta)
        return B_alpha @ B_beta.T

