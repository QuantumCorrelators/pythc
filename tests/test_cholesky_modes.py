import numpy as np
import pytest
from pyscf import ao2mo, gto, scf

from pythc.grid import BeckeGrid
from pythc.thc.ls_ri_cholesky import (LS_RI_Cholesky)
from pythc.thc.ls_snri_cholesky import LS_snRI_Cholesky
from pythc.thc.mode import mode_pair_kernel, mode_metric, Mode

AUXBASIS = "def2-universal-jkfit"
CHOLESKY_CLASSES = [LS_RI_Cholesky, LS_snRI_Cholesky]
BLOCK_MODES = ["oo", "vv", "mo"]

def _make_thc(cls, mol, mf, grid):
    kwargs = dict(
        mol=mol,
        auxbasis=AUXBASIS,
        grid=grid,
        mo_coeff=mf.mo_coeff,
        cholesky_threshold=1e-10,
        seed=42,
    )
    if cls is LS_snRI_Cholesky:
        kwargs["ri_grid_level"] = 4
    return cls(**kwargs)


@pytest.fixture(scope="module")
def water():
    mol = gto.M(
        atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
        basis="sto-3g",
        verbose=0,
    )
    mf = scf.RHF(mol).density_fit(auxbasis=AUXBASIS).run()
    return mol, mf


@pytest.mark.parametrize("mode", ["ao", "ov", "oo", "vv", "mo"])
def test_mode_metric_matches_direct_formula(mode: Mode):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 6))
    n_occ = 2
    idx = np.arange(X.shape[0])

    metric = mode_metric(mode, X, n_occ)
    assert metric is not None
    got = metric._function_mtx(idx, idx)

    if mode in ("ao", "mo"):
        expected = (X @ X.T) ** 2
    elif mode == "ov":
        expected = (X[:, :n_occ] @ X[:, :n_occ].T) * (X[:, n_occ:] @ X[:, n_occ:].T)
    elif mode == "oo":
        expected = (X[:, :n_occ] @ X[:, :n_occ].T) ** 2
    else:
        expected = (X[:, n_occ:] @ X[:, n_occ:].T) ** 2

    np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("mode", ["ao", "ov", "oo", "vv", "mo"])
def test_mode_pair_kernel_matches_direct_formula(mode: Mode):
    rng = np.random.default_rng(1)
    X_a = rng.normal(size=(7, 6))
    X_b = rng.normal(size=(5, 6))
    n_occ = 2

    got = mode_pair_kernel(mode, X_a, X_b, n_occ)

    if mode in ("ao", "mo"):
        expected = (X_a @ X_b.T) ** 2
    elif mode == "ov":
        expected = (X_a[:, :n_occ] @ X_b[:, :n_occ].T) * (
            X_a[:, n_occ:] @ X_b[:, n_occ:].T
        )
    elif mode == "oo":
        expected = (X_a[:, :n_occ] @ X_b[:, :n_occ].T) ** 2
    else:
        expected = (X_a[:, n_occ:] @ X_b[:, n_occ:].T) ** 2

    np.testing.assert_allclose(got, expected)


@pytest.mark.parametrize("cls", CHOLESKY_CLASSES)
@pytest.mark.parametrize("mode", BLOCK_MODES)
def test_restricted_mode_reconstructs_target_block(water, cls, mode):
    mol, mf = water
    grid = BeckeGrid(mol, level=0)
    eri = _make_thc(cls, mol, mf, grid).build(mode=mode)

    assert np.isfinite(eri.X).all()
    assert np.isfinite(eri.Z).all()

    n_occ = mol.nelectron // 2
    block = slice(None, n_occ) if mode == "oo" else slice(n_occ, None)
    if mode == "mo":
        block = slice(None)
    n_block = eri.X[:, block].shape[1]

    # Pair-basis reconstruction: I_pq,rs = sum_PQ X_Pp X_Pq Z_PQ X_Qr X_Qs.
    X_block = eri.X[:, block]
    pair_vectors = (X_block[:, :, None] * X_block[:, None, :]).reshape(
        X_block.shape[0], -1
    )
    approx = (pair_vectors.T @ eri.Z @ pair_vectors).reshape(
        n_block, n_block, n_block, n_block
    )

    exact = ao2mo.incore.full(
        mol.intor("int2e", aosym="s1"), mf.mo_coeff, compact=False
    )[block, block, block, block]

    np.testing.assert_allclose(approx, exact, atol=1e-3, rtol=0)


@pytest.mark.parametrize("cls", CHOLESKY_CLASSES)
def test_unrestricted_supports_new_modes(cls):
    mol = gto.M(
        atom="O 0 0 0; H 0 0 0.96",
        basis="sto-3g",
        spin=1,
        verbose=0,
    )
    mf = scf.UHF(mol).density_fit(auxbasis=AUXBASIS).run()
    grid = BeckeGrid(mol, level=0)

    for mode in ("ov", "oo", "vv", "mo"):
        kwargs = dict(
            mol=mol,
            auxbasis=AUXBASIS,
            grid=grid,
            mo_coeff=mf.mo_coeff,
            cholesky_threshold=1e-6,
            seed=42,
        )
        if cls is LS_snRI_Cholesky:
            kwargs["ri_grid_level"] = 2
        eri = cls(**kwargs).build_unrestricted(mode=mode)

        assert np.isfinite(eri.X_alpha).all()
        assert np.isfinite(eri.X_beta).all()
        assert np.isfinite(eri.Z_aa).all()
        assert np.isfinite(eri.Z_bb).all()
        assert np.isfinite(eri.Z_ab).all()


@pytest.mark.parametrize("cls", CHOLESKY_CLASSES)
def test_invalid_and_unrestricted_ao_modes_raise(water, cls):
    mol, mf = water
    thc = _make_thc(cls, mol, mf, BeckeGrid(mol, level=0))

    with pytest.raises(ValueError, match="unsupported fitting mode"):
        thc.build(mode="bad")
    with pytest.raises(ValueError, match="unsupported fitting mode"):
        thc.build_unrestricted(mode="bad")
    with pytest.raises(NotImplementedError, match="unrestricted THC in AO mode"):
        thc.build_unrestricted(mode="ao")
