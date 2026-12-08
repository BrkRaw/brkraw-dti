"""bvecs are written in the NIfTI voxel frame with the FSL convention (office#227).
Synthetic and offline."""

import logging

import numpy as np

from brkraw_dti import hook
from brkraw_dti.logic import gradients_to_voxel_frame

D_FLIP_Y = np.diag([1.0, -1.0, 1.0])
NEG_AFFINE = np.diag([1.0, 1.0, -1.0, 1.0])  # det < 0
POS_AFFINE = np.eye(4)  # det > 0

G_VECS = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [1.0, 1.0, 0.0]]
)
BVALS = np.array([0.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0])


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.where(n > 0, v / np.where(n > 0, n, 1.0), 0.0)


def _g_mag(G, g):
    return (np.diag([-1.0, 1.0, 1.0]) @ G.T @ g.T).T


def _bmat(gmag, bvals):
    return np.array([b * np.outer(g, g) for g, b in zip(gmag, bvals)])


def test_identity_orientation_with_negative_det_flips_phase():
    out = gradients_to_voxel_frame(G_VECS, np.eye(3), np.eye(4), NEG_AFFINE)
    assert np.allclose(out, _unit(G_VECS @ D_FLIP_Y))


def test_axial_lr_case():
    a_s = np.eye(4)
    a_s[:3, :3] = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
    G = np.eye(3)
    g = _unit(G_VECS)
    out = gradients_to_voxel_frame(g, G, a_s, NEG_AFFINE)
    expected = _unit((a_s[:3, :3].T @ np.diag([-1.0, -1.0, 1.0]) @ _g_mag(G, g).T).T)
    assert np.allclose(out, expected)


def test_coronal_hf_case_and_equivalent_forms_agree():
    a_s = np.eye(4)
    a_s[:3, :3] = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
    G = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    g = _unit(G_VECS)
    out = gradients_to_voxel_frame(g, G, a_s, POS_AFFINE)
    F = np.diag([-1.0, 1.0, 1.0])
    form1 = _unit((F @ a_s[:3, :3].T @ D_FLIP_Y @ G.T @ g.T).T)
    form2 = _unit((F @ a_s[:3, :3].T @ np.diag([-1.0, -1.0, 1.0]) @ _g_mag(G, g).T).T)
    assert np.allclose(form1, form2)
    assert np.allclose(out, form1)


def test_consistent_bmat_passes_without_warning(caplog):
    G = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    g = _unit(G_VECS)
    bmat = _bmat(_g_mag(G, g), BVALS)
    with caplog.at_level(logging.WARNING, logger="brkraw.dti"):
        out = gradients_to_voxel_frame(g, G, np.eye(4), POS_AFFINE, bmat_mag=bmat, bvals=BVALS)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert np.allclose(out, gradients_to_voxel_frame(g, G, np.eye(4), POS_AFFINE))


def test_disagreeing_bmat_uses_eigenvectors_and_warns(caplog):
    g = _unit(G_VECS)
    # the table says one thing, the b-matrices another (a y/z swap)
    swapped = g[:, [0, 2, 1]]
    bmat = _bmat(swapped * np.array([1.0, 1.0, -1.0]), BVALS)  # sign differs: eigenvector sign is free
    with caplog.at_level(logging.WARNING, logger="brkraw.dti"):
        out = gradients_to_voxel_frame(g, np.eye(3), np.eye(4), NEG_AFFINE, bmat_mag=bmat, bvals=BVALS)
    assert any("PVM_DwBMatMag" in r.getMessage() for r in caplog.records)
    # b0 row stays zero; others follow the eigenvectors through diag(-1,-1,1)
    assert np.allclose(out[0], 0.0)
    sel = BVALS > 100
    expect = _unit(swapped)[sel]
    # eigenvectors are +-m with m = swapped * (1,1,-1); diag(-1,-1,1) m = -swapped,
    # so compare against swapped up to sign per row
    assert np.allclose(np.abs(np.sum(out[sel] * expect, axis=1)), 1.0)


def test_missing_orientation_returns_input_and_warns(monkeypatch, caplog):
    class Method:
        pass

    class Scan:
        method = Method()

        def get_affine(self, reco_id, space=None):
            return np.eye(4)

    monkeypatch.setattr(hook, "get_gradients", lambda scan: (BVALS, _unit(G_VECS)))
    scan = Scan()
    with caplog.at_level(logging.WARNING, logger="brkraw.dti"):
        out = hook.convert(scan, np.zeros((2, 2, 1, 6)), np.eye(4), reco_id=None)
    assert any("unavailable" in r.getMessage() for r in caplog.records)
    # the writer still carries the old table
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        out.to_filename(str(Path(d) / "x.nii"))
        saved = np.loadtxt(Path(d) / "x.bvec").T
    assert np.allclose(saved, _unit(G_VECS), atol=1e-6)


def test_hook_writes_voxel_frame_bvecs(monkeypatch, tmp_path):
    class Method:
        PVM_SPackArrGradOrient = np.eye(3).reshape(1, 3, 3)

    class Scan:
        method = Method()

        def get_affine(self, reco_id, space=None):
            return (np.eye(4),)

    monkeypatch.setattr(hook, "get_gradients", lambda scan: (BVALS, _unit(G_VECS)))
    out = hook.convert(Scan(), np.zeros((2, 2, 1, 6)), NEG_AFFINE, reco_id=None)
    out.to_filename(str(tmp_path / "x.nii"))
    saved = np.loadtxt(tmp_path / "x.bvec").T
    assert np.allclose(saved, _unit(_unit(G_VECS) @ D_FLIP_Y), atol=1e-6)


def test_zero_rows_stay_zero_and_rows_are_unit():
    out = gradients_to_voxel_frame(G_VECS * 3.0, np.eye(3), np.eye(4), NEG_AFFINE)
    assert np.allclose(out[0], 0.0)
    assert np.allclose(np.linalg.norm(out[1:], axis=1), 1.0)
