from types import SimpleNamespace

import numpy as np
from nibabel.nifti1 import Nifti1Image

from brkraw_dti.hook import _apply_dti_units, _get_repetition_time_s


def _img(shape):
    return Nifti1Image(np.zeros(shape, dtype=np.float32), np.diag([2.0, 2.0, 2.0, 1.0]))


def test_4d_sets_sec_and_tr():
    nii = _img((2, 2, 2, 3))
    _apply_dti_units(nii, xyz_units="mm", repetition_time_s=2.5)
    assert nii.header.get_xyzt_units() == ("mm", "sec")
    assert nii.header.get_zooms()[3] == 2.5


def test_missing_tr_keeps_zoom_and_sets_sec():
    nii = _img((2, 2, 2, 3))
    before = nii.header.get_zooms()[3]
    _apply_dti_units(nii, xyz_units="mm", repetition_time_s=None)
    assert nii.header.get_xyzt_units() == ("mm", "sec")
    assert nii.header.get_zooms()[3] == before


def test_3d_only_unit():
    nii = _img((2, 2, 2))
    _apply_dti_units(nii, xyz_units="mm", repetition_time_s=2.5)
    assert nii.header.get_xyzt_units() == ("mm", "sec")
    assert len(nii.header.get_zooms()) == 3


def test_tr_from_method_ms():
    scan = SimpleNamespace(method=SimpleNamespace(PVM_RepetitionTime=2500.0))
    assert _get_repetition_time_s(scan) == 2.5
    assert _get_repetition_time_s(SimpleNamespace(method=None)) is None
    assert _get_repetition_time_s(object()) is None
