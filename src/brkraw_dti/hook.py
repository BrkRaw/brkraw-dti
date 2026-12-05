import logging
from pathlib import Path
from types import MethodType
from typing import Optional, Union, Tuple, Any, Iterable

import numpy as np
from nibabel.nifti1 import Nifti1Image

from brkraw.apps.loader.types import ToFilename

from .logic import get_gradients, gradients_to_voxel_frame, read_gradient_frame, reorient_gradients

try:  # brkraw >= 0.6.0rc2: the per-frame slope/offset rule for converter hooks
    from brkraw.api import scale_frames as _scale_frames
except (ImportError, AttributeError):  # older brkraw
    _scale_frames = None

logger = logging.getLogger("brkraw.dti")


def _strip_nii_suffix(path: Union[str, Path]) -> str:
    p = Path(str(path))
    name = p.name
    for suffix in (".nii.gz", ".nii"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return p.stem


def _write_bvec_bval(
    filename: Union[str, Path],
    bvals: Optional[np.ndarray],
    bvecs: Optional[np.ndarray],
) -> tuple[Optional[Path], Optional[Path]]:
    if bvals is None and bvecs is None:
        return None, None
    p = Path(str(filename))
    stem = _strip_nii_suffix(p)
    parent = p.parent
    bval_path: Optional[Path] = None
    bvec_path: Optional[Path] = None
    if bvals is not None:
        bval_path = parent / f"{stem}.bval"
        logger.debug("Saving bvals to %s", bval_path)
        np.savetxt(bval_path, np.asarray(bvals).reshape(1, -1), fmt="%.0f")
    if bvecs is not None:
        bvec_path = parent / f"{stem}.bvec"
        logger.debug("Saving bvecs to %s", bvec_path)
        np.savetxt(bvec_path, np.asarray(bvecs).T, fmt="%.6f")
    return bval_path, bvec_path


def _attach_bvec_bval_writer(
    nii: Nifti1Image,
    bvals: Optional[np.ndarray],
    bvecs: Optional[np.ndarray],
) -> Nifti1Image:
    if bvals is None and bvecs is None:
        return nii
    orig_to_filename = nii.to_filename

    def _to_filename(self: Nifti1Image, filename: Any, *args: Any, **kwargs: Any) -> Any:
        result = orig_to_filename(str(filename), *args, **kwargs)
        bval_path, bvec_path = _write_bvec_bval(filename, bvals, bvecs)
        if bvec_path is not None:
            logger.info("Wrote BVEC: %s", bvec_path)
        if bval_path is not None:
            logger.info("Wrote BVAL: %s", bval_path)
        return result

    nii.to_filename = MethodType(_to_filename, nii)
    return nii


def _normalize_sequence(value: Union[np.ndarray, Tuple[np.ndarray, ...]]) -> Tuple[np.ndarray, ...]:
    if isinstance(value, tuple):
        return value
    return (value,)


def _resolve_reco_id_from_affines(scan: Any, affines: Iterable[np.ndarray]) -> Optional[int]:
    affine_info = getattr(scan, "affine_info", None)
    if not isinstance(affine_info, dict):
        return None
    aff_list = [np.asarray(a) for a in affines]
    for reco_id, info in affine_info.items():
        if not isinstance(info, dict):
            continue
        ref_affines = info.get("affines")
        if ref_affines is None:
            continue
        if isinstance(ref_affines, tuple):
            ref_list = list(ref_affines)
        else:
            ref_list = [ref_affines]
        if len(ref_list) != len(aff_list):
            continue
        matched = True
        for ref, cand in zip(ref_list, aff_list):
            try:
                if not np.allclose(np.asarray(ref), np.asarray(cand), rtol=1e-4, atol=1e-4):
                    matched = False
                    break
            except Exception:
                matched = False
                break
        if matched:
            try:
                return int(reco_id)
            except Exception:
                return None
    return None


def _get_repetition_time_s(scan: Any) -> Optional[float]:
    """Repetition time in seconds from the method parameter PVM_RepetitionTime (ms)."""
    try:
        value = getattr(getattr(scan, "method", None), "PVM_RepetitionTime", None)
        if value is None:
            return None
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.size == 0:
            return None
        tr = float(arr[0]) / 1000.0
        if not np.isfinite(tr) or tr <= 0:
            return None
        return tr
    except Exception:
        return None


def _apply_dti_units(
    nii: Nifti1Image,
    *,
    xyz_units: Optional[str],
    repetition_time_s: Optional[float] = None,
) -> None:
    xyz_unit = xyz_units
    if xyz_unit is None:
        try:
            xyz_unit = nii.header.get_xyzt_units()[0]
        except Exception:
            xyz_unit = None
    if xyz_unit is None:
        xyz_unit = "mm"
    try:
        nii.header.set_xyzt_units(xyz_unit, "sec")
    except Exception:
        logger.debug("Could not set NIfTI time unit to sec")
    if len(nii.shape) >= 4:
        if repetition_time_s is None:
            logger.debug("No repetition time available; keeping the 4th zoom")
        else:
            try:
                zooms = list(nii.header.get_zooms())
                zooms[3] = float(repetition_time_s)
                nii.header.set_zooms(zooms)
            except Exception:
                logger.debug("Could not set the 4th zoom to the repetition time")


def convert(
    scan: Any,
    dataobj: Union[np.ndarray, Tuple[np.ndarray, ...]],
    affine: Union[np.ndarray, Tuple[np.ndarray, ...]],
    **kwargs: Any,
) -> Optional[Union[ToFilename, Tuple[ToFilename, ...]]]:
    """
    DTI conversion: use the default NIfTI creation path when possible,
    and add FSL bvec/bval sidecars on save.
    """
    bvals, bvecs = get_gradients(scan)

    if bvecs is not None:
        try:
            norms = np.linalg.norm(np.asarray(bvecs), axis=1)
            if np.all(norms <= 0):
                logger.warning("DTI bvecs are all zeros after parsing; check gradient parameters.")
        except Exception:
            logger.warning("DTI bvecs validation failed; check gradient parameters.")

    dataobjs = list(_normalize_sequence(dataobj))
    affines = list(_normalize_sequence(affine))
    if len(affines) == 1 and len(dataobjs) > 1:
        affines = affines * len(dataobjs)

    xyz_units = kwargs.get("xyz_units", "mm") or "mm"
    t_units = kwargs.get("t_units", "sec")
    override_header = kwargs.get("override_header", None)

    # brkraw >= 0.6.0rc2 passes the reco id; older versions do not, and the reco is
    # guessed from the affines (ambiguous when recos share one, e.g. DWI and tensor maps)
    reco_id = kwargs.get("reco_id")
    if reco_id is None:
        reco_id = _resolve_reco_id_from_affines(scan, affines)
    results: list[Nifti1Image] = []

    niiobjs: Optional[Union[Nifti1Image, Tuple[Nifti1Image, ...]]] = None
    if reco_id is not None and hasattr(scan, "get_nifti1image"):
        nifti_kwargs: dict = {
            "override_header": override_header,
            "xyz_units": xyz_units,
            "t_units": t_units,
        }
        data = tuple(dataobjs)
        if _scale_frames is not None:
            # different per-frame slopes/offsets (tensor maps): the same rule as brkraw's convert,
            # with the same frame selection brkraw passed (axis/frames or the legacy cycle options)
            selection = {
                key: kwargs[key]
                for key in ("axis", "frames", "cycle_index", "cycle_count")
                if kwargs.get(key) is not None
            }
            data, applied = _scale_frames(scan, reco_id, data, **selection)
            nifti_kwargs["scaling_applied"] = applied
        try:
            niiobjs = scan.get_nifti1image(
                reco_id=reco_id,
                dataobjs=data,
                affines=tuple(affines),
                **nifti_kwargs,
            )
            dataobjs = list(data)
        except Exception as exc:
            logger.warning(
                "DTI hook: NIfTI header could not be built for reco %s (%s); "
                "writing the data without brkraw's header and scaling.",
                reco_id,
                exc,
            )
            niiobjs = None

    if niiobjs is None:
        for d, aff in zip(dataobjs, affines):
            nii = Nifti1Image(d, aff)
            results.append(nii)
    else:
        if isinstance(niiobjs, tuple):
            results.extend(list(niiobjs))
        else:
            results.append(niiobjs)

    tr_s = _get_repetition_time_s(scan)
    frame = None
    if bvecs is not None:
        G, a_s, bmat = read_gradient_frame(scan, reco_id)
        if G is None or a_s is None:
            logger.warning(
                "DTI hook: gradient orientation or scanner affine unavailable; "
                "writing bvecs in the gradient frame (not reoriented)."
            )
        else:
            frame = (G, a_s, bmat)
    for nii in results:
        _apply_dti_units(nii, xyz_units=xyz_units, repetition_time_s=tr_s)
        out_bvecs = bvecs
        if frame is not None:
            try:
                out_bvecs = gradients_to_voxel_frame(
                    bvecs, frame[0], frame[1], nii.affine, bmat_mag=frame[2], bvals=bvals
                )
            except Exception as exc:
                logger.warning("DTI hook: bvec reorientation failed (%s); writing the old table.", exc)
                out_bvecs = bvecs
        _attach_bvec_bval_writer(nii, bvals, out_bvecs)

    if len(results) == 1:
        return results[0]
    return tuple(results)


# HOOK export
HOOK = {
    # We use core's get_dataobj and get_affine (default behavior)
    # but override the final conversion step.
    "convert": convert
}
