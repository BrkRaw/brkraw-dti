# Release Notes

## Release v0.2.0

Date: unreleased

Changes since 0.1.0, the last PyPI release. If you upgrade from 0.1.0, read the first section.

### Important: bvec fix (re-convert DWI data from 0.1.0)

- bvecs are now written in the NIfTI voxel frame with the FSL convention. Version 0.1.0 wrote the gradient (read/phase/slice) frame, which is wrong for most slice orientations. Re-convert any DWI data that was converted with 0.1.0.

### Other changes

- Requires brkraw>=0.6.1,<0.7.
- The dwi NIfTI is written with time unit sec and TR as pixdim[4].
- convert passes brkraw's full frame selection (axis/frames, or the legacy cycle options) to `scale_frames`, and uses the reco id and per-frame scaling that brkraw provides (tensor maps). A failed NIfTI build is logged instead of hidden.
- `brkraw info` prints a compact b-value shell summary (shells with ranges).
- `brkraw info` reports TE (ms) from `ACQ_echo_time` first, with `PVM_EchoTime` as fallback.
- Info spec output and DTI sidecar output were refined; the DTI viewer affine handling and save workflow were improved.
- README was refined with clearer DTI feature descriptions and the bvec frame.

## Release v0.2.0rc1

### Important: bvec fix (re-convert DWI data from 0.1.0)

- bvecs are now written in the NIfTI voxel frame with the FSL convention. Version 0.1.0 wrote the gradient (read/phase/slice) frame, which is wrong for most slice orientations. Re-convert any DWI data that was converted with 0.1.0.

### Other changes

- Depends on brkraw>=0.6.1rc2,<0.7.
- convert passes brkraw's full frame selection (axis/frames, or the legacy cycle options) to `scale_frames`, and uses the reco id and per-frame scaling that brkraw provides (tensor maps). A failed NIfTI build is logged instead of hidden.
- `brkraw info` prints a compact b-value shell summary (shells with ranges).
- `brkraw info` reports TE (ms) from `ACQ_echo_time` first, with `PVM_EchoTime` as fallback.
- The dwi NIfTI is written with time unit sec and TR as pixdim[4].
- Info spec output and DTI sidecar output were refined; the DTI viewer affine handling and save workflow were improved.
