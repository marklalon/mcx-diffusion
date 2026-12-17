"""Linear time resampling of working-layout motion features [L, J, F], and
its least-squares inverse. Shared by the dataset loader and generation."""
import numpy as np



def resample_motion_features(motion, target_num_frames, *, periodic=False):
    """Linearly resample ``motion`` [L, J, F] to ``target_num_frames`` frames.

    ``periodic=False`` treats the clip as open: the target frames span source
    frames ``0 .. L-1`` end to end.

    ``periodic=True`` treats it as one closed cycle whose frame ``L`` is frame
    0 (a loop after ``_drop_loop_closing_frame``): target frame ``t`` samples
    source time ``t * L / T``
    and interpolates across the wrap, so the window's own wrap step is one
    ordinary target step and the result is periodic in ``T``. The open mapping
    would instead give a loop an interior step of ``(L-1)/(T-1)`` source frames
    against a wrap step of exactly 1, a non-uniform period that is only
    uniform when ``L == T``.

    ``motion`` is in the working layout (canonical_features, "Root"): every
    channel is a position or a rotation, so each is interpolated the same way.
    """
    source_frames = int(motion.shape[0])
    target_num_frames = int(target_num_frames)
    if source_frames <= 0:
        raise ValueError("Cannot resample an empty motion.")
    if target_num_frames <= 0:
        raise ValueError(f"target_num_frames must be positive, got {target_num_frames}.")
    if source_frames == target_num_frames:
        return motion

    lo, hi, w = _resample_frame_weights(source_frames, target_num_frames, periodic=periodic)
    w = w[:, None, None].astype(np.float32)
    resampled = (motion[lo] * (1.0 - w) + motion[hi] * w).astype(motion.dtype, copy=False)

    return resampled


def _resample_frame_weights(source_frames, target_num_frames, *, periodic=False):
    """Where ``resample_motion_features`` samples the source: target frame
    ``t`` is ``(1 - w[t]) * source[lo[t]] + w[t] * source[hi[t]]``."""
    # float64 sample positions, and t * L before the division: t * L / T must
    # land exactly on the source frame whenever it is an integer.
    if periodic:
        src = np.arange(target_num_frames, dtype=np.float64) * source_frames / target_num_frames
        lo = np.floor(src).astype(np.int64).clip(0, source_frames - 1)
        hi = (lo + 1) % source_frames
    else:
        src = np.linspace(0.0, float(source_frames - 1), target_num_frames, endpoint=True, dtype=np.float64)
        lo = np.floor(src).astype(np.int64).clip(0, source_frames - 1)
        hi = np.minimum(lo + 1, source_frames - 1)
    return lo, hi, src - lo


def _interpolation_matrix(lo, hi, w, columns):
    matrix = np.zeros((len(lo), int(columns)), dtype=np.float64)
    rows = np.arange(len(lo))
    np.add.at(matrix, (rows, lo), 1.0 - w)
    np.add.at(matrix, (rows, hi), w)
    return matrix


def invert_resample_motion_features(window, source_frames, *, periodic=False):
    """Least-squares inverse of ``resample_motion_features``: the
    ``source_frames``-frame clip whose resample to ``window``'s ``T`` frames is
    closest to ``window``.

    Resampling a window back down by linear interpolation misses every source
    key that falls between two window frames, which flattens content at a
    period of a few source frames (a period-4 wing beat loses 5-10 degrees of
    its swing, a period-2 one 10-20). The forward resample is a full-rank
    linear map when it upsamples, so solving it instead recovers the source
    exactly from an exact window and averages a noisy one. Only defined for
    ``source_frames <= T``; the caller falls back to linear resampling above.
    """
    target_num_frames = int(window.shape[0])
    source_frames = int(source_frames)
    if source_frames == target_num_frames:
        return window
    if not 2 <= source_frames < target_num_frames:
        raise ValueError(
            f"invert_resample_motion_features needs 2 <= source_frames < window frames, "
            f"got {source_frames} and {target_num_frames}."
        )
    lo, hi, w = _resample_frame_weights(source_frames, target_num_frames, periodic=periodic)
    frame_matrix = _interpolation_matrix(lo, hi, w, source_frames)
    flat = window.reshape(target_num_frames, -1).astype(np.float64)
    source = np.linalg.lstsq(frame_matrix, flat, rcond=None)[0]
    source = source.reshape((source_frames,) + window.shape[1:])

    return source.astype(window.dtype, copy=False)
