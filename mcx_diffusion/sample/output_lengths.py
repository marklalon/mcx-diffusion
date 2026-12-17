"""Output length and loop mode of a generated clip.

The model samples a fixed native window (the checkpoint's ``num_frames``); the
requested output length M only sets the ``resample_speed`` condition and the
final temporal resample of the window, with the periodic/open convention the
loop mode dictates.
"""
from mcx_diffusion.data.motion_labels import (
    head_words_in,
    loop_is_phase_free,
    parse_action_label,
    phase_anchoring_words,
)
from mcx_diffusion.data.motion_resample import (
    invert_resample_motion_features,
    resample_motion_features,
)
from mcx_diffusion.data.param_utils import MAX_SOURCE_FRAMES_MULT

LOOP_MODES = ('auto', 'on', 'off')


def resolve_loop_condition(loop_mode, action_condition, *, verbose=True):
    """The ``is_loop`` condition a generation runs with.

    ``'on'`` / ``'off'`` force it. ``'auto'`` is a loop when the action label is
    phase-free (a gait cycle, a wingbeat, an idle, a held posture) and an open
    window when it is phase-anchored (jump, attack, roar ...) or absent.
    """
    if isinstance(loop_mode, bool):
        return loop_mode
    mode = str(loop_mode or 'auto').strip().lower()
    if mode not in LOOP_MODES:
        raise ValueError(f"loop must be one of {LOOP_MODES}, got {loop_mode!r}")
    if mode != 'auto':
        return mode == 'on'
    if action_condition is None:
        if verbose:
            print('  loop (auto) -> off (no action label to infer from)')
        return False
    label = action_condition['action_label']
    is_loop = loop_is_phase_free(label)
    if verbose:
        if is_loop:
            reason = f'head word(s) {", ".join(head_words_in(parse_action_label(label)))}: phase-free'
        else:
            reason = f'phase-anchored by {", ".join(phase_anchoring_words(label)) or "an empty label"}'
        print(f'  loop (auto) -> {"on" if is_loop else "off"} ({reason})')
    return is_loop


def resample_speed_condition(output_frames, min_length, native_frames):
    """Validate the requested output length M; return the ``resample_speed`` condition M / T."""
    upper = MAX_SOURCE_FRAMES_MULT * native_frames
    if not min_length <= output_frames <= upper:
        raise ValueError(f"num_frames={output_frames} is outside [{min_length}, {upper}]")
    return float(output_frames) / float(native_frames)


def resample_window_to_output(motion_np, output_frames, window_frames, loop):
    """Rescale a sampled window (``window_frames`` frames) to ``output_frames``.

    A loop window is periodic, so it is resampled periodically (the wrap is an
    ordinary step); an open window pins its ends. A shorter output is solved
    from the window (the window is what the training loader would have
    upsampled it to); a longer one is interpolated.
    """
    output_frames, window_frames = int(output_frames), int(window_frames)
    if output_frames == window_frames:
        return motion_np
    if 2 <= output_frames < window_frames:
        return invert_resample_motion_features(motion_np, output_frames, periodic=bool(loop))
    return resample_motion_features(motion_np, output_frames, periodic=bool(loop))
