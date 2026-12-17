"""Canonical motion feature conversion helpers.

The physical feature layout is HML-like (RIC position, each joint's own local
rotation relative to the rest pose, local velocity). The *canonical* model
feature space is reached via three prior-free, exactly-invertible steps. They
read the rest only as topology, bone lengths and per-joint bone frames, which a
re-posed rest turns along with the motion, so one world motion encodes to the
same canonical features whichever rest convention (T-pose, A-pose, ...) the rig
was authored in:

  1. Rotation re-expression: each joint's local rotation becomes its world
     bone direction and its twist about that bone relative to its parent (see
     "Rotation channel").
  2. Per-skeleton size normalization (L-scaling): the position channels are
     divided by the skeleton's own geometric length ``L`` (the
     joints' RMS spread measured along the bone tree, so bone lengths and
     topology decide it and the rest pose does not) so that every species lands
     in a size-free space (cross-species fair). Rotation (6d) is
     size-independent and is left untouched here. ``L`` is floored at
     ``REST_LENGTH_SCALE_FLOOR``: a rig of a few clustered joints
     has almost no joint spread, and dividing its body-scale root trajectory by
     that spread blew a fall up to tens of std.
  3. Global standardization: subtract a per-channel mean and divide by a
     *block-collapsed* std (see "Statistics layout"). One pair of vectors for the whole
     corpus, computed at preprocessing time in the L-normalized space of step
     (2) by :func:`pool_global_stats`: clips are first pooled per object_subset,
     then the subsets are combined with equal weight so the largest subsets do
     not set the scale for the rest. Every species is written in the same
     canonical frame, so the frame carries no body-plan information and the
     same physical motion has the same feature amplitude on every skeleton.
     The vectors are stored on every cond entry (``canonical_feature_mean`` /
     ``canonical_feature_std``) and are identical across entries; a new
     species copies them from any entry of the training cond.

     Each block (position / rotation) of ``std`` is one scalar, so
     ``l_simple`` weights every joint and axis of a block uniformly.

Channel layout per joint (n_feats == 12):
    0:3   position   (RIC: world position minus the translation root's XZ;
                      the root itself holds its world position, see "Root")
    3:9   rotation   (world bone direction 3, twist cos/sin 2, one spare;
                      the root holds a 6d global rotation, see "Rotation channel")
    9:12  velocity   (zero in the working layout, see "Velocity")

Root. A stored clip (preprocessing's ``.npy``) keeps the translation root's
X/Z at zero and its world XZ path in the velocity rows. The loader turns it
into the working layout before any temporal stage (:func:`stored_to_working`):
the root's ch0/ch2 become its world XZ, integrated from frame 0, which
preprocessing centres on the origin. Every other joint stays RIC, so its world
position is its RIC position plus the root's XZ (:func:`root_relative_positions`
is the all-RIC view). The model reads and writes the root's position like any
joint's; only its standardization differs: the root's world XZ spreads far less
than the joints' RIC positions, so the root's position takes its own mean and
std, one scalar shared by X and Z (the horizontal plane stays isotropic) and
one for Y.

The training loader re-centres each final temporal window on its own first
frame's root XZ after crop, phase roll, tiling and resampling, before size
normalization and standardization. Root Y and the other joints' RIC stay as is.

Statistics layout. ``canonical_feature_mean`` / ``canonical_feature_std`` are
``FEATS_LEN + 3`` vectors: the per-channel statistics of every joint, then the
root position's (``ROOT_STAT_SLICE``), which replace channels 0:3 on joint 0.

Velocity. Every velocity is a position step, so the working layout carries
none: its velocity channels are zero, every temporal stage interpolates
positions and rotations only, and the velocity statistics are the identity.
:func:`working_to_stored` writes a working clip back in the stored layout.

Rotation channel. A physical rotation is identity AT THE REST POSE, so the same
world motion stored on a T-pose rig and on an A-pose rig of the same skeleton
carries different rotations. Every joint has a rest bone frame ``A_j``
(:func:`rest_bone_frames`): column 0 the rest bone direction ``d_j``, column 1
a reference ``p_j`` orthogonal to it, column 2 their cross product. With
``G_j`` the joint's global rotation (the local rotations composed along the
chain; the rest offsets are world-aligned) and ``R_j`` its local one:

* A joint with a parent stores ``[u_j (3), cos phi_j, sin phi_j, 0]``.
  ``u_j = G_j d_j`` is its current world bone direction. ``phi_j`` is the twist
  of the swing-twist split ``R_j = Swing(d_j -> R_j d_j) @ Twist(d_j, phi_j)``:
  the swing is the shortest turn that takes the rest bone direction to the
  current one in the parent's frame, the twist the roll about the bone that is
  left. ``phi_j`` is an angle about ``d_j`` and does not depend on ``p_j``, so
  an untwisted joint is ``phi = 0`` on every rig, in every rest and in every
  world orientation: there is no reference convention for a model to
  reproduce. The split is only singular where a bone points opposite to its
  own rest direction in the parent's frame.
* The root stores the 6d of ``G_0 @ A_0``: it has no parent to be relative to.
  ``p_0`` comes from the fixed world axis of ``_TWIST_REFERENCE_AXES``.

canonical_motion_v7 stored ``G_j @ A_j`` on every joint, which made each
joint's second 6d column a world vector that follows ``p_j``. A reference that
is a function of the bone direction must be singular somewhere on the sphere,
and a rest bone near that pole (a quarter of the corpus' rigs have one within
5 deg) flips its ``p_j`` by 180 deg across it, so a generated rig could decode
in the other convention: a dragon's Tail05 twisted half a turn about its own
bone, which no position can see.

Decoding composes the chain, one step per depth: a joint's rotation needs its
parent's global one (:func:`canonical_to_physical_hml`). Training does not
pay for that: the loader ships the target's global rotations
(``GLOBAL_ROTATION_KEY``, a by-product of the encode) and both the target and
the prediction are decoded against those parents in one parallel step
(:func:`decode_training_pair`). Decoding reads the TARGET rig's frames, so a
decoded clip is re-expressed against that rig's own rest. The world bone
direction is the same on every rest of a skeleton; the twist is measured from
the rest and differs between two rests by the solid angle the bone sweeps
between them.

"""

from __future__ import annotations

import functools

import numpy as np

from mcx_diffusion.data.param_utils import (
    HML_REF_REST_LENGTH_SCALE,
    ancestor_matrix,
    joint_depths,
    rest_tree_spread,
)

try:
    import torch
except Exception:  # pragma: no cover - torch is present in training/runtime.
    torch = None


CANONICAL_FEATURE_SPACE = "canonical_motion_v8"
PHYSICAL_FEATURE_SPACE = "hml_like_v_current"

# Keys under which the global per-channel standardization statistics are stored
# on each cond entry (see "Statistics layout"). Every entry carries the same
# vectors. Computed at
# preprocessing time over the L-normalized training distribution -- see
# ``pool_global_stats``.
CANONICAL_MEAN_KEY = "canonical_feature_mean"
CANONICAL_STD_KEY = "canonical_feature_std"
# RMS of one frame's L-normalized position step, pooled like the block stds. The
# position-step loss divides by it so its weight means the same on every corpus.
CANONICAL_DPOS_STD_KEY = "canonical_dpos_std"

# Per-species weight of the position-step loss: a species whose own energy in
# that term exceeds ``AUX_LOSS_ENERGY_CAP`` (in the global canonical units) is
# weighted by sqrt(cap / energy), never up. This softens the influence of fast
# movers without capping their weighted loss energy.
DPOS_LOSS_WEIGHT_KEY = "dpos_loss_weight"

# Cond keys measured in the canonical space; they are only valid under the
# feature space stamped on the same entry.
_FEATURE_SPACE_BOUND_KEYS = (
    CANONICAL_MEAN_KEY,
    CANONICAL_STD_KEY,
    CANONICAL_DPOS_STD_KEY,
    DPOS_LOSS_WEIGHT_KEY,
)

# The model's channel contract (see "Velocity" above), the same on every joint.
# Joint 0 is the translation root of every cond skeleton.
MODEL_CHANNELS = tuple(range(0, 9))
# The root's world X/Z channels (see "Root").
ROOT_XZ_CHANNELS = (0, 2)

# Per-sample geometric length ``L`` (``[B]``) that the training collate
# precomputes from each sample's unpadded rig and stores in ``y``; see
# ``_length_scale_from_cond``. Never stored in cond.npy (species entries derive
# it from ``rest_pos_ric_hml`` and ``parents`` on the fly).
REST_LENGTH_SCALE_KEY = "rest_length_scale"

# Lower bound on ``L``: a fraction of the reference skeleton's own ``L``.
# Preprocessing has already scaled every character to the reference body size
# (its extent folds in the root's elevation, which the joint spread never sees),
# so an ``L`` far below the reference means clustered joints, not a small body.
# The fraction is set so that only the few-joint effect / drifting rigs reach it;
# short-boned bodies such as fish stay above.
REST_LENGTH_SCALE_FLOOR = 0.35 * HML_REF_REST_LENGTH_SCALE

# Per-sample rest bone frames ``[B, J, 3, 3]`` and parent indices ``[B, J]``
# (-1 for a root and for padding) that the training collate precomputes from
# each sample's unpadded rig, so the training-time decode of the rotation
# channel never rebuilds them; see ``_rotation_context``. Never stored in
# cond.npy (species entries derive them from ``parents`` and the rest).
REST_BONE_FRAME_KEY = "rest_bone_frame"
PARENT_INDEX_KEY = "parent_index"
# The target's global rotations as 6d, ``[B, J, 6, T]`` (identity on padding),
# that the training loader takes from the encode and collates into ``y``, so
# the training-time decode never composes a chain; see "Rotation channel".
GLOBAL_ROTATION_KEY = "global_rot6d"

# Reference axes of ``rest_bone_frames`` in order of preference: the first one
# not within ``_TWIST_REFERENCE_MAX_COS`` of the bone direction is used.
#
# The reference is the first axis projected onto the plane normal to the bone.
# Only the root's canonical rotation depends on it (see "Rotation channel"):
# every other joint reads it as the zero of an angle about its bone, where any
# orthogonal reference gives the same angle. The field is continuous except at
# the axis' two poles; the axis points down and 30 deg forward in the sagittal
# plane and keeps a mirror pair's frames mirrored. The lateral axis is only a
# fallback inside a 0.8 deg cone around the poles.
_TWIST_REFERENCE_AXES = ((0.0, -0.8660254037844386, 0.5), (1.0, 0.0, 0.0))
_TWIST_REFERENCE_MAX_COS = 0.9999
# A subtree-weighted mean of child directions shorter than this has cancelled
# out (opposed children of equal weight) and names no direction.
_MIN_CHILD_DIRECTION_NORM = 0.3
# Rest bones shorter than this fraction of ``L`` carry no direction.
_MIN_BONE_FRAC_OF_L = 1e-3
# Rigs whose ``L`` and rest bone frames stay cached per process: every stored
# rig plus the recent augmented ones.
_RIG_GEOMETRY_CACHE_SIZE = 2048

# Channels whose std falls below this floor are treated as unit-variance so the
# encode divide never explodes (mirrors the old std_safe floor).
_STD_FLOOR = 1e-5

_POS_SLICE = slice(0, 3)
_ROT_SLICE = slice(3, 9)
# Within the rotation block of a joint with a parent: where the twist's cos and
# sin sit. The channel after them is spare (zero).
_TWIST_OFFSET = 3
# The rotation channels whose spread sets the block's std: the spare channel
# is zero on every joint but the root and would only dilute it.
# The swing of a bone within this of pointing opposite to its rest direction
# (1 + cos below it, about 0.8 deg) blends into a half turn about the frame's
# reference, so encode and decode agree on a rotation where none is shortest.
_SWING_FALLBACK_BELOW = 1e-4
# Stabilize only where near-antipodal swing creates a fast roll despite a
# slowly moving bone direction. The predicted twist is applied afterwards.
_SWING_STABILIZE_DOT = np.cos(np.deg2rad(150))
_SWING_STABILIZE_ROLL_STEP = np.deg2rad(45)
_SWING_STABILIZE_STEP_DISTANCE = 8 * np.sin(_SWING_STABILIZE_ROLL_STEP / 2) ** 2
_VEL_SLICE = slice(9, 12)
# Where the root position's statistics sit in the stat vectors, and their length.
ROOT_STAT_SLICE = slice(_VEL_SLICE.stop, _VEL_SLICE.stop + 3)


def _is_torch_tensor(value) -> bool:
    return torch is not None and torch.is_tensor(value)


_MASK_TENSOR_CACHE = {}


def _channel_mask(n_joints, n_feats, which):
    """``[J, F]`` float mask, 0 on the channels ``which`` names, 1 elsewhere:
    ``"velocity"`` is every joint's velocity block, ``"root_xz"`` the root's
    world X/Z."""
    mask = np.ones((int(n_joints), int(n_feats)), dtype=np.float32)
    if which == "velocity":
        if n_feats >= _VEL_SLICE.stop:
            mask[:, _VEL_SLICE] = 0.0
    elif n_joints > 0:
        mask[0, list(ROOT_XZ_CHANNELS)] = 0.0
    return mask


def _apply_channel_mask(feature, which):
    """``feature`` times :func:`_channel_mask`. Accepts ``[B, J, F, T]`` (torch
    or numpy) or channels-last ``[..., J, F]``; never writes the input."""
    four_d = (feature.dim() if _is_torch_tensor(feature) else np.ndim(feature)) == 4
    shape = feature.shape
    n_joints, n_feats = (shape[1], shape[2]) if four_d else (shape[-2], shape[-1])
    if _is_torch_tensor(feature):
        key = (int(n_joints), int(n_feats), which, str(feature.device), feature.dtype)
        mask = _MASK_TENSOR_CACHE.get(key)
        if mask is None:
            # These process-wide constants also serve training after inference.
            # Inference tensors cannot be saved by autograd for backward.
            with torch.inference_mode(False):
                mask = torch.as_tensor(
                    _channel_mask(n_joints, n_feats, which), device=feature.device, dtype=feature.dtype
                )
            _MASK_TENSOR_CACHE[key] = mask
        return feature * (mask.view(1, n_joints, n_feats, 1) if four_d else mask)

    out = np.asarray(feature, dtype=np.float32)
    mask = _channel_mask(n_joints, n_feats, which)
    return (out * (mask[None, :, :, None] if four_d else mask)).astype(np.float32, copy=False)


def zero_velocity(feature):
    """Zero every velocity channel (see "Velocity")."""
    return _apply_channel_mask(feature, "velocity")


def root_relative_positions(feature):
    """The all-RIC view of a working feature: the root's world X/Z zeroed, so
    every joint's position is relative to the root's XZ (see "Root"). Parent
    to child differences and per-joint heights read this view."""
    return _apply_channel_mask(feature, "root_xz")



def working_to_stored(motion, *, is_loop):
    """A working ``[T, J, F]`` clip in the stored layout, one row per frame.

    The root's position goes back to RIC (ch0/ch2 zero) and its velocity rows
    take its world steps: row ``t`` is the step from frame ``t`` to ``t + 1``,
    the terminal row a loop's wrap step, otherwise the last step repeated.
    That is the only velocity a stored-clip reader uses (the exporter
    integrates it into the trajectory, the loop detector reads its closure);
    every other joint's velocity row stays zero.
    """
    out = np.array(motion, dtype=np.float32, copy=True)
    n_frames = out.shape[0]
    if out.ndim != 3 or out.shape[-1] < _VEL_SLICE.stop or n_frames == 0:
        return out
    root = np.asarray(out[:, 0, _POS_SLICE], dtype=np.float64)
    step = np.zeros_like(root)
    step[:-1] = root[1:] - root[:-1]
    if is_loop or n_frames == 1:
        step[-1] = root[0] - root[-1]
    else:
        step[-1] = step[-2]
    out[..., _VEL_SLICE] = 0.0
    out[:, 0, _VEL_SLICE] = step.astype(np.float32)
    out[:, 0, list(ROOT_XZ_CHANNELS)] = 0.0
    return out


def rest_pos_from_cond(cond_entry, *, like=None):
    """The skeleton's physical rest-pose positions, ``[J, 3]``.

    Public: the shared skeleton geometry channel reads this same
    position channel, so it is part of the feature contract, not an internal
    helper.
    """
    if cond_entry is None:
        raise KeyError("cond_entry is required for canonical feature conversion.")

    if "rest_pos_ric_hml" in cond_entry:
        rest_pos = cond_entry["rest_pos_ric_hml"]
    elif "rest_pose_physical" in cond_entry:
        rest_pos = cond_entry["rest_pose_physical"][..., 0:3]
    elif "rest_pose" in cond_entry:
        rest_pos = cond_entry["rest_pose"][..., 0:3]
    else:
        raise KeyError(
            "cond entry is missing rest_pos_ric_hml/rest_pose_physical/rest_pose; "
            "cannot convert canonical feature space."
        )

    if _is_torch_tensor(like):
        return torch.as_tensor(rest_pos, device=like.device, dtype=like.dtype)
    if _is_torch_tensor(rest_pos):
        return rest_pos.detach().cpu().numpy()
    return np.asarray(rest_pos, dtype=np.float32)


def _length_scale_from_rest(rest_pos, parents):
    """Per-skeleton geometric length ``L`` of one rig: its tree RMS spread
    (``param_utils.rest_tree_spread``), floored at ``REST_LENGTH_SCALE_FLOOR``.

    ``rest_pos`` is ``[J, 3]`` (rows past ``len(parents)`` are padding and
    ignored). Derived purely from skeleton geometry -- no motion stats. A
    collapsed or non-finite rest lands on the floor.
    """
    return _rig_geometry(*_rig_key(rest_pos, parents))[0]


def _rig_key(rest_pos, parents):
    """Hashable ``(rest bytes, parents bytes)`` of one rig for ``_rig_geometry``:
    the unpadded rest as float64, so float32 and float64 copies of it agree."""
    if _is_torch_tensor(rest_pos):
        rest_pos = rest_pos.detach().cpu().numpy()
    parents = np.ascontiguousarray(np.asarray(parents, dtype=np.int64).reshape(-1))
    rest_pos = np.ascontiguousarray(np.asarray(rest_pos, dtype=np.float64)[:parents.size, :3])
    return rest_pos.tobytes(), parents.tobytes()


# A training sample derives its rig's geometry several times (target and
# reference encode, collate), and most samples use their species' stored rig.
@functools.lru_cache(maxsize=_RIG_GEOMETRY_CACHE_SIZE)
def _rig_geometry(rest_bytes, parents_bytes):
    """``(L, rest bone frames [J, 3, 3] read-only)`` of the rig a ``_rig_key`` names."""
    parents = np.frombuffer(parents_bytes, dtype=np.int64)
    rest_pos = np.frombuffer(rest_bytes, dtype=np.float64).reshape(parents.size, 3)
    L = rest_tree_spread(rest_pos, parents)
    L = max(L if np.isfinite(L) else 0.0, REST_LENGTH_SCALE_FLOOR)
    frames = _bone_frames(rest_pos, parents, L)
    frames.setflags(write=False)
    return L, frames


def _cached_joint_depths(parents):
    """:func:`joint_depths` of one rig's parents row, read-only, cached like
    ``_rig_geometry``."""
    parents = np.ascontiguousarray(np.asarray(parents, dtype=np.int64).reshape(-1))
    return _joint_depths_of(parents.tobytes())


@functools.lru_cache(maxsize=_RIG_GEOMETRY_CACHE_SIZE)
def _joint_depths_of(parents_bytes):
    depths = joint_depths(np.frombuffer(parents_bytes, dtype=np.int64))
    depths.setflags(write=False)
    return depths


def _spatial_L_vectors(n_feats):
    """Return a per-channel ``uses_L`` vector of length ``n_feats``.

    ``uses_L[c] == 1`` for the position group (size-dependent) and ``0``
    elsewhere (rotation is size-independent, velocity is zero). The L-scaling
    divides those channels by the per-skeleton length ``L`` (encode) /
    multiplies (decode).
    """
    uses_L = np.zeros(n_feats, dtype=np.float64)
    uses_L[_POS_SLICE] = 1.0
    return uses_L


def _length_scale_from_cond(cond_entry, *, like=None):
    """Resolve the per-skeleton length ``L`` for a cond entry / collated ``y``.

    The collate precomputes ``rest_length_scale`` (``[B]``) from each sample's
    unpadded rig, so the training aux-loss decode reads it instead of
    re-deriving it every step. Without it, ``L`` is derived from the rest
    positions and ``parents``: one rig's array gives a scalar, a collated
    per-sample list gives ``[B]`` over the padded ``[B, J, 3]`` rest.
    """
    L = cond_entry.get(REST_LENGTH_SCALE_KEY) if hasattr(cond_entry, "get") else None
    if L is not None:
        return L
    parents = cond_entry.get("parents") if hasattr(cond_entry, "get") else None
    if parents is None:
        raise KeyError(
            "cond entry is missing 'parents' (and no precomputed rest_length_scale): "
            "L is measured along the skeleton's bone tree."
        )
    rest = rest_pos_from_cond(cond_entry)
    rest = np.asarray(rest.detach().cpu() if _is_torch_tensor(rest) else rest, dtype=np.float64)
    if isinstance(parents, (list, tuple)) and len(parents) > 0 and np.ndim(parents[0]) > 0:
        rest_rows = rest if rest.ndim == 3 else np.broadcast_to(rest, (len(parents),) + rest.shape)
        L = np.array([
            _length_scale_from_rest(rest_rows[b], np.asarray(p).reshape(-1))
            for b, p in enumerate(parents)
        ])
    else:
        L = _length_scale_from_rest(rest[0] if rest.ndim == 3 else rest, parents)
    if _is_torch_tensor(like):
        return torch.as_tensor(L, device=like.device, dtype=torch.float32)
    return L


_SPATIAL_L_TENSOR_CACHE = {}


def _spatial_L_vector_tensor(n_feats, device, dtype):
    """``_spatial_L_vectors`` as a cached tensor: rebuilding it on the device on
    every decode was a blocking host copy (a stream sync) per call."""
    key = (int(n_feats), str(device), dtype)
    cached = _SPATIAL_L_TENSOR_CACHE.get(key)
    if cached is None:
        # Keep cache entries usable by autograd even when inference warms them.
        with torch.inference_mode(False):
            cached = torch.as_tensor(_spatial_L_vectors(n_feats), device=device, dtype=dtype)
        _SPATIAL_L_TENSOR_CACHE[key] = cached
    return cached


def _apply_L_scale(feature, cond_entry, inverse: bool):
    """Divide (encode) or multiply (decode) the position channels by the
    per-skeleton length ``L``. Exact inverse of itself with flipped ``inverse``.
    Rotation channels are left unchanged. ``L`` may be a scalar or ``[B]``.
    """
    L = _length_scale_from_cond(cond_entry, like=feature)

    if _is_torch_tensor(feature):
        out = feature
        ndim = out.dim()
        n_feats = out.shape[2] if ndim == 4 else out.shape[-1]
        uses_L = _spatial_L_vector_tensor(n_feats, out.device, out.dtype)
        Lt = (L if _is_torch_tensor(L) else torch.as_tensor(np.asarray(L))) \
            .to(device=out.device, dtype=out.dtype).reshape(-1)

        if ndim == 4:
            # [B, J, F, T]; L is scalar or [B].
            if Lt.numel() == 1:
                scale = (Lt ** uses_L).view(1, 1, n_feats, 1)
            else:
                scale = (Lt.view(-1, 1) ** uses_L.view(1, -1)).view(out.shape[0], 1, n_feats, 1)
        else:
            # channels on the last axis ([J, F] / [T, J, F]); L is scalar.
            if Lt.numel() != 1:
                raise ValueError(
                    f"a per-sample L of {Lt.numel()} entries needs a [B, J, F, T] feature, "
                    f"got rank {ndim}; slice the collated y per sample when decoding one."
                )
            scale = Lt[0] ** uses_L
        return out * scale if inverse else out / scale

    out = np.asarray(feature, dtype=np.float32)
    ndim = out.ndim
    n_feats = out.shape[2] if ndim == 4 else out.shape[-1]
    uses_L = _spatial_L_vectors(n_feats)
    Lnp = np.asarray(L.detach().cpu() if _is_torch_tensor(L) else L, dtype=np.float64)

    if ndim == 4:
        if Lnp.ndim == 0:
            scale = (Lnp ** uses_L).reshape(1, 1, n_feats, 1)
        else:
            scale = (Lnp.reshape(-1, 1) ** uses_L.reshape(1, -1)).reshape(out.shape[0], 1, n_feats, 1)
    else:
        scale = Lnp ** uses_L
    out = out * scale if inverse else out / scale
    return out.astype(np.float32, copy=False)


def get_canonical_global_stats(cond_entry):
    """Return ``(mean, std)`` global standardization vectors from a
    cond entry, or ``None`` when absent (cond predates the stats, e.g. tests).
    """
    if cond_entry is None:
        return None
    mean = cond_entry.get(CANONICAL_MEAN_KEY) if hasattr(cond_entry, "get") else None
    std = cond_entry.get(CANONICAL_STD_KEY) if hasattr(cond_entry, "get") else None
    if mean is None or std is None:
        return None
    return mean, std


def get_canonical_dpos_std(cond_entry):
    """The stored position-step RMS, or ``None`` when absent."""
    if cond_entry is None or not hasattr(cond_entry, "get"):
        return None
    return cond_entry.get(CANONICAL_DPOS_STD_KEY)


def set_canonical_global_stats(cond_entry, mean, std, dpos_std):
    """Store the global mean/std (see "Statistics layout") and the
    position-step RMS on a cond entry, flooring near-constant channels to unit
    std so the encode divide is safe.
    """
    mean = np.asarray(mean, dtype=np.float32).reshape(-1)
    std = np.asarray(std, dtype=np.float32).reshape(-1)
    _check_root_stats(min(mean.size, std.size))
    std = np.where(std < _STD_FLOOR, 1.0, std).astype(np.float32, copy=False)
    dpos_std = float(dpos_std)
    if not np.isfinite(dpos_std) or dpos_std < _STD_FLOOR:
        dpos_std = 1.0
    cond_entry[CANONICAL_MEAN_KEY] = mean
    cond_entry[CANONICAL_STD_KEY] = std
    cond_entry[CANONICAL_DPOS_STD_KEY] = np.float32(dpos_std)
    return cond_entry


def set_aux_loss_weights(cond_entry, dpos_weight=1.0):
    """Store a species' position-step loss weight."""
    cond_entry[DPOS_LOSS_WEIGHT_KEY] = np.float32(dpos_weight)
    return cond_entry


def _check_per_sample_stat(stat_rows: int, feature_shape):
    """A per-sample ``[B, F]`` stat must line up with a ``[B, J, F, T]`` feature.

    A ``[B, F]`` stat broadcasts silently against a single-sample ``[1, J, F, T]``
    feature (the result grows to ``B`` and ``[0]`` reads row 0's stats for
    every sample), so a row count that matches neither 1 nor the feature
    batch is an error, not a broadcast.
    """
    if len(feature_shape) != 4:
        raise ValueError(
            "per-sample [B, F] canonical stats are only supported for 4D "
            f"[B, J, F, T] features, got feature rank {len(feature_shape)}."
        )
    if stat_rows not in (1, feature_shape[0]):
        raise ValueError(
            f"per-sample canonical stats carry {stat_rows} rows but the feature batch "
            f"has {feature_shape[0]} samples; slice the collated y per sample "
            "(stats[i]) when decoding one sample out of a batch."
        )


def _view_stat_torch(stat, feature_shape, n_feats: int):
    """Shape a standardization stat tensor for broadcasting against a feature.

    ``stat`` is either 1D ``[F]`` (broadcast over the whole batch) or 2D
    ``[B, F]`` (per-sample). For a 4D ``[B, J, F, T]`` feature the result is
    ``[1, 1, F, 1]`` (1D) or ``[B, 1, F, 1]`` (per-sample). For lower-rank
    single-sample features the 1D vector broadcasts over the trailing axis as-is.
    """
    if stat.dim() >= 2:
        _check_per_sample_stat(stat.shape[0], feature_shape)
        stat2 = stat.reshape(stat.shape[0], -1)[:, :n_feats]
        return stat2.view(stat2.shape[0], 1, n_feats, 1)
    stat1 = stat.reshape(-1)[:n_feats]
    return stat1.view(1, 1, n_feats, 1) if len(feature_shape) == 4 else stat1


def _view_stat_numpy(stat, feature_shape, n_feats: int):
    """Numpy counterpart of _view_stat_torch (same 1D / per-sample contract)."""
    if stat.ndim >= 2:
        _check_per_sample_stat(stat.shape[0], feature_shape)
        stat2 = stat.reshape(stat.shape[0], -1)[:, :n_feats]
        return stat2.reshape(stat2.shape[0], 1, n_feats, 1)
    stat1 = stat.reshape(-1)[:n_feats]
    return stat1.reshape(1, 1, n_feats, 1) if len(feature_shape) == 4 else stat1


def _apply_global_stats(feature, cond_entry, inverse: bool):
    """Standardize (encode: ``(x - mean) / std``) or de-standardize
    (decode: ``x * std + mean``) every channel by the global statistics
    stored on ``cond_entry``.

    Raises if the statistics are absent. Silently skipping standardization would
    leave the features in the L-normalized space (wrong scale) without any error
    -- exactly the failure mode that produced broken inference when a caller
    passed a decode dict missing the stats. Callers must always thread the stats
    through (cond entry, or the collated ``y`` dict). The stats-free
    L-normalized space is reachable only via physical_hml_to_lnorm(), which is
    used solely to *compute* these statistics at preprocessing time.
    """
    stats = get_canonical_global_stats(cond_entry)
    if stats is None:
        raise KeyError(
            f"cond entry is missing {CANONICAL_MEAN_KEY!r}/{CANONICAL_STD_KEY!r}; "
            "cannot (de)standardize canonical features. Pass the global stats "
            "(from the cond entry or the collated y dict), or regenerate "
            "cond.npy. A freshly built new-skeleton cond copies these stats from "
            "the dataset cond.npy."
        )
    mean, std = stats

    if _is_torch_tensor(feature):
        out = feature
        ndim = out.dim()
        n_feats = out.shape[2] if ndim == 4 else out.shape[-1]
        # Stats may arrive as numpy (per-species cond entry) or as torch tensors,
        # possibly on CUDA (collated into y for the training aux-loss decode).
        # Convert without round-tripping through numpy so a CUDA tensor is safe.
        # A 1D ``[F]`` vector is broadcast over the whole batch (single-sample
        # decode). A 2D ``[B, F]`` vector is per-sample, as the collate stacks
        # each item's stats in batch order.
        mean_t = (mean if _is_torch_tensor(mean) else torch.as_tensor(np.asarray(mean, dtype=np.float32))) \
            .to(device=out.device, dtype=out.dtype)
        std_t = (std if _is_torch_tensor(std) else torch.as_tensor(np.asarray(std, dtype=np.float32))) \
            .to(device=out.device, dtype=out.dtype)
        _check_root_stats(mean_t.shape[-1])
        mean_v = _view_stat_torch(mean_t, out.shape, n_feats)
        std_v = _view_stat_torch(std_t, out.shape, n_feats)
        out = (out * std_v) + mean_v if inverse else (out - mean_v) / std_v
        root_mean = _view_root_stat(mean_t, ndim)
        root_std = _view_root_stat(std_t, ndim)
        if ndim == 4:
            root = feature[:, 0:1, _POS_SLICE]
            root = root * root_std + root_mean if inverse else (root - root_mean) / root_std
            return torch.cat([torch.cat([root, out[:, 0:1, _POS_SLICE.stop:]], dim=2), out[:, 1:]], dim=1)
        root = feature[..., 0:1, _POS_SLICE]
        root = root * root_std + root_mean if inverse else (root - root_mean) / root_std
        return torch.cat([torch.cat([root, out[..., 0:1, _POS_SLICE.stop:]], dim=-1), out[..., 1:, :]], dim=-2)

    out = np.asarray(feature, dtype=np.float32)
    ndim = out.ndim
    n_feats = out.shape[2] if ndim == 4 else out.shape[-1]
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    _check_root_stats(mean.shape[-1])
    mean_v = _view_stat_numpy(mean, out.shape, n_feats)
    std_v = _view_stat_numpy(std, out.shape, n_feats)
    result = (out * std_v) + mean_v if inverse else (out - mean_v) / std_v
    root_mean = _view_root_stat(mean, ndim)
    root_std = _view_root_stat(std, ndim)
    root = out[:, 0:1, _POS_SLICE] if ndim == 4 else out[..., 0:1, _POS_SLICE]
    root = root * root_std + root_mean if inverse else (root - root_mean) / root_std
    if ndim == 4:
        result[:, 0:1, _POS_SLICE] = root
    else:
        result[..., 0:1, _POS_SLICE] = root
    return result.astype(np.float32, copy=False)


def _check_root_stats(width):
    if width < ROOT_STAT_SLICE.stop:
        raise ValueError(
            f"canonical stats have {width} entries, the root position's sit at "
            f"{ROOT_STAT_SLICE.start}:{ROOT_STAT_SLICE.stop} (see 'Statistics layout'). "
            "Regenerate cond.npy."
        )


def _view_root_stat(stat, feature_ndim):
    """The root position's stat (``ROOT_STAT_SLICE``), shaped to broadcast
    against joint 0's position slice of a feature of rank ``feature_ndim``:
    ``[N, 1, 3, 1]`` for ``[B, J, F, T]``, ``[1, 3]`` for channels-last."""
    root = stat[..., ROOT_STAT_SLICE]
    if feature_ndim == 4:
        rows = root.reshape(-1, 3)
        return rows.reshape(rows.shape[0], 1, 3, 1)
    return root.reshape(1, 3)


_TWIST_REFERENCE_AXES_ARRAY = np.asarray(_TWIST_REFERENCE_AXES, dtype=np.float64)


def _twist_references(directions):
    """``[K, 3]`` unit twist references ``p`` for unit directions ``[K, 3]``."""
    axes = _TWIST_REFERENCE_AXES_ARRAY
    cos = directions @ axes.T
    usable = np.abs(cos) <= _TWIST_REFERENCE_MAX_COS
    # The first usable axis; the last one when none is.
    choice = np.where(usable.any(axis=1), usable.argmax(axis=1), len(axes) - 1)
    reference = axes[choice] - np.take_along_axis(cos, choice[:, None], axis=1) * directions
    return reference / np.linalg.norm(reference, axis=-1, keepdims=True)


def _frames_from_directions(directions):
    """``[K, 3, 3]`` frames with columns ``d``, twist reference ``p``, ``d x p``
    for unit directions ``[K, 3]``."""
    reference = _twist_references(directions)
    return np.stack([directions, reference, np.cross(directions, reference)], axis=-1)


def rest_bone_frames(rest_pos, parents):
    """``[J, 3, 3]`` rest bone frame ``A_j`` of every joint (see "Rotation channel").

    Column 0 is the rest bone direction ``d_j``: the mean of the directions to
    the joint's children, each weighted by the size of its subtree, so a
    mirrored pair of children cancels sideways and a chain's continuation
    outweighs a short branch. A leaf, or a joint whose children cancel out,
    takes the direction of its own bone from its parent; a joint with neither
    (a zero-length nub, a lone root) inherits its parent's frame, identity at a
    root. Column 1 is the first ``_TWIST_REFERENCE_AXES`` axis not within
    ``_TWIST_REFERENCE_MAX_COS`` of ``d_j`` (in practice always the first, see
    there), made orthogonal to it; column 2 is
    ``d_j x p_j``.

    The weights are topology and the directions are rest offsets, which a
    joint's rest frame turns rigidly -- that is what keeps the canonical
    rotation independent of the rest pose.
    """
    return _rig_geometry(*_rig_key(rest_pos, parents))[1].copy()



def _rest_directions(rest_pos, parents, length_scale, ancestors):
    """``(direction [J, 3], from_children [J], live_bone [J])`` of
    :func:`rest_bone_frames`: the subtree-weighted mean child direction where
    it does not cancel out, else the joint's own bone."""
    n_joints = parents.size
    has_parent = parents >= 0
    subtree = ancestors.sum(axis=0).astype(np.float64)

    offsets = np.zeros_like(rest_pos)
    offsets[has_parent] = rest_pos[has_parent] - rest_pos[parents[has_parent]]
    lengths = np.linalg.norm(offsets, axis=-1)
    min_len = _MIN_BONE_FRAC_OF_L * length_scale
    live_bone = has_parent & (lengths > min_len)
    unit = np.zeros_like(offsets)
    unit[live_bone] = offsets[live_bone] / lengths[live_bone, None]

    weighted = np.zeros_like(offsets)
    weight = np.zeros(n_joints, dtype=np.float64)
    live = np.flatnonzero(live_bone)
    np.add.at(weighted, parents[live], subtree[live, None] * unit[live])
    np.add.at(weight, parents[live], subtree[live])

    mean = np.divide(weighted, weight[:, None], out=np.zeros_like(weighted), where=weight[:, None] > 0.0)
    mean_norm = np.linalg.norm(mean, axis=-1)
    from_children = (weight > 0.0) & (mean_norm >= _MIN_CHILD_DIRECTION_NORM)
    direction = np.where(
        from_children[:, None], mean / np.maximum(mean_norm, _MIN_CHILD_DIRECTION_NORM)[:, None], unit
    )
    return direction, from_children, live_bone


def _bone_frames(rest_pos, parents, length_scale):
    """:func:`rest_bone_frames` of an unpadded float64 rest whose ``L`` is known."""
    n_joints = parents.size
    ancestors, depths = ancestor_matrix(parents)
    direction, from_children, live_bone = _rest_directions(rest_pos, parents, length_scale, ancestors)
    has_direction = from_children | live_bone
    own = np.repeat(np.eye(3)[None], n_joints, axis=0)
    own[has_direction] = _frames_from_directions(direction[has_direction])

    # A joint without a direction takes the frame of its deepest ancestor that
    # has one, identity when none does.
    holders = ancestors & has_direction[None, :]
    source = np.where(holders, depths[None, :], -1).argmax(axis=1)
    frames = np.where(holders.any(axis=1)[:, None, None], own[source], np.eye(3))
    return frames.astype(np.float32)


def padded_rotation_context(rest_pos, parents, n_slots):
    """``(frames [n_slots, 3, 3], parent_index [n_slots])`` of one rig.

    Slots past the rig's joints are padding: identity frame, parent -1.
    """
    parents = np.asarray(parents, dtype=np.int64).reshape(-1)
    n_joints = parents.size
    if n_joints > n_slots:
        raise ValueError(f"rig has {n_joints} joints but the feature has {n_slots} slots.")
    frames = np.repeat(np.eye(3, dtype=np.float32)[None], n_slots, axis=0)
    frames[:n_joints] = rest_bone_frames(rest_pos, parents)
    parent_index = np.full(n_slots, -1, dtype=np.int64)
    parent_index[:n_joints] = parents
    return frames, parent_index


def _rotation_context(cond_entry, like, n_joints):
    """Rest bone frames ``[N, J, 3, 3]`` and parent indices ``[N, J]`` for a
    feature with ``n_joints`` slots, numpy or tensors on ``like``'s device.

    Reads the collate's ``REST_BONE_FRAME_KEY`` / ``PARENT_INDEX_KEY`` when
    present. Otherwise ``parents`` is either one rig's array (a cond entry,
    ``N == 1``) or a collated per-sample list over a padded ``[B, J, 3]`` rest.
    """
    getter = cond_entry.get if hasattr(cond_entry, "get") else (lambda key: None)
    frames, parent_index = getter(REST_BONE_FRAME_KEY), getter(PARENT_INDEX_KEY)
    if frames is None or parent_index is None:
        parents = getter("parents")
        if parents is None:
            raise KeyError(
                "cond entry is missing 'parents': the canonical rotation channel is "
                "read against each joint's parent and needs the skeleton's chain."
            )
        rest = rest_pos_from_cond(cond_entry)
        rest = np.asarray(rest.detach().cpu() if _is_torch_tensor(rest) else rest, dtype=np.float32)
        if isinstance(parents, (list, tuple)) and len(parents) > 0 and np.ndim(parents[0]) > 0:
            rest_rows = rest if rest.ndim == 3 else np.broadcast_to(rest, (len(parents),) + rest.shape)
            pairs = [
                padded_rotation_context(rest_rows[b], np.asarray(p).reshape(-1), n_joints)
                for b, p in enumerate(parents)
            ]
            frames = np.stack([pair[0] for pair in pairs])
            parent_index = np.stack([pair[1] for pair in pairs])
        else:
            frames, parent_index = padded_rotation_context(
                rest[0] if rest.ndim == 3 else rest, parents, n_joints
            )

    if _is_torch_tensor(like):
        frames = torch.as_tensor(frames).to(device=like.device, dtype=like.dtype)
        parent_index = torch.as_tensor(parent_index).to(device=like.device, dtype=torch.long)
        if frames.dim() == 3:
            frames, parent_index = frames.unsqueeze(0), parent_index.reshape(1, -1)
        return frames[:, :n_joints], parent_index[:, :n_joints]
    if _is_torch_tensor(frames):
        frames, parent_index = frames.detach().cpu().numpy(), parent_index.detach().cpu().numpy()
    frames = np.asarray(frames, dtype=np.float64)
    parent_index = np.asarray(parent_index, dtype=np.int64)
    if frames.ndim == 3:
        frames, parent_index = frames[None], parent_index.reshape(1, -1)
    return frames[:, :n_joints], parent_index[:, :n_joints]


def _rotation_view(feature):
    """The rotation channels of any feature rank as ``[N, T, J, 6]``."""
    ndim = feature.dim() if _is_torch_tensor(feature) else feature.ndim
    if ndim == 4:
        rot = feature[:, :, _ROT_SLICE, :]
        return rot.permute(0, 3, 1, 2) if _is_torch_tensor(rot) else rot.transpose(0, 3, 1, 2)
    if ndim == 3:
        return feature[None, :, :, _ROT_SLICE]
    if ndim == 2:
        return feature[None, None, :, _ROT_SLICE]
    raise ValueError(f"Unsupported feature rank {ndim} for canonical conversion.")


def _write_rotation_view(out, rot6d):
    """Inverse of ``_rotation_view``: store ``[N, T, J, 6]`` back into ``out``."""
    ndim = out.dim() if _is_torch_tensor(out) else out.ndim
    if ndim == 4:
        out[:, :, _ROT_SLICE, :] = rot6d.permute(0, 2, 3, 1) if _is_torch_tensor(rot6d) \
            else rot6d.transpose(0, 2, 3, 1)
    elif ndim == 3:
        out[..., _ROT_SLICE] = rot6d[0]
    else:
        out[..., _ROT_SLICE] = rot6d[0, 0]
    return out


def _gather_parent(matrices, parent_index):
    """``matrices[n, t, parent_index[n, j]]`` of ``[N, T, J, 3, 3]`` matrices; a
    root slot reads itself."""
    if _is_torch_tensor(matrices):
        own = torch.arange(parent_index.shape[1], device=parent_index.device).expand_as(parent_index)
        index = torch.where(parent_index >= 0, parent_index, own)
        n_batch = max(matrices.shape[0], index.shape[0])
        index = index.expand(n_batch, -1).reshape(n_batch, 1, -1, 1, 1)
        index = index.expand(-1, matrices.shape[1], -1, 3, 3)
        return torch.gather(matrices.expand(n_batch, -1, -1, -1, -1), 2, index)
    own = np.arange(parent_index.shape[1])[None]
    index = np.where(parent_index >= 0, parent_index, own)
    return np.take_along_axis(matrices, index[:, None, :, None, None], axis=2)


def _dot(a, b):
    """``sum(a * b)`` over the last axis, kept as a length-1 axis."""
    product = a * b
    return product.sum(dim=-1, keepdim=True) if _is_torch_tensor(product) else product.sum(axis=-1, keepdims=True)


def _cross(a, b):
    if _is_torch_tensor(a) or _is_torch_tensor(b):
        return torch.linalg.cross(a, b, dim=-1)
    return np.cross(a, b)


def _stack_last(parts):
    return torch.stack(parts, dim=-1) if _is_torch_tensor(parts[0]) else np.stack(parts, axis=-1)


def _cat_last(parts):
    return torch.cat(parts, dim=-1) if _is_torch_tensor(parts[0]) else np.concatenate(parts, axis=-1)


def _transpose(matrices):
    return matrices.transpose(-1, -2) if _is_torch_tensor(matrices) else np.swapaxes(matrices, -1, -2)


def _where(condition, a, b):
    return torch.where(condition, a, b) if _is_torch_tensor(a) else np.where(condition, a, b)


def _swing_matrices(source, target, fallback):
    """``[..., 3, 3]`` shortest rotations taking the unit ``source`` onto the
    unit ``target`` (``[..., 3]``, broadcast against each other).

    Built from the quaternion ``(1 + s.t, s x t)``, which vanishes where the
    two are opposite and no rotation is the shortest. Within
    ``_SWING_FALLBACK_BELOW`` of there it blends into a half turn about
    ``fallback`` (unit, orthogonal to ``source``), so the result is a rotation
    everywhere and encode and decode read the same one. A ``target`` shorter
    than a unit vector (a degenerate decoded direction) swings less; a zero
    one not at all.
    """
    if _is_torch_tensor(target) or _is_torch_tensor(source):
        return _swing_matrices_torch(source, target, fallback)
    w = 1.0 + _dot(source, target)
    excess = np.maximum(_SWING_FALLBACK_BELOW - w, 0.0)
    xyz = _cross(source, target) + excess * fallback
    norm = np.sqrt(np.maximum(w * w + _dot(xyz, xyz), 1e-24))
    w, xyz = (w / norm)[..., 0], xyz / norm
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    flat = _stack_last([
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    ])
    return flat.reshape(tuple(flat.shape[:-1]) + (3, 3))


def _swing_matrices_torch(source, target, fallback):
    """:func:`_swing_matrices` on tensors, with fewer kernels: the unit
    quaternion ``(w, v)`` becomes ``(2w^2 - 1) I + 2 v v^T + 2w [v]x``, the
    same matrix as the per-entry form. The chain decode calls it once per
    depth level, where kernel launches, not arithmetic, set the cost."""
    like = target if _is_torch_tensor(target) else source
    source, target, fallback = (torch.as_tensor(x, device=like.device, dtype=like.dtype)
                                for x in (source, target, fallback))
    w = 1.0 + (source * target).sum(dim=-1, keepdim=True)
    excess = (_SWING_FALLBACK_BELOW - w).clamp(min=0.0)
    quat = torch.cat([w, torch.linalg.cross(source, target, dim=-1) + excess * fallback], dim=-1)
    quat = quat * quat.square().sum(dim=-1, keepdim=True).clamp(min=1e-24).rsqrt()
    w, v = quat[..., 0, None, None], quat[..., 1:]
    eye = torch.eye(3, device=quat.device, dtype=quat.dtype)
    # (v x e_i) is column i of [v]x.
    skew = torch.linalg.cross(v[..., None, :].expand(*v.shape[:-1], 3, 3),
                              eye.expand(*v.shape[:-1], 3, 3), dim=-1).transpose(-1, -2)
    return (2.0 * w * w - 1.0) * eye + 2.0 * v[..., :, None] * v[..., None, :] + 2.0 * w * skew


def _compose_rotation_chain_torch(root_global, direction, twist, frames, parent_index):
    """``(local, global)`` rotations of :func:`decode_rotations`' composed
    chain on tensors. Everything a level does not change (the twisted rest
    frame, the parent gather index, the depth masks) is built once; each
    level then costs one gather, one swing and three products."""
    depths = np.stack([_cached_joint_depths(row) for row in parent_index.detach().cpu().numpy()])
    local = global_rot = root_global
    max_depth = int(depths.max(initial=0))
    if max_depth == 0:
        return local, global_rot
    d, p, n = frames[..., 0], frames[..., 1], frames[..., 2]
    cos, sin = twist[..., 0:1], twist[..., 1:2]
    # Twist(d, phi) @ A @ A^T, the swing's right factor in _joint_local_rotations.
    twisted = torch.stack([d.expand_as(direction), cos * p + sin * n, cos * n - sin * p], dim=-1) \
        @ frames.transpose(-1, -2)
    n_batch, n_frames, n_joints = root_global.shape[:3]
    own = torch.arange(n_joints, device=parent_index.device).expand_as(parent_index)
    index = torch.where(parent_index >= 0, parent_index, own).expand(n_batch, -1)
    index = index[:, None, :, None, None].expand(-1, n_frames, -1, 3, 3)
    depth = torch.as_tensor(depths, device=root_global.device)[:, None, :, None, None]
    for level in range(1, max_depth + 1):
        parent_global = global_rot.gather(2, index)
        # (G_p^T u)_a = sum_b u_b G_p[b, a]
        local_direction = (direction[..., None, :] @ parent_global)[..., 0, :]
        level_local = _swing_matrices_torch(d, local_direction, p) @ twisted
        at_level = depth == level
        local = torch.where(at_level, level_local, local)
        global_rot = torch.where(at_level, parent_global @ level_local, global_rot)
    return local, global_rot




def _unit_direction_and_twist(channel):
    """The world bone direction ``[..., 3]`` and the twist's ``(cos, sin)``
    ``[..., 2]`` of a decoded rotation ``channel``, each brought to unit
    length. A vanishing twist reads as none; a vanishing direction stays short
    and swings its bone less (``_swing_matrices``)."""
    direction = channel[..., 0:3]
    twist = channel[..., _TWIST_OFFSET:_TWIST_OFFSET + 2]
    if _is_torch_tensor(channel):
        direction = torch.nn.functional.normalize(direction, dim=-1, eps=1e-6)
        norm = torch.linalg.vector_norm(twist, dim=-1, keepdim=True)
        untwisted = twist.new_tensor([1.0, 0.0]).expand_as(twist)
        twist = torch.where(norm > 1e-6, twist / norm.clamp(min=1e-6), untwisted)
        return direction, twist
    direction = direction / np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-6)
    norm = np.linalg.norm(twist, axis=-1, keepdims=True)
    untwisted = np.broadcast_to(np.array([1.0, 0.0]), twist.shape)
    twist = np.where(norm > 1e-6, twist / np.maximum(norm, 1e-6), untwisted)
    return direction, twist


def _stabilize_swings(swing, direction, rest_direction, reference, parent_global,
                      twisted_frame, at_level, is_loop):
    """Remove fast roll from shortest-arc swings near their antipode.

    Parallel transport the incoming reference along the predicted directions,
    spreading the remaining roll to meet the original outgoing reference.
    The two anchors and all frames outside the affected interval stay intact.
    """
    near_opposite = _dot(rest_direction, direction)[..., 0] < _SWING_STABILIZE_DOT
    near_opposite &= at_level[:, None, :]
    for row, joint in np.argwhere(near_opposite.any(axis=1)):
        near = near_opposite[row, :, joint]
        stable = np.flatnonzero(~near)
        if stable.size == 0:
            continue
        order = np.arange(len(near))
        if is_loop:
            # Put a stable frame at both ends, including a possible seam interval.
            order = (np.arange(len(near) + 1) + stable[0]) % len(near)
        boundaries = np.flatnonzero(np.diff(near[order], prepend=False, append=False))
        for start, stop in boundaries.reshape(-1, 2):
            if start == 0 or stop == len(order):
                continue
            indices = order[start - 1:stop + 1]
            axis = direction[row, indices, joint]
            # Transport only along a well-resolved direction path.
            if not np.allclose(_dot(axis, axis), 1.0, rtol=0, atol=1e-6) or np.any(
                _dot(axis[:-1], axis[1:]) < 0.9
            ):
                continue
            original = swing[row, indices, joint]
            # Swing's action on the rest reference, perpendicular to the bone.
            rig = 0 if reference.shape[0] == 1 else row
            rest_axis = rest_direction[rig, 0, joint]
            rest_side = reference[rig, 0, joint]
            side = original @ rest_side
            side -= _dot(side, axis) * axis
            side /= np.linalg.norm(side, axis=-1, keepdims=True)
            transport = _swing_matrices(axis[:-1], axis[1:], side[:-1])
            previous = (transport @ side[:-1, :, None])[..., 0]
            roll_step = np.arctan2(
                _dot(axis[1:], _cross(previous, side[1:])),
                _dot(previous, side[1:]),
            )
            if np.max(np.abs(roll_step)) <= _SWING_STABILIZE_ROLL_STEP:
                continue

            carried = side.copy()
            for frame, step in enumerate(transport, start=1):
                carried[frame] = step @ carried[frame - 1]
            residual = np.arctan2(
                np.dot(axis[-1], np.cross(carried[-1], side[-1])),
                np.dot(carried[-1], side[-1]),
            )
            phase = np.linspace(0, residual, len(indices))[1:-1, None]
            axis = axis[1:-1]
            carried = carried[1:-1]
            new_side = np.cos(phase) * carried + np.sin(phase) * _cross(axis, carried)
            rest_frame = _stack_last([rest_axis, rest_side, _cross(rest_axis, rest_side)])
            new_frame = _stack_last([axis, new_side, _cross(axis, new_side)])
            candidate = original.copy()
            candidate[1:-1] = new_frame @ _transpose(rest_frame)
            parent = parent_global[row, indices, joint]
            twisted = twisted_frame[row, indices, joint]
            # Twist or parent motion can already cancel the fast swing roll.
            # Squared Frobenius distance between rotations is 8 sin²(angle / 2).
            before = np.square(np.diff(parent @ original @ twisted, axis=0)).sum(axis=(-2, -1))
            after = np.square(np.diff(parent @ candidate @ twisted, axis=0)).sum(axis=(-2, -1))
            jump = before > _SWING_STABILIZE_STEP_DISTANCE
            if jump.any() and after.max() < before.max() and np.all(
                after[~jump] <= _SWING_STABILIZE_STEP_DISTANCE
            ):
                swing[row, indices[1:-1], joint] = candidate[1:-1]
    return swing


def _joint_local_rotations(parent_global, direction, twist, frames, *, at_level=None,
                           swing_loop=None):
    """``[N, T, J, 3, 3]`` local rotations ``Swing(d -> G_p^T u) @ Twist(d, phi)``
    of joints whose parents' global rotations are ``parent_global``."""
    d, p, n = frames[..., 0], frames[..., 1], frames[..., 2]
    # (G_p^T u)_a = sum_b u_b G_p[b, a]
    local_direction = (direction[..., None, :] @ parent_global)[..., 0, :]
    swing = _swing_matrices(d, local_direction, p)
    cos, sin = twist[..., 0:1], twist[..., 1:2]
    if _is_torch_tensor(local_direction):
        rest_direction = d.expand_as(local_direction)
    else:
        rest_direction = np.broadcast_to(d, local_direction.shape)
    # Twist(d, phi) @ A: the frame rolled about its own bone.
    twisted_frame = _stack_last([rest_direction, cos * p + sin * n, cos * n - sin * p])
    if swing_loop is not None:
        swing = _stabilize_swings(swing, local_direction, d, p, parent_global,
                                  twisted_frame, at_level, swing_loop)
    return swing @ twisted_frame @ _transpose(frames)


def decode_rotations(channel, frames, parent_index, teacher_global=None, *, swing_loop=None):
    """``(local, global)`` rotations ``[N, T, J, 3, 3]`` of a canonical rotation
    ``channel`` ``[N, T, J, 6]``.

    A joint's rotation is read against its parent's global one. With
    ``teacher_global`` (``[N, T, J, 3, 3]``, a reference motion's global
    rotations) every joint reads that motion's parent, in one parallel step;
    otherwise the chain is composed, one step per depth.
    """
    from mcx_diffusion.utils.rotation_conversions import rotation_6d_to_matrix_np, rotation_6d_to_matrix_safe

    is_torch = _is_torch_tensor(channel)
    if is_torch:
        channel = torch.nan_to_num(channel)
        root_global = rotation_6d_to_matrix_safe(channel) @ _transpose(frames)
    else:
        aligned = rotation_6d_to_matrix_np(channel)
        if swing_loop is not None:
            # Keep cross-skeleton inference's fallback for degenerate root axes.
            root_slots = np.broadcast_to(parent_index < 0, (channel.shape[0], channel.shape[2]))
            rows, joints = np.nonzero(root_slots)
            aligned[rows, :, joints] = rotation_6d_to_matrix_safe(
                torch.from_numpy(channel[rows, :, joints])).numpy()
        root_global = aligned @ _transpose(frames)
    direction, twist = _unit_direction_and_twist(channel)
    is_root = (parent_index < 0)[:, None, :, None, None]

    if teacher_global is not None:
        if tuple(teacher_global.shape[1:]) != tuple(root_global.shape[1:]) \
                or teacher_global.shape[0] not in (1, root_global.shape[0]):
            raise ValueError(
                f"teacher global rotations {tuple(teacher_global.shape)} do not match the "
                f"feature's {tuple(root_global.shape)} ([N, T, J, 3, 3])."
            )
        parent_global = _gather_parent(teacher_global, parent_index)
        local = _joint_local_rotations(parent_global, direction, twist, frames)
        return _where(is_root, root_global, local), _where(is_root, root_global, parent_global @ local)

    if is_torch:
        if swing_loop is not None:
            raise ValueError("Swing stabilization requires NumPy input")
        return _compose_rotation_chain_torch(root_global, direction, twist, frames, parent_index)
    depths = np.stack([_cached_joint_depths(row) for row in parent_index])
    local = global_rot = root_global
    for level in range(1, int(depths.max(initial=0)) + 1):
        at_level = (depths == level)[:, None, :, None, None]
        parent_global = _gather_parent(global_rot, parent_index)
        level_local = _joint_local_rotations(
            parent_global, direction, twist, frames, at_level=depths == level, swing_loop=swing_loop)
        local = _where(at_level, level_local, local)
        global_rot = _where(at_level, parent_global @ level_local, global_rot)
    return local, global_rot


def _six_d(matrices):
    """The first two columns of rotation ``matrices`` as ``[..., 6]``."""
    return _cat_last([matrices[..., :, 0], matrices[..., :, 1]])


def _rotation_channel_inputs(feature, cond_entry):
    """``(copy of feature, rotation channels [N, T, J, 6], frames [N, 1, J, 3, 3],
    parent_index)``; the last three ``None`` for a feature without rotation
    channels."""
    is_torch = _is_torch_tensor(feature)
    out = feature.clone() if is_torch else np.asarray(feature, dtype=np.float32).copy()
    n_feats = out.shape[2] if out.ndim == 4 else out.shape[-1]
    if n_feats < _ROT_SLICE.stop:
        return out, None, None, None
    # A copy, not a view: ``out`` is written in place afterwards, and the
    # rotation conversion keeps its input for the backward pass.
    rot6d = _rotation_view(out)
    rot6d = rot6d.clone() if is_torch else rot6d.astype(np.float64)
    frames, parent_index = _rotation_context(cond_entry, out, rot6d.shape[2])
    if frames.shape[0] not in (1, rot6d.shape[0]):
        raise ValueError(
            f"rotation context has {frames.shape[0]} rigs but the feature batch has "
            f"{rot6d.shape[0]} samples; slice the collated y per sample when decoding one."
        )
    return out, rot6d, frames[:, None], parent_index


def _store_rotation_channel(out, channel):
    channel = channel.to(out.dtype) if _is_torch_tensor(channel) else channel.astype(np.float32)
    return _write_rotation_view(out, channel)



def _decode_rotation_channel(feature, cond_entry, teacher_global=None, *, swing_loop=None):
    """The canonical rotation channel -> physical local rotations. Returns the
    decoded feature and its global rotations ``[N, T, J, 3, 3]`` (``None`` for a
    feature without rotation channels); see :func:`decode_rotations`."""
    out, rot6d, frames, parent_index = _rotation_channel_inputs(feature, cond_entry)
    if rot6d is None:
        return out, None
    local, global_rot = decode_rotations(rot6d, frames, parent_index, teacher_global,
                                        swing_loop=swing_loop)
    return _store_rotation_channel(out, _six_d(local)), global_rot



def rest_rotation_channel(rest_pos, parents):
    """``[J, 6]`` canonical rotation channel of the rest pose itself, before
    standardization: ``[d_j, 1, 0, 0]`` on a joint with a parent, the 6d of
    ``A_0`` on the root (see "Rotation channel"). It is what the model has to
    write on a clip that holds the rest, and the model is given it."""
    parents = np.asarray(parents, dtype=np.int64).reshape(-1)
    frames = rest_bone_frames(rest_pos, parents)
    channel = np.zeros((parents.size, _ROT_SLICE.stop - _ROT_SLICE.start), dtype=np.float32)
    channel[:, 0:3] = frames[:, :, 0]
    channel[:, _TWIST_OFFSET] = 1.0
    root = parents < 0
    channel[root, 3:6] = frames[root, :, 1]
    return channel




def canonical_to_physical_hml(feature, cond_entry, *, return_global_rotations=False,
                              teacher_global_rotations=None, swing_loop=None):
    """Decode canonical model features back to working-layout physical features.

    Decode order (inverse of encode on every kept channel): de-standardize by
    the global mean/std, multiply the position channels by ``L``, then turn the
    rotation channel back into local rotations against ``cond_entry``'s own
    rest. The velocity channels come back as zero; :func:`working_to_stored`
    writes the stored layout.

    A joint's rotation is read against its parent's global rotation, so the
    decode composes each chain, one step per depth. With
    ``teacher_global_rotations`` (``[N, T, J, 3, 3]``, the global rotations of
    a reference motion on the same rig) every joint reads the reference's
    parent instead and the decode is one parallel step: exact for the
    reference motion itself, and for another motion each joint's own swing and
    twist error against a correct parent (:func:`decode_training_pair`).

    With ``return_global_rotations=True``, also return the decoded global
    rotation matrices ``[N, T, J, 3, 3]``.

    On the NumPy inference path, set ``swing_loop`` to the clip's loop flag to
    stabilize fast swing roll near the antipode. The default keeps pointwise
    decoding for round trips and training.
    """
    if swing_loop is not None and (_is_torch_tensor(feature) or teacher_global_rotations is not None):
        raise ValueError("Swing stabilization requires NumPy input and a predicted parent chain")
    lnorm = _apply_global_stats(feature, cond_entry, inverse=True)
    unscaled = _apply_L_scale(lnorm, cond_entry, inverse=True)
    decoded, global_rot = _decode_rotation_channel(unscaled, cond_entry, teacher_global_rotations,
                                                   swing_loop=swing_loop)
    if return_global_rotations:
        if global_rot is None:
            raise ValueError("return_global_rotations requires rotation channels")
        return zero_velocity(decoded), global_rot
    return zero_velocity(decoded)








def _is_other_feature_space(cond_entry):
    actual = cond_entry.get("feature_space")
    return actual is not None and actual != CANONICAL_FEATURE_SPACE


def mark_canonical_cond_entry(cond_entry, *, restamp=False):
    """Stamp ``cond_entry`` with the current feature space and derive its rest
    geometry.

    An entry built in another feature space carries stats measured in that
    space, and the model would be trained or decoded with them silently. Such an
    entry raises, unless ``restamp`` is set by a writer that re-measures the
    stats afterwards: the stale space-bound keys are then dropped so none of them
    survive under the new stamp.
    """
    if _is_other_feature_space(cond_entry):
        if not restamp:
            raise ValueError(
                f"cond entry was built in feature_space={cond_entry['feature_space']!r}, the code expects "
                f"{CANONICAL_FEATURE_SPACE!r}; its canonical stats belong to the old space. "
                "Re-run skeleton preprocessing with "
                "the inference assets of this checkpoint."
            )
        for key in _FEATURE_SPACE_BOUND_KEYS:
            cond_entry.pop(key, None)
    cond_entry["feature_space"] = CANONICAL_FEATURE_SPACE
    cond_entry["physical_feature_space"] = PHYSICAL_FEATURE_SPACE
    if "rest_pose" in cond_entry:
        cond_entry["rest_pose"] = np.asarray(cond_entry["rest_pose"], dtype=np.float32)
        cond_entry["rest_pos_ric_hml"] = cond_entry["rest_pose"][:, 0:3].astype(np.float32, copy=True)
    return cond_entry

