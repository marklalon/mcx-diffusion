"""Animation export to GLB with the native Python glTF writer."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor

from mcx_diffusion.data.joint_name_canonical import refresh_joint_metadata_in_object_cond
from .rotation_numpy import (
    quat_conjugate_wxyz_np,
    quat_multiply_wxyz_np,
    quat_rotate_wxyz_np,
)


__all__ = [
    "animation_to_exporter_inputs",
    "AnimationExporter",
]


def _build_canonical_name_variants(
    joint_names: list[str],
    parents: np.ndarray,
    offsets: np.ndarray,
    *,
    log_hint: str,
) -> tuple[list[str], list[str]]:
    """Derive canonical joint names from raw skeleton data.

    Returns ``(match_names, bvh_names)``:

    * ``match_names`` — ``canonical_joint_names`` (e.g. ``"Tail 01"``), the
      names identifying the same joints in an export template.
    * ``bvh_names`` — ``canonical_bvh_joint_names`` (e.g. ``"Tail01"``), the
      BVH-compatible variant used to name the exported GLB's bones so the GLB
      and the processed BVH share one joint-name set.

    *log_hint* is only used in error messages to identify which skeleton
    failed to canonicalize; it does not affect the matching logic.
    """
    object_cond = {
        "object_type": log_hint,
        "joints_names": list(joint_names),
        "parents": np.asarray(parents, dtype=np.int32),
        "offsets": np.asarray(offsets, dtype=np.float64),
    }
    refresh_joint_metadata_in_object_cond(object_cond)
    match_names = object_cond.get("canonical_joint_names")
    bvh_names = object_cond.get("canonical_bvh_joint_names")
    if match_names is None or bvh_names is None:
        raise ValueError(
            f"Unable to derive canonical joint names ({log_hint})"
        )
    match_names = list(match_names)
    bvh_names = list(bvh_names)
    if len(match_names) != len(joint_names) or len(bvh_names) != len(joint_names):
        raise ValueError(
            f"Derived canonical joint name length mismatch ({log_hint}): "
            f"match={len(match_names)} bvh={len(bvh_names)} vs {len(joint_names)}"
        )
    return match_names, bvh_names


def animation_to_exporter_inputs(animation, skeleton) -> tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
    """Convert motion_lib Animation local transforms into exporter inputs.

    ``GLB.load`` returns per-joint total local transforms:
        local_rot_total = animation.rotations
        local_pos_total = animation.positions

    ``AnimationExporter`` expects those same transforms split into:
      - ``joint_rotations``: animated local rotation after removing each joint's
        static ``rest_rotation``
      - ``root_translation``: extra world-space wrapper translation applied
        before the root joint's static rest offset
      - ``bone_translations``: Blender pose-bone ``location`` channels for
        non-root joints, expressed in the joint's rest-rotated local basis
    """
    joint_count = len(skeleton.bones)
    if animation.shape[1] != joint_count:
        raise ValueError(
            f"Animation joint count {animation.shape[1]} does not match skeleton joint count {joint_count}"
        )

    total_rotations_np = np.asarray(animation.rotations.qs, dtype=np.float64)
    total_positions_np = np.asarray(animation.positions, dtype=np.float64)
    frame_count = total_rotations_np.shape[0]

    rest_offsets_np = np.empty((joint_count, 3), dtype=np.float64)
    rest_rotations_np = np.empty((joint_count, 4), dtype=np.float64)
    for bone in skeleton.bones:
        rest_offsets_np[bone.id] = bone.rest_offset.detach().cpu().to(torch.float64).numpy()
        rest_rotations_np[bone.id] = bone.rest_rotation.detach().cpu().to(torch.float64).numpy()

    pose_rotations_np = np.empty_like(total_rotations_np)
    pose_translations_np = np.zeros_like(total_positions_np)
    for joint_idx in range(joint_count):
        rest_q = np.repeat(rest_rotations_np[joint_idx:joint_idx + 1], frame_count, axis=0)
        rest_q_conj = quat_conjugate_wxyz_np(rest_q)
        pose_rotations_np[:, joint_idx, :] = quat_multiply_wxyz_np(
            rest_q_conj,
            total_rotations_np[:, joint_idx, :],
        )
        if joint_idx == 0:
            continue
        pose_translations_np[:, joint_idx, :] = quat_rotate_wxyz_np(
            rest_q_conj,
            total_positions_np[:, joint_idx, :] - rest_offsets_np[joint_idx:joint_idx + 1, :],
        )

    root_translation_np = total_positions_np[:, 0, :] - rest_offsets_np[0:1, :]
    root_rotation_np = np.zeros((frame_count, 4), dtype=np.float32)
    root_rotation_np[:, 0] = 1.0

    joint_rotations = torch.from_numpy(pose_rotations_np.astype(np.float32, copy=False))
    root_translation = torch.from_numpy(root_translation_np.astype(np.float32, copy=False))
    root_rotation = torch.from_numpy(root_rotation_np)

    if joint_count > 1 and np.any(np.abs(pose_translations_np[:, 1:, :]) > 1e-6):
        bone_translations = torch.from_numpy(pose_translations_np.astype(np.float32, copy=False))
    else:
        bone_translations = None

    return joint_rotations, root_translation, root_rotation, bone_translations


class AnimationExporter:
    """Export optimised joint rotations to GLB."""

    def __init__(self, skeleton, fps: float = 30.0):
        self.skeleton = skeleton
        self.fps      = fps

        # Defensive: ensure skeleton.bones list index == bone.id
        # (Silent index mismatch would cause completely wrong exports.)
        for idx, b in enumerate(self.skeleton.bones):
            assert b.id == idx, (
                f"skeleton.bones[{idx}].id must equal {idx}, got {b.id}. "
                "The exporter indexes by list position but reads bone.id — "
                "a mismatch will produce silently corrupted output."
            )

    # ------------------------------------------------------------------
    # GLB export (native Python)
    # ------------------------------------------------------------------

    def export_glb(
        self,
        joint_rotations: Tensor,
        root_translation: Tensor,
        root_rotation: Tensor,
        output_path: str,
        mesh_path: Optional[str] = None,
        bone_translations: Optional[Tensor] = None,
        rotation_channel_mask: Optional[Tensor | np.ndarray] = None,
        global_similarity: Optional[tuple[float | None, Optional[np.ndarray]]] = None,
        use_image_search: bool = False,
        export_mesh: bool = True,
        rename_bones_to_canonical: bool = False,
        prune_unmapped_bones: bool = False,
    ) -> None:
        """Write skeleton/skinned GLB without importing or calling Blender.

        ``joint_rotations`` are WXYZ pose rotations (F,J,4); ``root_translation``
        (F,3) and ``root_rotation`` (F,4) form an extra world-space wrapper.
        Optional ``bone_translations`` (F,J,3) use rest-local pose-bone axes.
        ``rotation_channel_mask`` (J,) leaves masked joints at rest rotation.

        ``mesh_path`` accepts GLB/GLTF templates. Without one a new skeleton is
        written. ``export_mesh=False`` omits geometry and image payloads while
        retaining the template's rig. Mesh primitives, materials, textures and
        inverse bind matrices retain their source coordinate system and bytes.

        Templates must describe the same skeleton (raw or canonical joint names,
        matching hierarchy and bind positions). Cross-skeleton motion transfer
        belongs to the autoencoder. ``global_similarity`` applies the HML forward
        scale and WXYZ rotation to the rig. ``prune_unmapped_bones`` removes
        template-only bones and merges their skin weights into kept ancestors.
        ``rename_bones_to_canonical`` changes node names without changing skin
        indices.
        Fractional FPS is preserved.

        ``use_image_search`` is accepted for call compatibility; GLB/GLTF image
        resources are embedded directly.
        """
        arguments = dict(locals())
        arguments.pop('self')
        from .native_glb_export import export
        return export(self, **arguments)
