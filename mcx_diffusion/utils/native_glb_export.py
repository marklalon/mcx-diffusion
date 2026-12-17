"""Same-skeleton pose baking for the native GLB writer."""
from __future__ import annotations

import numpy as np

from mcx_diffusion.motion_lib import GLB
from mcx_diffusion.motion_lib.Animation import Animation
from mcx_diffusion.motion_lib.Quaternions import Quaternions
from mcx_diffusion.motion_lib.glb_writer import write_template
from .kinematics_numpy import _batch_internal_pose_fk_np, batch_forward_kinematics_np
from .rotation_numpy import (
    quat_conjugate_wxyz_np, quat_multiply_wxyz_np, quat_rotate_wxyz_np,
)


def _array(value):
    return value.detach().cpu().numpy().astype(float) if hasattr(value, 'detach') else np.array(value, dtype=float)


def _total_channels(pose_rotation, pose_location, offsets, rest):
    rotation = quat_multiply_wxyz_np(rest[None], pose_rotation)
    position = offsets[None] + quat_rotate_wxyz_np(np.broadcast_to(rest, rotation.shape), pose_location)
    return position, rotation


def _template_indices(shared, names, parents, offsets, target_names, target_parents, target_offsets):
    """Identify the same joints by exact names, falling back to canonical names."""
    if len(set(names)) != len(names) or len(set(target_names)) != len(target_names):
        raise ValueError('GLB export requires unique joint names')
    lookup = {name: i for i, name in enumerate(target_names)}
    if not all(name in lookup for name in names):
        source_match, _ = shared._build_canonical_name_variants(names, parents, offsets, log_hint='export skeleton')
        target_match, _ = shared._build_canonical_name_variants(target_names, target_parents, target_offsets, log_hint='mesh template')
        if len(set(source_match)) != len(source_match) or len(set(target_match)) != len(target_match):
            raise ValueError('GLB export requires unambiguous canonical joint names')
        lookup = {name: i for i, name in enumerate(target_match)}
        names = source_match
    missing = [name for name in names if name not in lookup]
    if missing:
        raise ValueError(f'Mesh template must use the same skeleton; missing joints: {missing}')
    indices = np.array([lookup[name] for name in names], dtype=int)
    source_for_target = {target: source for source, target in enumerate(indices)}
    for source, target in enumerate(indices):
        p = int(target_parents[target])
        while p >= 0 and p not in source_for_target:
            p = int(target_parents[p])
        if source_for_target.get(p, -1) != int(parents[source]):
            raise ValueError('Mesh template must use the same skeleton hierarchy')
    return indices


def _pose_channels(world_positions, world_rotations, parents, offsets, rest):
    """Express world poses in the template's bind-local coordinate frames."""
    positions, rotations = world_positions.copy(), world_rotations.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            inverse_parent = quat_conjugate_wxyz_np(world_rotations[:, p])
            positions[:, j] = quat_rotate_wxyz_np(inverse_parent, world_positions[:, j] - world_positions[:, p])
            rotations[:, j] = quat_multiply_wxyz_np(inverse_parent, world_rotations[:, j])
    inverse_rest = quat_conjugate_wxyz_np(rest)[None]
    return (quat_multiply_wxyz_np(inverse_rest, rotations),
            quat_rotate_wxyz_np(np.broadcast_to(inverse_rest, rotations.shape), positions - offsets[None]))


def export(exporter, joint_rotations, root_translation, root_rotation, output_path,
           mesh_path=None, bone_translations=None, rotation_channel_mask=None,
           global_similarity=None, use_image_search=False, export_mesh=True,
           rename_bones_to_canonical=False, prune_unmapped_bones=False):
    from . import exporter as shared

    names = [b.name for b in exporter.skeleton.bones]
    parents = np.array([b.parent_id if b.parent_id is not None else -1 for b in exporter.skeleton.bones], dtype=int)
    offsets = np.array([_array(b.rest_offset) for b in exporter.skeleton.bones])
    rest = np.array([_array(b.rest_rotation) for b in exporter.skeleton.bones])
    jr, rt, rr = map(_array, (joint_rotations, root_translation, root_rotation))
    bt = _array(bone_translations) if bone_translations is not None else None
    frames, count = jr.shape[:2]
    if not count or not frames or jr.shape != (frames, len(names), 4) or rt.shape != (frames, 3) or rr.shape != (frames, 4):
        raise ValueError('Invalid exporter rotation/translation shapes or empty animation')
    if not np.isfinite(exporter.fps) or exporter.fps <= 0:
        raise ValueError('Export fps must be finite and positive')
    if bt is not None and bt.shape != (frames, count, 3):
        raise ValueError('bone_translations must have shape (F, J, 3)')
    for value in (jr, rt, rr, offsets, rest, bt):
        if value is not None and not np.all(np.isfinite(value)):
            raise ValueError('Cannot export non-finite transforms')
    for value in (jr, rr, rest):
        if np.any(np.linalg.norm(value, axis=-1) < 1e-15):
            raise ValueError('Cannot export zero-length quaternions')
        value /= np.linalg.norm(value, axis=-1, keepdims=True)
    mask = None if rotation_channel_mask is None else _array(rotation_channel_mask).astype(bool)
    if mask is not None and mask.shape != (count,):
        raise ValueError(f'rotation_channel_mask must have shape ({count},), got {mask.shape}')

    world_pos, world_rot = _batch_internal_pose_fk_np(jr, rt, rr, bt, parents, offsets, rest)
    rig, keep_nodes, arm, canonical = None, None, None, None
    if mesh_path is None:
        if global_similarity is not None:
            raise ValueError('global_similarity requires a mesh_path')
    else:
        from pathlib import Path
        if Path(mesh_path).suffix.lower() not in ('.glb', '.gltf'):
            raise ValueError('Native GLB export requires a GLB/GLTF mesh template; convert FBX mesh assets first')
        rig = GLB.Rig(mesh_path)
        target_offsets, target_rest, _, _, _, _ = rig.sample(rest_only=True)
        target_names, target_parents = list(rig.names), rig.parents.copy()
        indices = _template_indices(shared, names, parents, offsets, target_names, target_parents, target_offsets)
        arm = rig.armature_world[0].copy()
        identity = np.zeros((1, count, 4)); identity[..., 0] = 1
        source_bind_pos, source_bind_rot = batch_forward_kinematics_np(identity, offsets[None], parents, rest)
        target_identity = np.zeros((1, len(target_names), 4)); target_identity[..., 0] = 1
        target_bind_pos, target_bind_rot = batch_forward_kinematics_np(
            target_identity, target_offsets[None], target_parents, target_rest)
        size = max(float(np.ptp(source_bind_pos[0], axis=0).max()), 1e-6)
        if not np.allclose(source_bind_pos, target_bind_pos[:, indices], atol=size * 1e-4, rtol=1e-5):
            raise ValueError('Mesh template must use the same skeleton bind positions; use the autoencoder for cross-skeleton motion')

        if global_similarity is not None:
            scale, orientation = global_similarity
            scale = 1. if scale is None else float(scale)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError('scale_factor must be finite and positive')
            orientation = np.array([1., 0, 0, 0]) if orientation is None else np.asarray(orientation, dtype=float)
            if orientation.shape != (4,) or not np.all(np.isfinite(orientation)) or np.linalg.norm(orientation) < 1e-15:
                raise ValueError('orientation_quat must be a finite nonzero WXYZ quaternion')
            _, arm_rot, _ = GLB._decompose(arm)
            normalized = GLB._compose([0., 0, 0], arm_rot, np.ones(3))
            arm = GLB._compose([0., 0, 0], orientation[[1, 2, 3, 0]], np.full(3, scale)) @ normalized
            # The wrapper holds scale; the loader's skeleton basis excludes it.
            ot, oq, os = GLB._decompose(rig.armature_world[0])
            old_c = GLB._compose(ot / np.abs(os).mean(), oq, np.ones(3))
            nt, nq, ns = GLB._decompose(arm)
            new_c = GLB._compose(nt / np.abs(ns).mean(), nq, np.ones(3))
            correction = new_c @ np.linalg.inv(old_c)
            shift, turn, _ = GLB._decompose(correction)
            turn = turn[[3, 0, 1, 2]]
            world_pos = quat_rotate_wxyz_np(np.broadcast_to(turn, world_rot.shape), world_pos) + shift
            world_rot = quat_multiply_wxyz_np(turn, world_rot)
            source_bind_rot = quat_multiply_wxyz_np(turn, source_bind_rot)
            target_bind_pos = quat_rotate_wxyz_np(np.broadcast_to(turn, target_bind_rot.shape), target_bind_pos) + shift
            target_bind_rot = quat_multiply_wxyz_np(turn, target_bind_rot)
            for i in np.flatnonzero(target_parents < 0):
                m = correction @ GLB._compose(target_offsets[i], target_rest[i, [1, 2, 3, 0]], np.ones(3))
                target_offsets[i], q, _ = GLB._decompose(m)
                target_rest[i] = q[[3, 0, 1, 2]]

        if prune_unmapped_bones:
            kept_indices = sorted(indices)
            kept_lookup = {old: new for new, old in enumerate(kept_indices)}
            new_parents, new_offsets, new_rest = [], [], []
            for i in kept_indices:
                p = int(target_parents[i])
                while p >= 0 and p not in kept_lookup:
                    p = int(target_parents[p])
                if p >= 0:
                    inv = quat_conjugate_wxyz_np(target_bind_rot[0, p])
                    new_offsets.append(quat_rotate_wxyz_np(inv, target_bind_pos[0, i] - target_bind_pos[0, p]))
                    new_rest.append(quat_multiply_wxyz_np(inv, target_bind_rot[0, i]))
                else:
                    new_offsets.append(target_bind_pos[0, i])
                    new_rest.append(target_bind_rot[0, i])
                new_parents.append(kept_lookup.get(p, -1))
            rig.joints = [rig.joints[i] for i in kept_indices]
            keep_nodes = set(rig.joints)
            target_names = [target_names[i] for i in kept_indices]
            target_offsets, target_rest = np.array(new_offsets), np.array(new_rest)
            target_parents = np.array(new_parents, dtype=int)
            target_bind_rot = target_bind_rot[:, kept_indices]
            indices = np.array([kept_lookup[i] for i in indices])
            rig.parents = target_parents

        source_for_target = {target: source for source, target in enumerate(indices)}
        target_pos = np.empty((frames, len(target_names), 3))
        target_rot = np.empty((frames, len(target_names), 4))
        for j, p in enumerate(target_parents):
            if j in source_for_target:
                i = source_for_target[j]
                target_pos[:, j] = world_pos[:, i]
                # Bind rolls may differ between cond/BVH and GLB. Preserve the
                # animation's world rotation delta in the template bind frame.
                delta = quat_multiply_wxyz_np(world_rot[:, i], quat_conjugate_wxyz_np(source_bind_rot[0, i]))
                target_rot[:, j] = quat_multiply_wxyz_np(delta, target_bind_rot[0, j])
            elif p >= 0:
                target_pos[:, j] = target_pos[:, p] + quat_rotate_wxyz_np(target_rot[:, p], target_offsets[j])
                target_rot[:, j] = quat_multiply_wxyz_np(target_rot[:, p], target_rest[j])
            else:
                target_pos[:, j] = target_offsets[j]
                target_rot[:, j] = target_rest[j]
        if mask is not None:
            target_mask = np.ones(len(target_names), dtype=bool)
            target_mask[indices] = mask
            mask = target_mask
        names, parents, offsets, rest = target_names, target_parents, target_offsets, target_rest
        world_pos, world_rot = target_pos, target_rot
        if rename_bones_to_canonical:
            _, canonical = shared._build_canonical_name_variants(names, parents, offsets, log_hint=str(mesh_path))

    pose, loc = _pose_channels(world_pos, world_rot, parents, offsets, rest)
    if mask is not None:
        pose[:, ~mask] = [1, 0, 0, 0]
    position, rotation = _total_channels(pose, loc, offsets, rest)
    if rig is None:
        GLB.save(output_path, Animation(Quaternions(rotation), position, Quaternions(rest), offsets, parents),
                 names, frametime=1. / exporter.fps)
    else:
        write_template(output_path, rig, position, rotation, names=canonical,
                       keep_nodes=keep_nodes, armature_world=arm, export_mesh=export_mesh, fps=exporter.fps)
