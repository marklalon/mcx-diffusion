"""Restore generated features to a skeleton GLB on the source rig."""
import os
from typing import BinaryIO

import numpy as np

from mcx_diffusion.data import dataset_tags as _dataset_tags
from mcx_diffusion.data.cond_schema import load_cond
from mcx_diffusion.data.species_keys import (
    resolve_species_key,
)
from mcx_diffusion.utils.roundtrip_common import (
    load_skeleton_metadata,
)
from mcx_diffusion.utils.npy_restore import (
    build_mesh_restore_context,
    build_skeleton_only_context,
    coerce_root_translation_xz,
    invert_preprocess_transform,
    restore_animation_from_features,
)



def _warn_on_missing_mesh_joints(
    joint_names: list[str],
    tpose_mesh: str,
    mesh_bone_names: list[str] | None = None,
) -> None:
    """Warn about recovered joints missing from the T-pose armature.

    When *mesh_bone_names* is provided (from a previous skeleton metadata load), skip
    re-loading the GLB.
    """
    if mesh_bone_names is None:
        mesh_bone_names, _mesh_parents, _mesh_offsets, _mesh_rest_rots = load_skeleton_metadata(
            tpose_mesh
        )

    mesh_name_set = set(mesh_bone_names)
    missing = [joint_name for joint_name in joint_names if joint_name not in mesh_name_set]
    if missing:
        preview = missing[:10]
        suffix = "..." if len(missing) > 10 else ""
        print(
            f"WARNING: {len(missing)} recovered joints not found in the T-pose armature:\n"
            f"  {preview}{suffix}\n"
            f"These bones stay at rest pose in the exported mesh."
        )
        return

    print(f"All {len(joint_names)} recovered joints found in the T-pose armature.")


def restore_glb(
    npy_path: str | np.ndarray,
    output_glb: str | BinaryIO,
    tpose_mesh: str | None = None,
    cond_npy: str | None = None,
    object_type: str | None = None,
    fps: float | None = None,
    root_translation_xz: np.ndarray | None = None,
    restore_space: str = "native",
    use_image_search: bool = False,
    resample_fps: float | None = None,
    resample_min_length: int | None = None,
    skeleton_only: bool = False,
) -> str:
    """Restore a preprocessed NPY motion file to a GLB.

    A skinned GLB is produced **only** when the caller explicitly supplies
    *tpose_mesh* (the user-provided skinned mesh). When no explicit mesh is given
    and *skeleton_only* is left ``False``, restore falls back to a skeleton-only
    GLB — no source mesh asset is ever read. cond.npy carries no T-pose mesh path,
    so there is no implicit dataset-mesh resolution.

    When *skeleton_only* is ``True``, the output is a skeleton-only GLB (no mesh,
    no skinning).  Without a T-pose mesh, ``restore_space`` is forced to ``"hml"``
    and all metadata comes from ``cond.npy``.  With a T-pose mesh, ``restore_space``
    is honoured — the mesh supplies proper rest rotations for the skeleton.

    Args:
        npy_path:            Path to the preprocessed .npy motion file, or the
                             stored feature array itself (then *object_type*
                             is required).
        output_glb:          Path for the output .glb file, or a writable binary
                             stream that receives the GLB bytes.
        tpose_mesh:          Path to the T-pose GLB (provides skin + armature).
                             When *skeleton_only* is also True, the mesh's
                             armature still provides rest rotations and enables
                             native-space export, but no skin is bound in the output.
        cond_npy:            Path to cond.npy; defaults to the dataset default.
        object_type:         Character type key (e.g. "Horse").  Auto-detected
                             from the NPY filename if None.
        fps:                 Animation frame rate.  Defaults to 30 if not
                             specified.
        root_translation_xz: Optional explicit XZ translation to add back after
                     inverse scale and before inverse orientation. When
                     omitted, restore keeps the clip in centred
                     preprocessed space.  Ignored when *skeleton_only* is True
                     and no ``--tpose-mesh`` is given (always stays in centred
                     HML space).
        restore_space:        Output coordinate space:
                             ``"native"`` (default) aligns the animation to the
                             T-pose mesh's native orientation/scale/translation.
                             ``"hml"`` reverse-aligns the T-pose mesh onto the
                             NPY so the GLB keeps the NPY's orientation, scale,
                             and centered placement (like the corresponding
                             processed BVH).  For skeleton-only exports without
                             a T-pose mesh, this is forced to ``"hml"``.
        use_image_search:     If True, resolve textures for the skinned mesh:
                             the GLB importer first searches directories near
                             the source mesh, then a fallback resolver wires a
                             matching diffuse/alpha texture from the mesh's
                             ``tex/`` folder onto any main character mesh still
                             lacking one. Default False (no texture resolution).
        resample_fps:         If set (and > 0), resample the recovered motion in
                             time from its native rate (``fps``) to this rate
                             before export, and write the GLB at this rate
                             (positions lerped, rotations slerped; integer ratios
                             are exact decimation).  Default None (no resample —
                             the GLB keeps the NPY's native frame count at ``fps``).
        resample_min_length:  When resampling, if the resampled clip is shorter
                             than this, time-stretch the whole clip to exactly this
                             many frames (even interpolation, no looping).  Only
                             effective when ``resample_fps`` is set.  Default None.
        skeleton_only:        If True, export a skeleton-only GLB (no mesh, no
                             skinning).  Without a T-pose mesh the output stays
                             in HML preprocessed space; with a T-pose mesh the
                             restore space is honoured.  Default False.

    Returns:
        The absolute path of the written GLB file, or *output_glb* itself when
        it is a stream.
    """
    from mcx_diffusion.utils.exporter import AnimationExporter, animation_to_exporter_inputs

    output_is_stream = hasattr(output_glb, "write")
    if not output_is_stream:
        output_glb = os.path.abspath(output_glb)
    output_label = "<memory>" if output_is_stream else output_glb
    features_in_memory = isinstance(npy_path, np.ndarray)

    # No implicit dataset-mesh resolution: a skinned GLB requires an explicit
    # user-provided mesh.  Absent one, fall back to a skeleton-only export.
    if not skeleton_only and tpose_mesh is None:
        print(
            "No T-pose mesh provided: falling back to skeleton-only export."
        )
        skeleton_only = True

    if skeleton_only and tpose_mesh is None:
        restore_space = "hml"
        print("Skeleton-only mode (no T-pose mesh): restore_space forced to 'hml'")
    elif restore_space not in ("native", "hml"):
        raise ValueError(f"restore_space must be 'native' or 'hml', got {restore_space!r}")

    # ── Load cond.npy ─────────────────────────────────────────────────────────
    cond_npy_path = cond_npy
    if not os.path.isfile(cond_npy_path):
        raise FileNotFoundError(f"cond.npy not found: {cond_npy_path}")
    cond = load_cond(cond_npy_path)
    # Mesh rest-pose analysis reads species tags; inference gets them from cond,
    # without requiring the original dataset directory.
    _dataset_tags.configure_from_cond(cond)

    # ── Resolve object_type ───────────────────────────────────────────────────
    if object_type is None:
        raise ValueError("object_type is required")
    else:
        # Bare name, namespace suffix, canonical key, or filename token.
        resolved = resolve_species_key(cond, object_type)
        if resolved is None:
            raise ValueError(
                f"object_type '{object_type}' not found in cond.npy.\n"
                f"  Available: {list(cond.keys())}"
            )
        object_type = resolved

    # ── Build the skeleton context ────────────────────────────────────────────
    cond_entry = cond[object_type]
    features = npy_path if features_in_memory else np.load(npy_path)
    feature_joint_count = int(features.shape[1]) if features.ndim == 3 else None
    if skeleton_only and tpose_mesh is None:
        ctx = build_skeleton_only_context(
            cond_entry,
            object_type=object_type,
            feature_joint_count=feature_joint_count,
        )
        tpose_mesh_resolved = None
    else:
        ctx = build_mesh_restore_context(
            cond_entry,
            tpose_mesh,
            object_type,
            feature_joint_count=feature_joint_count,
        )
        # skeleton-only native with tpose_mesh: import the source armature and
        # drop only its meshes at export time. This preserves the same
        # armature-object scale / local-offset decomposition as a skinned GLB.
        # HML skeleton-only remains mesh-free/canonical, as before.
        tpose_mesh_resolved = (
            tpose_mesh
            if (not skeleton_only or restore_space == "native")
            else None
        )

    # ── Resolve FPS ─────────────────────────────────────────────────────
    if fps is None:
        fps = 30.0

    print(f"Skeleton: {ctx.joint_count} joints, root='{ctx.joint_names[0]}'")
    print(f"NPY: {features.shape[0]} frames, {features.shape[1]} joints, {features.shape[2]} channels")
    print(f"T-pose preprocessing scale_factor: {ctx.scale_factor:.6f}")
    if root_translation_xz is None:
        print("Root translation XZ: keeping centred preprocessed placement")
    else:
        root_translation_xz = coerce_root_translation_xz(root_translation_xz)
        print(
            "Root translation XZ override: "
            f"[{root_translation_xz[0]:.6f}, {root_translation_xz[2]:.6f}]"
        )

    if not skeleton_only:
        _warn_on_missing_mesh_joints(
            ctx.export_joint_names,
            tpose_mesh_resolved,
            mesh_bone_names=ctx.mesh_bone_names,
        )

    # ── Decode ────────────────────────────────────────────────────────────────
    restored = restore_animation_from_features(
        features,
        ctx,
        restore_space=restore_space,
        root_translation_xz=root_translation_xz,
        fps=fps,
        resample_fps=resample_fps,
        resample_min_length=resample_min_length,
        log=print,
    )
    export_anim = restored.animation
    skeleton = restored.skeleton
    output_fps = restored.fps

    # ── Export skeleton units ───────────────────────────────────────────────
    # The core builds its skeleton in the units and rest basis of ctx.
    # Mesh-free HML uses the cond skeleton. The skinned HML
    # export keeps its rig in native local units; the armature object carries
    # the forward preprocess similarity (global_similarity below), so the
    # animation's local translations and root orientation must first go back
    # through the inverse similarity. Otherwise scale and facing are applied
    # twice to the skinned motion.
    skeleton_only_from_tpose = skeleton_only and tpose_mesh is not None
    if skeleton_only_from_tpose and restore_space == "native":
        print(
            "Skeleton-only (native): using the T-pose armature as export rig "
            "and omitting meshes, preserving source node scale/local offsets"
        )
    elif skeleton_only_from_tpose and restore_space == "hml":
        if abs(ctx.scale_factor - 1.0) > 1e-12:
            print(
                "Skeleton-only (hml): skeleton offsets rescaled by scale_factor "
                f"{ctx.scale_factor:.6f} into normalized HML space to match the motion"
            )
    elif not skeleton_only and restore_space == "hml":
        from mcx_diffusion.utils.roundtrip_common import build_skeleton

        skeleton = build_skeleton(
            ctx.export_joint_names,
            ctx.export_offsets,
            ctx.export_parents,
            ctx.export_rest_rotations,
        )
        export_anim = invert_preprocess_transform(
            export_anim,
            scale_factor=ctx.scale_factor,
            root_translation_xz=None,
            orientation_quat=ctx.orientation_quat,
        )

    joint_rotations, root_translation, root_rotation, bone_translations = (
        animation_to_exporter_inputs(export_anim, skeleton)
    )

    if not output_is_stream:
        os.makedirs(os.path.dirname(output_glb) or ".", exist_ok=True)

    # ── HML reverse-alignment (restore_space="hml") ─────────────────────────
    # In "native" mode the recovered animation is exported in the T-pose mesh's
    # native space. In "hml" mode we instead reverse-align the rig onto the NPY
    # by re-applying the forward preprocessing similarity (scale + orientation)
    # to the imported mesh/armature, so the GLB lands in the same space as the
    # NPY.
    # When there is no mesh (tpose_mesh_resolved is None), reverse-alignment
    # is unnecessary — the skeleton is already in the correct space.
    global_similarity = None
    if restore_space == "hml" and tpose_mesh_resolved is not None:
        hml_scale = ctx.scale_factor
        hml_orientation = np.asarray(ctx.orientation_quat, dtype=np.float64).reshape(-1)
        print(
            "Reverse-aligning rig into HML/npy space "
            f"(scale={float(hml_scale):.6f}, orientation_quat set)"
        )
        global_similarity = (hml_scale, hml_orientation)

    # ── Export GLB ──────────────────────────────────────────────────────────
    exporter = AnimationExporter(skeleton, fps=output_fps)
    if skeleton_only:
        print(f"Exporting skeleton-only GLB → {output_label}")
    else:
        print(f"Exporting skinned GLB → {output_label}")
    exporter.export_glb(
        joint_rotations,
        root_translation,
        root_rotation,
        output_glb,
        mesh_path=tpose_mesh_resolved,
        bone_translations=bone_translations,
        global_similarity=global_similarity,
        use_image_search=use_image_search,
        export_mesh=not skeleton_only,
        rename_bones_to_canonical=(restore_space == "hml"),
        prune_unmapped_bones=(restore_space == "hml"),
    )

    return output_glb if output_is_stream else os.path.abspath(output_glb)
