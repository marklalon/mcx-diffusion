"""Encoding one new skeleton for generation.

The rest-pose encoding behind ``build_skeleton_cond``, which turns a user's
skeleton GLB into the cond entry the model is conditioned on.
"""

from pathlib import Path

import numpy as np
import bisect
from mcx_diffusion.data.param_utils import MAX_JOINTS, MAX_PATH_LEN
from .physics_joint_annotation import (
    build_semantic_metadata,
    rest_positions_from_offsets,
)

from .joint_name_canonical import assign_canonical_joint_names
from .joint_embedding_text import attach_t5_embeddings_to_cond
from .animation_utils import coerce_single_orientation_quat

from .features import (
    get_common_features_from_rest_pose,
    get_motion,
)
from .topology_relations import create_topology_edge_relations
from .canonical_features import (
    mark_canonical_cond_entry,
    get_canonical_dpos_std,
    set_aux_loss_weights,
    set_canonical_global_stats,
)



################## Topology #####################
# The pairwise codes themselves live in ``topology_relations`` so the dataset,
# ``sample/generate.py`` and the model all read one definition; this module is
# too heavy to import from those paths (it pulls in motion_lib).


################## Parents to kinematic chains ###################
def reverse_insort(a, x, lo=0, hi=None):
    """Insert item x in list a, and keep it reverse-sorted assuming a
    is reverse-sorted.

    If x is already in a, insert it to the right of the rightmost x.

    Optional args lo (default 0) and hi (default len(a)) bound the
    slice of a to be searched.
    """
    if lo < 0:
        raise ValueError('lo must be non-negative')
    if hi is None:
        hi = len(a)
    while lo < hi:
        mid = (lo+hi)//2
        if x > a[mid]: hi = mid
        else: lo = mid+1
    a.insert(lo, x)


def parents2kinchains(parents, policy = 'h_first'):
    chains = list()
    children_dict = {i:[] for i in range(len(parents))}
    for j,p in enumerate(parents[1: ], start=1):
        if policy == 'h_first':
            reverse_insort(children_dict[p], j)
        else:
            bisect.insort(children_dict[p], j)
    recursion_kinchains([], 0, children_dict, chains, policy)
    return chains


def recursion_kinchains(chain, j, children_dict, chains, policy):
    children = children_dict[j]
    if len(children) == 0: #ee
        chain.append(j)
        chains.append(chain) 
    elif len(children) == 1:
        chain.append(j)
        recursion_kinchains(chain, children[0], children_dict, chains, policy)
    else:
        chain.append(j)
        if policy == 'h_first':
            main_child = max(children)
        else:
            main_child = min(children)
        for child in children:
            if child == main_child:
                recursion_kinchains(chain, child, children_dict, chains, policy)
            else:
                recursion_kinchains([j], child, children_dict, chains, policy)  


""" returns policy for extracting kinematic chains from parent array, 
in attempt to divide the skeleton to meaningful kinchains. h_first mean the head joints are at the 
beggining of the parent array"""
def object_policy(obj):
    if obj in ["Mousey_m", "MouseyNoFingers", "Scorpion", "Raptor2"]:
        return "l_first"
    else:
        return "h_first"


################## Dataset Pipeline ####################





def _attach_orientation_reference_metadata(
    object_cond,
    orientation_quat,
    forward_joint_index,
    forward_base_joint_index,
):
    orientation_qs = coerce_single_orientation_quat(orientation_quat).qs[0]
    object_cond['orientation_quat'] = orientation_qs.reshape(4)
    object_cond['forward_joint_index'] = int(forward_joint_index) if forward_joint_index is not None else None
    object_cond['forward_base_joint_index'] = int(forward_base_joint_index) if forward_base_joint_index is not None else None



"""Load a reference FBX/GLB, build rest-pose-based cond, and return all caller values."""
def _build_rest_pose_cond(object_type, rest_pose_path, face_joints, max_joints=MAX_JOINTS,
                          promote_root_depth=0, raw_load_cache=None, root_name=None):
    squared_positions_error = dict()
    tp = get_common_features_from_rest_pose(
        rest_pose_path,
        object_type,
        face_joints=face_joints,
        promote_root_depth=promote_root_depth,
        root_name=root_name,
        raw_load_cache=raw_load_cache,
    )
    character_scale_factor = float(tp.scale_factor)
    (rest_pose_motion, parents, max_joints, new_anim, _export_anim, _rest_is_loop,
     _rest_translation_root_index, _rest_root_translation_xz,
     _rest_root_xz_flattened, _rest_root_y_flattened) = get_motion(
        tp.tpos_anim,
        object_type,
        max_joints,
        tp.offsets,
        tp.tpos_rots,
        squared_positions_error,
        scale_factor=character_scale_factor,
        orientation_quat=tp.orientation_quat,
        animation_input_is_tpose_aligned=False,
    )
    rest_positions = rest_positions_from_offsets(tp.offsets, parents)
    semantic_metadata = build_semantic_metadata(
        tp.names,
        parents,
        tp.offsets,
        rest_positions=rest_positions,
        species_name=object_type,
    )
    object_cond = dict()
    # Provisional only: a static T-pose cannot establish a motion root. Dataset
    # preprocessing replaces this after scanning all actions for the species.
    object_cond['translation_root_index'] = int(_rest_translation_root_index)
    object_cond['rest_pose'] = rest_pose_motion[0]
    mark_canonical_cond_entry(object_cond)
    object_cond['pose_base'] = 'rest_pose'
    joint_relations, joints_graph_dist = create_topology_edge_relations(
        tp.tpos_anim.parents, max_path_len=MAX_PATH_LEN,
        symmetry_partner_indices=semantic_metadata['symmetry_partner_indices'],
        joint_side_labels=semantic_metadata['joint_side_labels'],
    )
    object_cond['joint_relations'] = joint_relations
    object_cond['joints_graph_dist'] = joints_graph_dist
    object_cond['object_type'] = object_type
    object_cond['parents'] = parents
    object_cond['offsets'] = tp.offsets
    # Bind-pose per-joint LOCAL rotations (J, 4 quaternions) of the
    # scaled/oriented rest skeleton. These are NOT recoverable from
    # rest_pose[:, 3:9] (those are the feature-space rest rotations, a different
    # quantity) nor from offsets, so they are baked here for cond-only retarget
    # and reference-motion preprocessing.
    object_cond['tpose_rest_rotations'] = np.asarray(
        getattr(tp.tpos_rots[0], 'qs', tp.tpos_rots[0]), dtype=np.float32
    ).reshape(len(parents), 4)
    object_cond['joints_names'] = tp.names
    assign_canonical_joint_names(object_cond, tp.names, semantic_metadata['canonical_joint_names'])
    object_cond['face_joints'] = list(tp.face_joints)
    object_cond['face_joint_names'] = [tp.names[index] for index in tp.face_joints]
    _attach_orientation_reference_metadata(
        object_cond,
        tp.orientation_quat,
        tp.forward_joint_index,
        tp.forward_base_joint_index,
    )
    object_cond['joint_side_labels'] = semantic_metadata['joint_side_labels']
    object_cond['symmetry_partner_indices'] = semantic_metadata['symmetry_partner_indices']
    object_cond['symmetric_joint_pairs'] = semantic_metadata['symmetric_joint_pairs']
    object_cond['symmetric_joint_pair_names'] = semantic_metadata['symmetric_joint_pair_names']
    object_cond['is_symmetric'] = semantic_metadata['is_symmetric']
    object_cond['scale_factor'] = character_scale_factor
    object_cond['axial_avg_len'] = float(tp.axial_avg_len)
    object_cond['kinematic_chains'] = parents2kinchains(parents, object_policy(object_type))
    # The skinned-mesh reference path is returned alongside cond (NOT stored on
    # object_cond) so it never enters cond.npy or the in-memory cond dict. It is
    # available for offline skinned GLB export via the tpose_reference_paths
    # sidecar; inference paths reconstruct rest-pose
    # features from cond directly. Stored as an absolute POSIX path.
    tpose_reference_path = Path(rest_pose_path).resolve().as_posix() if rest_pose_path else None
    return object_cond, tp, rest_pose_motion, parents, semantic_metadata, character_scale_factor, squared_positions_error, max_joints, tpose_reference_path





"""Build the rest-pose cond dict from a single FBX/GLB file (no motion files needed)."""




def _inherit_canonical_stats_from_dataset(object_name, object_cond, reference_cond_path=None):
    """Copy the global canonical standardization stats onto a standalone,
    motion-less cond entry from the trained checkpoint's reference.

    A rest-pose-only new skeleton (the ``process_new_skeleton`` inference path) has
    no clips to calibrate the L-normalized mean/std from. The stats are one
    corpus-wide constant tied to the trained checkpoint, identical on every entry
    of its cond.npy. The reference is the checkpoint's
    ``inference_assets.pt``, which carries those
    stats (``inference_assets.load_skeleton_reference``). Without them the cond
    cannot be (de)standardized and generation fast-fails downstream.

    Returns True if stats were set (or were already present), False if the
    reference holds no stats. Raises ValueError when ``reference_cond_path`` is
    missing and FileNotFoundError when the path does not exist -- the stats
    belong to a trained checkpoint, so there is no fallback.
    """
    from .canonical_features import get_canonical_global_stats

    if get_canonical_global_stats(object_cond) is not None and get_canonical_dpos_std(object_cond) is not None:
        return True

    # The stats belong to a *checkpoint*, so the reference must be that
    # checkpoint's own cond.npy snapshot or inference assets -- a caller-supplied
    # path is required, with no fallback to the processed dataset directory.
    if not reference_cond_path:
        raise ValueError(
            f"reference_cond_path is required to inherit canonical stats for "
            f"'{object_name}'. The stats belong to a trained checkpoint, so pass "
            "the checkpoint's own cond.npy or inference_assets.pt."
        )
    from .inference_assets import load_skeleton_reference

    reference = load_skeleton_reference(reference_cond_path)
    if reference.stats is not None:
        set_canonical_global_stats(object_cond, reference.stats.mean, reference.stats.std,
                                   reference.stats.dpos_std)
        set_aux_loss_weights(object_cond)
        print(f"[process_skeleton] inherited canonical stats for '{object_name}' "
              f"from {reference_cond_path}")
        return True

    print(f"[process_skeleton] no entry with canonical stats found in {reference_cond_path} "
          f"for '{object_name}' to inherit; regenerate the dataset cond.npy or "
          "process with motion clips.")
    return False




def build_skeleton_cond(object_name, tpose_path, reference_cond_path, *, dataset_dir, species_tags,
                        root_name=None):
    """The stamped cond dict ``{object_name: entry}`` of one rest-pose skeleton, in memory.

    The canonical standardization statistics and joint-name embeddings come
    from ``reference_cond_path`` (the checkpoint's ``inference_assets.pt``).
    ``root_name`` fixes the joint that becomes joint 0; otherwise the rest-pose
    rule applies.
    """
    from .cond_schema import stamp_dataset_cond
    from .inference_assets import load_skeleton_reference

    object_cond, tp, _, _, _, _, _, _, _ = _build_rest_pose_cond(
        object_name, tpose_path, None, promote_root_depth=None,
        root_name=root_name,
    )
    # No clips to measure the transport carrier on: the wrapper depth is the
    # structural one, or the fold resolved from root_name. npy_restore reads it
    # back to fold the mesh rig the same way.
    object_cond['root_promote_depth'] = int(tp.promote_root_depth)
    _inherit_canonical_stats_from_dataset(object_name, object_cond, reference_cond_path=reference_cond_path)
    cond = {object_name: object_cond}
    attach_t5_embeddings_to_cond(cond, None,
                                 text_table=load_skeleton_reference(reference_cond_path).joint_texts,
                                 blank_unseen_joint_names=True)
    return stamp_dataset_cond(cond, dataset_dir, species_tags={object_name: tuple(species_tags)})
