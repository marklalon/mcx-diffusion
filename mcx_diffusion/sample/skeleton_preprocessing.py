"""Preprocess a new skeleton (rest-pose GLB) into the conditioning entry generation reads."""
import os
import re
from typing import Any

_POSE_STEM_SUFFIXES = frozenset({
    "tpose", "apose", "pose", "rest", "restpose", "bind", "bindpose",
    "rig", "skeleton", "ref", "reference", "all",
})
_POSE_STEM_SUFFIX_RE = re.compile(
    r"[_\-.](?:"
    + "|".join(
        re.escape(s[:-4]) + "-?pose" if s.endswith("pose") and len(s) > 4 else re.escape(s)
        for s in sorted(_POSE_STEM_SUFFIXES, key=len, reverse=True)
    )
    + r")$",
    re.IGNORECASE,
)


def species_from_tpose_stem(tpose_path: str) -> str | None:
    """The species name a rest-pose file stands for: its stem minus trailing
    pose tokens ("Fox_A_Tpose.glb" -> "Fox_A")."""
    name = os.path.splitext(os.path.basename(tpose_path))[0]
    while True:
        stripped = _POSE_STEM_SUFFIX_RE.sub("", name)
        if stripped == name or not stripped:
            break
        name = stripped
    name = name.strip("_-. ")
    return name or None


def validate_root_name(value, label="root_name"):
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{label} must be a non-empty joint name or null, got {value!r}")


def _required_species_tags(species_tags):
    from mcx_diffusion.data import dataset_tags
    raw_tags = str(species_tags or '').strip()
    if not raw_tags:
        raise ValueError(
            "species_tags is required for a new skeleton: it is the body-plan "
            "descriptor (e.g. 'Quadruped', 'Biped', 'Multiped', 'Winged') the model "
            "is conditioned on."
        )
    parsed_tags = dataset_tags.parse_species_tags(raw_tags)
    dataset_tags.check_species_tags(parsed_tags, "species_tags")
    return parsed_tags


def process_new_skeleton(
    *,
    save_dir: str,
    tpos_path: str,
    reference_cond_path: str,
    species_tags: str,
    object_type: str | None = None,
    root_name: str | None = None,
) -> dict[str, Any]:
    """Build ``save_dir/cond.npy`` for the rest-pose skeleton in ``tpos_path``.

    ``reference_cond_path`` is the checkpoint's ``inference_assets.pt``: the
    canonical standardization statistics and joint-name embeddings come from it.
    ``root_name`` selects the joint that becomes joint 0; if omitted, the
    rest-pose rule applies.
    """
    from mcx_diffusion.data import dataset_tags
    from mcx_diffusion.data.cond_schema import save_cond
    from mcx_diffusion.data.skeleton_encoding import build_skeleton_cond

    validate_root_name(root_name)
    if not tpos_path:
        raise FileNotFoundError("a rest-pose .glb/.gltf file is required to build a skeleton entry")
    object_type = object_type or species_from_tpose_stem(tpos_path)
    if object_type is None:
        raise ValueError(f"cannot infer a skeleton name from '{tpos_path}'; pass object_type")
    parsed_tags = _required_species_tags(species_tags)
    if not dataset_tags.is_configured():
        dataset_tags.configure_from_cond({})
    dataset_tags.register_species_tags(object_type, parsed_tags)

    os.makedirs(save_dir, exist_ok=True)
    cond = build_skeleton_cond(
        object_type, tpos_path, reference_cond_path, dataset_dir=save_dir,
        species_tags=parsed_tags, root_name=root_name,
    )
    cond_npy = os.path.join(save_dir, "cond.npy")
    save_cond(cond_npy, cond)
    return {"save_dir": save_dir, "object_type": object_type, "cond_npy": cond_npy,
            "tpose_path": tpos_path}
