"""Skeleton GLB in, animated skeleton GLB out.

    pipe = MotionDiffusionPipeline("path/to/model.pt")
    skeleton = pipe.load_skeleton("Wolf.glb", species_tags="Quadruped")
    motions = pipe.generate(skeleton, action_label="walk", num_frames=60, seed=0)
    pipe.save_glb(skeleton, motions[0], "wolf_walk.glb")
"""
from __future__ import annotations

import io
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from mcx_diffusion.data.canonical_features import (
    canonical_to_physical_hml,
    mark_canonical_cond_entry,
    working_to_stored,
)
from mcx_diffusion.data.cond_schema import load_cond
from mcx_diffusion.data.inference_assets import load_inference_assets, require_assets_path
from mcx_diffusion.config import generation_args
from mcx_diffusion.data import dataset_tags
from mcx_diffusion.data.param_utils import FEATS_LEN
from mcx_diffusion.data.joint_name_embeddings import ensure_joint_name_embeddings
from mcx_diffusion.data.species_keys import resolve_species_key
from mcx_diffusion.sample.conditioning import (
    _resolve_action_condition,
    _resolve_species_code_override,
    _wrap_action_label_cfg,
    create_condition,
)
from mcx_diffusion.sample.runtime import (
    bind_species_table,
    checkpoint_native_num_frames,
    inference_device,
    prepare_generation_runtime,
    raise_max_joints_for_cond,
)
from mcx_diffusion.sample.glb_restore import restore_glb
from mcx_diffusion.sample.output_lengths import (
    resample_speed_condition,
    resample_window_to_output,
    resolve_loop_condition,
)
from mcx_diffusion.sample.sampling import sample_batch
from mcx_diffusion.sample.skeleton_preprocessing import process_new_skeleton
from mcx_diffusion.utils.fixseed import fixseed

LOOP_MODES = ("auto", "on", "off")


@dataclass
class Skeleton:
    """A rig prepared for generation: its conditioning entry and source GLB."""

    object_type: str
    cond_path: str
    cond: dict
    glb_path: str

    @property
    def num_joints(self) -> int:
        return len(self.cond[self.object_type]["parents"])


class MotionDiffusionPipeline:
    """Generates motion for an arbitrary skeleton from an mcx-diffusion checkpoint."""

    def __init__(self, model_path, device: Optional[str] = None, sampling_steps: int = 50):
        self.model_path = str(model_path)
        self.assets_path = str(require_assets_path(self.model_path))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.sampling_steps = int(sampling_steps)
        self._workdir = tempfile.TemporaryDirectory(prefix="mcx_diffusion_")
        args = self._args(seed=0, batch_size=1)
        self.runtime = prepare_generation_runtime(
            args, assets=load_inference_assets(self.assets_path))
        self.native_frames = checkpoint_native_num_frames(self.model_path)

    # ── inputs ───────────────────────────────────────────────────────────────

    def _device_index(self) -> int:
        if self.device.type != "cuda":
            return -1
        return 0 if self.device.index is None else int(self.device.index)

    def _args(self, **settings):
        return generation_args(
            self.model_path, device=self._device_index(),
            amp_dtype="fp16" if self.device.type == "cuda" else "fp32",
            sampling_steps=self.sampling_steps, **settings)

    def load_skeleton(self, glb_path, species_tags: str, root_name: Optional[str] = None) -> Skeleton:
        """Preprocess a rest-pose skeleton GLB.

        ``species_tags`` is the body plan (e.g. ``"Quadruped"``, ``"Biped"``,
        ``"Multiped"``, ``"Winged"``); ``root_name`` picks the joint that becomes
        joint 0 (default: the rest-pose rule).
        """
        glb_path = str(glb_path)
        if Path(glb_path).suffix.lower() not in (".glb", ".gltf"):
            raise ValueError(f"expected a .glb/.gltf skeleton, got {glb_path}")
        work = tempfile.mkdtemp(dir=self._workdir.name)
        result = process_new_skeleton(
            save_dir=work, tpos_path=glb_path, reference_cond_path=self.assets_path,
            species_tags=species_tags, root_name=root_name,
        )
        cond = load_cond(result["cond_npy"])
        object_type = resolve_species_key(cond, result["object_type"])
        if object_type is None:
            raise RuntimeError(f"preprocessed skeleton {result['object_type']!r} is missing from its cond")
        return Skeleton(object_type, result["cond_npy"], cond, glb_path)

    # ── sampling ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def generate(self, skeleton: Skeleton, action_label: str = "", num_frames: Optional[int] = None,
                 batch_size: int = 1, seed: int = 0, cfg_scale: float = 1.0,
                 loop: str = "auto") -> list[np.ndarray]:
        """Sample ``batch_size`` motions; each is a ``[frames, joints, 12]`` array.

        ``action_label`` uses the controlled vocabulary, comma-separated
        (``"walk"``, ``"walk, forward"``, ``"fly, glide, left"``). ``cfg_scale``
        above 1 strengthens the label (two model passes per step). ``loop`` is
        ``"auto"`` (from the label), ``"on"`` or ``"off"``.
        """
        if loop not in LOOP_MODES:
            raise ValueError(f"loop must be one of {LOOP_MODES}, got {loop!r}")
        cfg_scale = float(cfg_scale)
        if not math.isfinite(cfg_scale) or cfg_scale < 0.0:
            raise ValueError(f"cfg_scale must be a finite value >= 0, got {cfg_scale!r}")
        if cfg_scale != 1.0 and not action_label:
            raise ValueError("cfg_scale != 1 needs an action_label: without one both guidance "
                             "passes are the same unconditional forward")
        args = self._args(seed=int(seed), batch_size=int(batch_size), object_type=skeleton.object_type,
                          cond_path=skeleton.cond_path, num_frames=num_frames,
                          action_label=action_label, action_label_cfg_scale=cfg_scale, loop=loop)
        fixseed(args.seed)
        runtime = self.runtime
        model, diffusion = runtime.model, runtime.diffusion

        cond_dict = load_cond(skeleton.cond_path)
        ensure_joint_name_embeddings(cond_dict, expected_embedding_dim=args.t5_out_dim,
                                     cond_source=skeleton.cond_path)
        bind_species_table(runtime.species_table, cond_dict, skeleton.cond_path)
        dataset_tags.configure_from_cond(cond_dict)
        model_max_joints = raise_max_joints_for_cond(runtime.max_joints, cond_dict)
        object_type = skeleton.object_type
        entry = cond_dict[object_type]

        native = self.native_frames
        min_length = int(getattr(args, "min_length", 20))
        target_frames = native if num_frames is None else int(num_frames)
        speed_cond = resample_speed_condition(target_frames, min_length, native)

        max_joints = len(np.asarray(entry["parents"]))
        if max_joints > model_max_joints:
            raise RuntimeError(f"skeleton has {max_joints} joints; the model supports {model_max_joints}")

        action_condition = _resolve_action_condition(args)
        loop_condition = resolve_loop_condition(loop, action_condition)
        sampling_model = _wrap_action_label_cfg(model, args, action_condition)
        species_code = _resolve_species_code_override(args, cond_dict, object_type, runtime.species_table)
        _, model_kwargs = create_condition(
            [object_type] * args.batch_size, cond_dict, native, max_joints=max_joints,
            feature_len=FEATS_LEN, loop=loop_condition, action_condition=action_condition,
            species_code_override=species_code,
        )
        device = inference_device(args.device)
        model_kwargs["y"]["resample_speed_cond"] = torch.full(
            (args.batch_size,), speed_cond, dtype=torch.float32, device=device)

        sample = sample_batch(
            diffusion, sampling_model, model_kwargs,
            sample_shape=(args.batch_size, max_joints, model.feature_len, native),
            seed=args.seed, device=device,
            autocast_dtype=torch.float16 if runtime.amp_dtype == "fp16" else None,
        )

        mark_canonical_cond_entry(entry)
        motions = []
        for i, window in enumerate(sample):
            n_joints = int(model_kwargs["y"]["n_joints"][i].item())
            physical = canonical_to_physical_hml(window[:n_joints].unsqueeze(0), entry)[0]
            motion = resample_window_to_output(
                physical.cpu().permute(2, 0, 1).numpy(), target_frames, native, loop_condition)
            motions.append(working_to_stored(motion, is_loop=bool(loop_condition)))
        return motions

    # ── output ───────────────────────────────────────────────────────────────

    def to_glb_bytes(self, skeleton: Skeleton, motion: np.ndarray) -> bytes:
        """The motion on the skeleton's own rig, as a skeleton-only GLB."""
        buffer = io.BytesIO()
        restore_glb(motion, buffer, cond_npy=skeleton.cond_path, object_type=skeleton.object_type,
                    skeleton_only=True, tpose_mesh=skeleton.glb_path, restore_space="native")
        return buffer.getvalue()

    def save_glb(self, skeleton: Skeleton, motion: np.ndarray, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_glb_bytes(skeleton, motion))
        return path
