"""CPU smoke tests. The end-to-end test runs only when MCX_MODEL_PATH points at a model."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from procedural_rig import QUADRUPED, quadruped_glb_bytes


@pytest.fixture
def quadruped_glb(tmp_path) -> Path:
    path = tmp_path / "Quadruped.glb"
    path.write_bytes(quadruped_glb_bytes())
    return path


def test_package_imports():
    import mcx_diffusion

    assert mcx_diffusion.__version__


def test_cli_parser():
    from mcx_diffusion.cli import build_parser

    args = build_parser().parse_args([
        "--model", "m.pt", "--skeleton", "s.glb", "--species-tags", "Quadruped",
        "--action", "walk, forward", "--out", "o.glb",
    ])
    assert args.action == "walk, forward" and args.loop == "auto" and args.steps == 50


def test_glb_load_procedural_rig(quadruped_glb):
    from mcx_diffusion.motion_lib import GLB

    anim, names, frametime = GLB.load(str(quadruped_glb), collapse_root=False)
    assert sorted(names) == sorted(name for name, _, _ in QUADRUPED)
    assert anim.parents[0] == -1
    assert np.isfinite(anim.offsets).all()


@pytest.mark.skipif(not os.environ.get("MCX_MODEL_PATH"), reason="set MCX_MODEL_PATH to a model .pt")
def test_generate_end_to_end(quadruped_glb, tmp_path):
    from mcx_diffusion import MotionDiffusionPipeline

    pipe = MotionDiffusionPipeline(os.environ["MCX_MODEL_PATH"], device="cpu", sampling_steps=4)
    skeleton = pipe.load_skeleton(quadruped_glb, species_tags="Quadruped")
    motions = pipe.generate(skeleton, action_label="walk", num_frames=40, seed=0)
    assert len(motions) == 1
    motion = motions[0]
    assert motion.shape[0] == 40 and motion.shape[-1] == 12
    assert np.isfinite(motion).all()
    out = pipe.save_glb(skeleton, motion, tmp_path / "walk.glb")
    assert out.read_bytes()[:4] == b"glTF"
