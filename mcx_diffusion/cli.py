"""Command line entry point: ``mcx-generate``."""
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mcx-generate",
        description="Generate motion for a rest-pose skeleton GLB and write animated skeleton GLBs.",
    )
    p.add_argument("--model", required=True, help="model .pt (inference_assets.pt and args.json beside it)")
    p.add_argument("--skeleton", required=True, help="rest-pose skeleton .glb/.gltf")
    p.add_argument("--species-tags", required=True,
                   help='body plan, e.g. "Quadruped", "Biped", "Multiped", "Winged"')
    p.add_argument("--action", default="", help='controlled-vocabulary label, e.g. "walk, forward"')
    p.add_argument("--out", required=True, help="output .glb; with --batch-size > 1 a _<i> suffix is added")
    p.add_argument("--frames", type=int, default=None, help="output length (default: the model's native length)")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cfg-scale", type=float, default=1.0, help="action-label guidance; >1 needs --action")
    p.add_argument("--loop", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--steps", type=int, default=50, help="sampling steps")
    p.add_argument("--root-name", default=None, help="joint to use as the skeleton root")
    p.add_argument("--device", default=None, help='"cpu", "cuda", "cuda:1"; default: cuda if available')
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from mcx_diffusion.pipeline import MotionDiffusionPipeline

    pipe = MotionDiffusionPipeline(args.model, device=args.device, sampling_steps=args.steps)
    skeleton = pipe.load_skeleton(args.skeleton, species_tags=args.species_tags, root_name=args.root_name)
    motions = pipe.generate(skeleton, action_label=args.action, num_frames=args.frames,
                            batch_size=args.batch_size, seed=args.seed, cfg_scale=args.cfg_scale,
                            loop=args.loop)
    out = Path(args.out)
    for i, motion in enumerate(motions):
        path = out if len(motions) == 1 else out.with_name(f"{out.stem}_{i}{out.suffix}")
        pipe.save_glb(skeleton, motion, path)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
