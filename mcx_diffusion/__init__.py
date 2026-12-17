"""mcx-diffusion: motion generation for arbitrary skeletons."""

__version__ = "0.1.0"

__all__ = ["MotionDiffusionPipeline", "Skeleton", "__version__"]


def __getattr__(name):
    # Lazy, so ``import mcx_diffusion`` does not load torch.
    if name in ("MotionDiffusionPipeline", "Skeleton"):
        from mcx_diffusion import pipeline
        return getattr(pipeline, name)
    raise AttributeError(f"module 'mcx_diffusion' has no attribute {name!r}")
