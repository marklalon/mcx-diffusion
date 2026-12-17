"""One reverse-diffusion run over a batch, from pure noise."""
import torch

from mcx_diffusion.utils.fixseed import fixseed


def sample_batch(diffusion, model, model_kwargs, sample_shape, seed, device,
                 autocast_dtype=None, progress=True):
    """Denoise ``sample_shape`` noise with ``model``; seeds every RNG with ``seed`` first.

    ``autocast_dtype`` (e.g. ``torch.float16`` on CUDA) wraps the whole loop in
    one autocast context; ``None`` samples in full precision.
    """
    device = torch.device(device)
    fixseed(seed)
    noise = torch.randn(sample_shape, device=device)
    autocast = (torch.autocast(device_type=device.type, enabled=False) if autocast_dtype is None
                else torch.autocast(device_type=device.type, dtype=autocast_dtype))
    with autocast:
        return diffusion.p_sample_loop(
            model=model, shape=sample_shape, noise=noise, clip_denoised=False,
            model_kwargs=model_kwargs, device=device, progress=progress,
        )
