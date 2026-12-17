"""Loading a diffusion checkpoint for generation: model, sampler and side tables."""
import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from mcx_diffusion.data.species_descriptor_table import (
    bind_cond_species_embs,
    load_checkpoint_species_descriptor_table,
)
from mcx_diffusion.utils.model_util import (
    bind_checkpoint_action_conditioning,
    create_model_and_diffusion_general_skeleton,
    load_checkpoint_weights,
    load_model,
)


def inference_device(device_index=0) -> torch.device:
    """``cuda:<device_index>`` when CUDA is available and the index is >= 0, else the CPU."""
    device_index = int(device_index)
    if torch.cuda.is_available() and device_index >= 0:
        return torch.device(f"cuda:{device_index}")
    return torch.device("cpu")


@dataclass
class GenerationRuntime:
    model: torch.nn.Module
    diffusion: object
    model_path: str
    device: int
    sampling_steps: int
    amp_dtype: str
    max_joints: int
    # The checkpoint's species descriptor table: the only source of species_code.
    species_table: object


def validate_sampling_steps(sampling_steps, diffusion_steps=None):
    """The step count to sample with. 0 is the full schedule; 1 is raised to 2."""
    sampling_steps = int(sampling_steps)
    if sampling_steps < 0:
        raise ValueError(f'sampling_steps must be >= 0 (0 = full schedule), got {sampling_steps}')
    if sampling_steps == 1:
        sampling_steps = 2
    if diffusion_steps is not None and sampling_steps > int(diffusion_steps):
        raise ValueError(f"sampling_steps={sampling_steps} exceeds the checkpoint's "
                         f"diffusion_steps={int(diffusion_steps)}")
    return sampling_steps


def bind_species_table(species_table, cond_dict, cond_source):
    """Condition every cond entry on the checkpoint's table row for its species_tags."""
    bind_cond_species_embs(cond_dict, species_table, f"cond {cond_source}")


def raise_max_joints_for_cond(max_joints, cond_dict):
    """The model's joint capacity, raised to the largest skeleton in *cond_dict*."""
    largest = max(len(np.asarray(entry['parents'])) for entry in cond_dict.values())
    return max(int(max_joints), largest)


def prepare_generation_runtime(args, assets):
    """Load the checkpoint in ``args.model_path`` once for many generations."""
    from mcx_diffusion.data.param_utils import MAX_JOINTS

    if not int(getattr(args, 't5_out_dim', 0) or 0):
        args.t5_out_dim = assets.joint_embedding_dim
    sampling_steps = validate_sampling_steps(
        getattr(args, 'sampling_steps', 50), getattr(args, 'diffusion_steps', None))
    args.timestep_respacing = str(sampling_steps) if sampling_steps > 0 else ''
    model, diffusion = create_model_and_diffusion_general_skeleton(args)

    device = inference_device(args.device)
    payload = torch.load(args.model_path, map_location=device, weights_only=True)
    state_dict, _, checkpoint_metadata = load_checkpoint_weights(
        payload, args.model_path, prefer_ema=not getattr(args, 'no_ema', False), align_vocab=True)
    model.to(device)
    load_model(model, state_dict)
    bind_checkpoint_action_conditioning(model, checkpoint_metadata, args.model_path)
    if assets.joint_embedding_dim != int(args.t5_out_dim):
        raise ValueError(f'{assets.path} holds {assets.joint_embedding_dim}d joint-name embeddings '
                         f'but the model expects t5_out_dim={args.t5_out_dim}')

    species_table = load_checkpoint_species_descriptor_table(args.model_path, 'the checkpoint')
    if species_table.embedding_dim != int(args.t5_out_dim):
        raise ValueError(f'species descriptor table {species_table.source} is '
                         f'{species_table.embedding_dim}d but the model expects '
                         f't5_out_dim={args.t5_out_dim}')
    model.eval()

    amp_dtype = str(getattr(args, 'amp_dtype', 'fp16')).lower()
    if amp_dtype == 'fp16' and device.type != 'cuda':
        raise ValueError('fp16 sampling requires CUDA; use fp32 on CPU')
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')

    return GenerationRuntime(
        model=model, diffusion=diffusion, model_path=args.model_path,
        device=int(getattr(args, 'device', 0)), sampling_steps=sampling_steps,
        amp_dtype=amp_dtype, max_joints=max(MAX_JOINTS, assets.max_joints),
        species_table=species_table,
    )


def checkpoint_native_num_frames(model_path, default=60):
    """The window the checkpoint was trained on, from the ``args.json`` next to it."""
    ckpt_args_path = os.path.join(os.path.dirname(model_path), 'args.json')
    if not os.path.isfile(ckpt_args_path):
        return int(default)
    with open(ckpt_args_path, 'r') as f:
        return int(json.load(f).get('num_frames', default))
