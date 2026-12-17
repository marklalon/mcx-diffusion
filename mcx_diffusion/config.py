"""Checkpoint settings and the generation-settings namespace the sampler reads.

A checkpoint's ``args.json`` restores what the weights need to be rebuilt and
sampled: the architecture, the noise schedule and a few training facts. Only
keys in that schema are restored. Generation settings are supplied per call.
"""
import json
import os
from argparse import Namespace

# Checkpoint compatibility stamp written into every training run's args.json.
# A different value means different training or inference semantics, even when
# the weights would load.
CKPT_VERSION = 64

MODEL_DEFAULTS = {
    'layers': 4,
    'latent_dim': 128,
    'ff_size': 1024,
    'value_emb': False,
    'cross_limb': 1,
    'cross_limb_latents': 8,
    'cross_limb_dim': 64,
    'cross_limb_last_n': 0,
    't5_out_dim': 0,
}
DIFFUSION_DEFAULTS = {
    'noise_schedule': 'cosine',
    'noise_schedule_shift': 1.0,
    'noise_schedule_shift_min': None,
    'diffusion_steps': 100,
    'sigma_small': True,
}
# Training settings generation must know but never sets: whether the weights
# learned the null action condition that action-label CFG guides away from.
TRAINING_FACTS = {'action_label_cfg_drop_prob': 0.2}

GENERATION_DEFAULTS = {
    'device': 0,
    'seed': 0,
    'batch_size': 1,
    'amp_dtype': 'fp16',
    'no_ema': False,
    'sampling_steps': 50,
    'loop': 'auto',
    'num_frames': None,
    'object_type': None,
    'cond_path': '',
    'action_label': '',
    'auto_direction': 'auto',
    'action_label_cfg_scale': 1.0,
    'species_tags': '',
}


def joint_condition_schema_versions():
    from mcx_diffusion.data.joint_embedding_text import JOINT_NAME_EMBEDDING_SCHEMA_VERSION
    from mcx_diffusion.data.joint_struct_features import JOINT_STRUCT_FEATURE_SCHEMA_VERSION
    return {
        'joint_struct_schema_version': int(JOINT_STRUCT_FEATURE_SCHEMA_VERSION),
        'joint_name_embedding_schema_version': int(JOINT_NAME_EMBEDDING_SCHEMA_VERSION),
    }


def _check_compatibility(model_args, args_path):
    recorded = model_args.get('version')
    if recorded != CKPT_VERSION:
        raise ValueError(f"{args_path} records checkpoint version {recorded!r}; this code reads "
                         f"version {CKPT_VERSION}. The weights would load and generate wrong motion.")
    for key, wanted in joint_condition_schema_versions().items():
        value = model_args.get(key)
        if value is None or int(value) != wanted:
            raise ValueError(f"{args_path} records {key}={value!r}; this code is at {wanted}.")


def checkpoint_settings(model_path) -> dict:
    """The schema settings of the checkpoint at *model_path*, from the ``args.json`` beside it."""
    args_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), 'args.json')
    if not os.path.isfile(args_path):
        raise FileNotFoundError(f"args.json not found beside the checkpoint: {args_path}")
    with open(args_path, 'r', encoding='utf-8') as f:
        model_args = json.load(f)
    _check_compatibility(model_args, args_path)
    settings = {**MODEL_DEFAULTS, **DIFFUSION_DEFAULTS, **TRAINING_FACTS}
    settings.update({key: model_args[key] for key in settings if key in model_args})
    settings['min_length'] = model_args.get('min_length', 20)
    return settings


def generation_args(model_path, **overrides) -> Namespace:
    """Checkpoint settings plus generation settings (defaults, then *overrides*)."""
    unknown = set(overrides) - set(GENERATION_DEFAULTS)
    if unknown:
        raise TypeError(f"unknown generation settings: {sorted(unknown)}")
    args = Namespace(**checkpoint_settings(model_path))
    vars(args).update(GENERATION_DEFAULTS)
    vars(args).update(overrides)
    args.model_path = str(model_path)
    return args
