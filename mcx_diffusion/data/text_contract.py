"""Which frozen text encoder bakes joint names, species descriptors and action words.

Torch-free, so preprocessing and validation can read the defaults without loading
a model. ``model.conditioners.build_text_conditioner`` turns a name into the encoder.
"""

DEFAULT_TEXT_ENCODER = "google/embeddinggemma-300m"

# Supported sentence-transformers encoders: the prompt they encode under and the output width.
TEXT_ENCODER_SPECS = {
    "google/embeddinggemma-300m": {"prompt_name": "STS", "dim": 768},
}


def text_encoder_spec(name: str) -> dict:
    """The spec of a supported encoder; anything else (e.g. a T5) is refused."""
    try:
        return TEXT_ENCODER_SPECS[name]
    except KeyError:
        raise ValueError(
            f"unsupported text encoder {name!r}; supported: {sorted(TEXT_ENCODER_SPECS)}. "
            "T5 encoders are no longer supported: rebuild cond.npy and the embedding "
            f"tables with {DEFAULT_TEXT_ENCODER}."
        ) from None


def text_encoder_pooling(name: str) -> tuple[str, str]:
    """``(pooling, eos_policy)`` the action word table's contract records for *name*."""
    return f"sentence_transformers:{text_encoder_spec(name)['prompt_name']}", "model"
