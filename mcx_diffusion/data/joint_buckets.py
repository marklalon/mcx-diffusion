"""Joint-count bucketing for the training loader.

Every batch is padded to one joint count. Padding all of them to the global
``MAX_JOINTS`` (128) wastes most of the decoder: the corpus median is ~38
joints and 92% of clips fit in 64, yet spatial attention runs over 128x128
slots per frame and every per-token layer over 128 slots. Bucketing draws the
epoch's indices from the ordinary sampler, groups them by joint count and pads
each batch only to its bucket's ceiling, so the loader emits a small fixed set
of shapes -- one static ``torch.compile`` graph per bucket -- instead of one
over-padded shape.

The sampling distribution is untouched: every index the base sampler draws is
still used exactly once; only which indices share a batch changes. Under
``drop_last`` a bucket's partial batch is carried into the next pass instead of
being dropped, so a bucket smaller than one batch still trains.
"""

from __future__ import annotations

from typing import Sequence




def bucket_ceiling(n_joints: int, buckets: Sequence[int]) -> int:
    """Smallest bucket ceiling that holds ``n_joints`` joints."""
    for ceiling in buckets:
        if n_joints <= ceiling:
            return int(ceiling)
    raise ValueError(f"{n_joints} joints exceed the largest joint bucket {buckets[-1]}")

