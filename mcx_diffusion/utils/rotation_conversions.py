# This code is based on https://github.com/Mathux/ACTOR.git
# Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
# Licensed under the BSD license of PyTorch3D; see LICENSES/PyTorch3D-BSD.txt.

import numpy as np 
import torch
import torch.nn.functional as F


"""
The transformation matrices returned from the functions in this file assume
the points on which the transformation will be applied are column vectors.
i.e. the R matrix is structured as

    R = [
            [Rxx, Rxy, Rxz],
            [Ryx, Ryy, Ryz],
            [Rzx, Rzy, Rzz],
        ]  # (3, 3)

This matrix can be applied to column vectors by post multiplication
by the points e.g.

    points = [[0], [1], [2]]  # (3 x 1) xyz coordinates of a point
    transformed_points = R * points

To apply the same matrix to points which are row vectors, the R matrix
can be transposed and pre multiplied by the points:

e.g.
    points = [[0, 1, 2]]  # (1 x 3) xyz coordinates of a point
    transformed_points = points * R.transpose(1, 0)
"""


def _cross_np(a, b):
    """``np.cross(a, b, axis=-1)`` for 3-vectors, the same arithmetic without
    its axis bookkeeping."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


def rotation_6d_to_matrix_np(cont6d):
    assert cont6d.shape[-1] == 6, "The last dimension must be 6"
    epsilon = 1e-8
    x_raw = cont6d[..., 0:3]
    y_raw = cont6d[..., 3:6]
    x_norm = np.sqrt(np.square(x_raw).sum(axis=-1, keepdims=True))
    x = np.zeros_like(x_raw)
    np.divide(x_raw, x_norm, out=x, where=x_norm > epsilon)
    z = _cross_np(x, y_raw)
    z_norm = np.sqrt(np.square(z).sum(axis=-1, keepdims=True))
    z_normed = np.zeros_like(z)
    np.divide(z, z_norm, out=z_normed, where=z_norm > epsilon)
    z = z_normed
    y = _cross_np(z, x)
    return np.stack([x, y, z], axis=-1)

def rotation_6d_to_matrix_safe(cont6d):
    assert cont6d.shape[-1] == 6, "The last dimension must be 6"
    epsilon = 1e-6
    fallback_threshold = 1e-4
    cont6d = torch.nan_to_num(cont6d)
    x_raw = cont6d[..., 0:3]
    y_raw = cont6d[..., 3:6]

    # A zero first axis used to produce a zero matrix and a stationary point
    # in rotation-step losses. Anchor only the undefined neighbourhood to +X.
    # Adding the raw vector (rather than replacing it) keeps a true derivative.
    x_anchor = torch.zeros_like(x_raw)
    x_anchor[..., 0] = 1.0
    x_degenerate = torch.linalg.vector_norm(x_raw, dim=-1, keepdim=True) <= fallback_threshold
    x_input = torch.where(x_degenerate, x_raw + x_anchor, x_raw)
    x = F.normalize(x_input, dim=-1, eps=epsilon)
    y = y_raw - (x * y_raw).sum(dim=-1, keepdim=True) * x

    # Near-collinear 6D inputs make the Gram-Schmidt residual almost zero,
    # which can produce enormous gradients during normalization.
    abs_x = x.abs()
    fallback_axis = torch.zeros_like(x)
    use_x_axis = (abs_x[..., 0] <= abs_x[..., 1]) & (abs_x[..., 0] <= abs_x[..., 2])
    use_y_axis = (abs_x[..., 1] < abs_x[..., 0]) & (abs_x[..., 1] <= abs_x[..., 2])
    fallback_axis[..., 0] = use_x_axis.to(x.dtype)
    fallback_axis[..., 1] = use_y_axis.to(x.dtype)
    fallback_axis[..., 2] = (~(use_x_axis | use_y_axis)).to(x.dtype)
    # In the +X anchored neighbourhood use +Y consistently; an argmin tie
    # between Y/Z would otherwise introduce a discontinuity exactly at zero.
    y_anchor = torch.zeros_like(y_raw)
    y_anchor[..., 1] = 1.0
    fallback_axis = torch.where(x_degenerate, y_anchor, fallback_axis)
    fallback_y = fallback_axis - (fallback_axis * x).sum(dim=-1, keepdim=True) * x

    y_norm = torch.linalg.norm(y, dim=-1, keepdims=True)
    # Keep the residual's derivative in the fallback branch too. At zero the
    # result is identity, with finite gradients in all three tangent directions.
    y = torch.where(y_norm > fallback_threshold, y, y + fallback_y)
    y = F.normalize(y, dim=-1, eps=epsilon)
    z = F.normalize(torch.cross(x, y, dim=-1), dim=-1, eps=epsilon)

    x = x[..., None]
    y = y[..., None]
    z = z[..., None]

    mat = torch.cat([x, y, z], dim=-1)
    return mat

