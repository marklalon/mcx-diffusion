"""Array-of-quaternions type used by the motion code.

``Quaternions`` wraps a float ndarray of shape ``(..., 4)`` laid out as
``(w, x, y, z)`` and gives it rotation semantics:

* ``q * r``  Hamilton product (numpy broadcasting over the leading axes)
* ``q * v``  rotate 3-vectors ``v`` (an ndarray whose last axis is 3)
* ``q * s``  scale the rotation by scalar(s) ``s`` (slerp from identity)
* ``-q``     conjugate, which is the inverse of a unit quaternion
* ``q / r``  ``q * -r``
* ``abs(q)`` unit quaternion on the ``w >= 0`` hemisphere

Indexing applies to the leading (non-quaternion) axes and returns another
``Quaternions``. A single quaternion is always stored with shape ``(1, 4)``.
"""
import numpy as np


class Quaternions:

    def __init__(self, qs):
        if isinstance(qs, Quaternions):
            qs = qs.qs
        elif not isinstance(qs, np.ndarray):
            raise TypeError(f'Quaternions needs an ndarray or Quaternions, not {type(qs).__name__}')
        self.qs = qs[np.newaxis] if qs.ndim == 1 else qs

    def __repr__(self):
        return f'Quaternions({self.qs!r})'

    __str__ = __repr__

    # -- container protocol -------------------------------------------------

    @property
    def shape(self):
        return self.qs.shape[:-1]

    def __len__(self):
        return len(self.qs)

    def __iter__(self):
        return iter(self.qs)

    def __getitem__(self, k):
        return Quaternions(self.qs[k])

    def __setitem__(self, k, v):
        self.qs[k] = v.qs

    def __eq__(self, other):
        return self.qs == other.qs

    def __ne__(self, other):
        return self.qs != other.qs

    def copy(self):
        return Quaternions(self.qs.copy())

    def repeat(self, n, **kwargs):
        return Quaternions(self.qs.repeat(n, **kwargs))

    # -- components ---------------------------------------------------------

    @property
    def reals(self):
        return self.qs[..., 0]

    @property
    def imaginaries(self):
        return self.qs[..., 1:4]

    @property
    def lengths(self):
        return np.sum(self.qs ** 2.0, axis=-1) ** 0.5

    def dot(self, other):
        return np.sum(self.qs * other.qs, axis=-1)

    def normalized(self):
        lengths = self.lengths[..., np.newaxis]
        lengths[lengths == 0] = 1  # leave zero quaternions untouched
        return Quaternions(self.qs / lengths)

    # -- algebra ------------------------------------------------------------

    def __neg__(self):
        return Quaternions(self.qs * np.array([1, -1, -1, -1]))

    def __abs__(self):
        unit = self.normalized()
        flip = unit.qs[..., 0] < 0
        unit.qs[flip] = -unit.qs[flip]
        return unit

    def __mul__(self, other):
        if isinstance(other, Quaternions):
            return Quaternions(_hamilton(self.qs, other.qs))
        if isinstance(other, np.ndarray) and other.shape[-1] == 3:
            pure = np.concatenate([np.zeros(other.shape[:-1] + (1,)), other], axis=-1)
            return _hamilton(self.qs, _hamilton(pure, (-self).qs))[..., 1:4]
        if isinstance(other, (np.ndarray, float)):
            return Quaternions.slerp(Quaternions.id_like(self), self, other)
        raise TypeError(f'Cannot multiply Quaternions by {type(other).__name__}')

    def __truediv__(self, other):
        if isinstance(other, Quaternions):
            return self * (-other)
        if isinstance(other, (np.ndarray, float)):
            return self * (1.0 / other)
        raise TypeError(f'Cannot divide Quaternions by {type(other).__name__}')

    # Composition is also spelled + and -.
    __add__ = __mul__
    __sub__ = __truediv__

    # -- conversions --------------------------------------------------------

    def log(self):
        """Half-angle axis vectors: ``exp(q.log())`` recovers ``abs(q)``."""
        unit = abs(self)
        vec = unit.imaginaries
        sin_half = np.sqrt(np.sum(vec ** 2, axis=-1))
        half_angle = np.arctan2(sin_half, unit.reals)
        return vec * (half_angle / (sin_half + 1e-10))[..., np.newaxis]

    def transforms(self):
        """Rotation matrices of shape ``(..., 3, 3)``."""
        from mcx_diffusion.utils.rotation_numpy import quat_to_matrix_wxyz_np

        return quat_to_matrix_wxyz_np(self.qs)

    def rotation_matrix(self, cont6d=False):
        """Rotation matrices ``(..., 3, 3)``, or with ``cont6d`` the continuous
        6D form ``(..., 6)``: the first two matrix columns, concatenated."""
        matrices = self.transforms()
        if cont6d:
            return np.concatenate([matrices[..., 0], matrices[..., 1]], axis=-1)
        return matrices

    # -- constructors -------------------------------------------------------

    @classmethod
    def id(cls, n):
        """Identity quaternions; ``n`` is a length or a shape tuple."""
        if isinstance(n, (int, np.integer)):
            n = (int(n),)
        elif not isinstance(n, tuple):
            raise TypeError(f'Cannot build identity Quaternions from {type(n).__name__}')
        qs = np.zeros(n + (4,))
        qs[..., 0] = 1.0
        return cls(qs)

    @classmethod
    def id_like(cls, q):
        return cls.id(tuple(q.shape))

    @classmethod
    def exp(cls, ws):
        """Inverse of :meth:`log`: half-angle axis vectors to unit quaternions."""
        ws = np.asarray(ws, dtype=np.float64)
        half_angle = np.sqrt(np.sum(ws ** 2, axis=-1))
        safe = np.where(half_angle == 0, 1.0, half_angle)
        sinc = np.where(half_angle == 0, 1.0, np.sin(half_angle) / safe)
        qs = np.concatenate([np.cos(half_angle)[..., np.newaxis], ws * sinc[..., np.newaxis]], axis=-1)
        return cls(qs).normalized()

    @classmethod
    def from_angle_axis(cls, angles, axis):
        axis = axis / (np.sqrt(np.sum(axis ** 2, axis=-1)) + 1e-10)[..., np.newaxis]
        half = angles / 2.0
        return cls(np.concatenate([np.cos(half)[..., np.newaxis], axis * np.sin(half)[..., np.newaxis]], axis=-1))

    @classmethod
    def from_transforms(cls, ts):
        """Quaternions from rotation matrices of shape ``(..., 3, 3)``."""
        from mcx_diffusion.utils.rotation_numpy import matrix_to_quat_wxyz_np

        return cls(matrix_to_quat_wxyz_np(np.asarray(ts, dtype=np.float64)))

    @classmethod
    def slerp(cls, q0s, q1s, a):
        """Spherical interpolation from ``q0s`` (``a = 0``) to ``q1s`` (``a = 1``)
        along the shorter arc. Nearly parallel pairs fall back to linear blending."""
        a = np.asarray(a, dtype=np.float64)
        shape = np.broadcast_shapes(q0s.shape, q1s.shape, a.shape)
        q0 = np.broadcast_to(q0s.qs, shape + (4,))
        q1 = np.array(np.broadcast_to(q1s.qs, shape + (4,)))
        a = np.broadcast_to(a, shape)

        cos = np.sum(q0 * q1, axis=-1)
        opposite = cos < 0.0
        cos[opposite] = -cos[opposite]
        q1[opposite] = -q1[opposite]

        w0 = np.empty(shape)
        w1 = np.empty(shape)
        linear = (1.0 - cos) < 0.01
        w0[linear] = 1.0 - a[linear]
        w1[linear] = a[linear]
        omega = np.arccos(cos[~linear])
        sin_omega = np.sin(omega)
        w0[~linear] = np.sin((1.0 - a[~linear]) * omega) / sin_omega
        w1[~linear] = np.sin(a[~linear] * omega) / sin_omega

        return cls(w0[..., np.newaxis] * q0 + w1[..., np.newaxis] * q1)


def _hamilton(p, q):
    """Hamilton product ``p q`` of (w, x, y, z) arrays, broadcast over leading axes.

    Each component is summed in a fixed order so results are reproducible
    to the last bit."""
    pw, px, py, pz = np.moveaxis(p, -1, 0)
    qw, qx, qy, qz = np.moveaxis(q, -1, 0)
    return np.stack([
        qw * pw - qx * px - qy * py - qz * pz,
        qw * px + qx * pw - qy * pz + qz * py,
        qw * py + qx * pz + qy * pw - qz * px,
        qw * pz - qx * py + qy * px + qz * pw,
    ], axis=-1).astype(np.float64, copy=False)
