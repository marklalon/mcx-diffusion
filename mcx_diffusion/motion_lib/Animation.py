"""Skeletal animation container and forward kinematics.

An :class:`Animation` holds F frames of J joints:

    rotations : (F, J) Quaternions  local joint rotations
    positions : (F, J, 3) ndarray   local joint translations
    orients   : (J,) Quaternions    rest-pose local rotations
    offsets   : (J, 3) ndarray      rest-pose local translations
    parents   : (J,) int ndarray    parent index per joint, -1 for a root

Forward kinematics composes each joint's local transform onto its parent's
global one. Joints may be listed in any order as long as ``parents`` is a
forest.
"""
import numpy as np

from .Quaternions import Quaternions


class Animation:

    def __init__(self, rotations, positions, orients, offsets, parents):
        self.rotations = rotations
        self.positions = positions
        self.orients = orients
        self.offsets = offsets
        self.parents = parents

    @property
    def shape(self):
        """``(frames, joints)``."""
        return (self.rotations.shape[0], self.rotations.shape[1])

    def __len__(self):
        return len(self.rotations)

    def __getitem__(self, frames):
        """Select frames; the skeleton (orients, offsets, parents) is shared."""
        if isinstance(frames, tuple):
            raise TypeError('Animation supports frame indexing only')
        return Animation(self.rotations[frames], self.positions[frames],
                         self.orients, self.offsets, self.parents)

    def copy(self):
        return Animation(self.rotations.copy(), self.positions.copy(),
                         self.orients.copy(), self.offsets.copy(), self.parents.copy())

    def repeat(self, *args, **kwargs):
        """Repeat frames (numpy ``repeat`` semantics); the skeleton is shared."""
        return Animation(self.rotations.repeat(*args, **kwargs),
                         self.positions.repeat(*args, **kwargs),
                         self.orients, self.offsets, self.parents)


def _topological_order(parents):
    """Joint indices ordered so that every parent precedes its children."""
    parents = [int(p) for p in np.asarray(parents).reshape(-1)]
    if all(p < j for j, p in enumerate(parents)):
        return range(len(parents))
    children = [[] for _ in parents]
    order = [j for j, p in enumerate(parents) if p == -1]
    for j, p in enumerate(parents):
        if p != -1:
            children[p].append(j)
    for j in order:
        order.extend(children[j])
    if len(order) != len(parents):
        raise ValueError('parents does not describe a forest (cycle detected)')
    return order


def transforms_local(anim):
    """Local joint transforms as homogeneous matrices, ``(F, J, 4, 4)``."""
    rotations = anim.rotations.transforms()
    transforms = np.zeros(rotations.shape[:-2] + (4, 4))
    transforms[..., :3, :3] = rotations
    transforms[..., :3, 3] = anim.positions
    transforms[..., 3, 3] = 1.0
    return transforms


def transforms_multiply(t0s, t1s):
    """Batched matrix product of transform arrays."""
    return np.matmul(t0s, t1s)


def transforms_blank(anim):
    """Identity transforms, ``(F, J, 4, 4)``."""
    return np.broadcast_to(np.eye(4), anim.shape + (4, 4)).copy()


def transforms_global(anim):
    """Global joint transforms, ``(F, J, 4, 4)``."""
    local = transforms_local(anim)
    world = transforms_blank(anim)
    for j in _topological_order(anim.parents):
        parent = anim.parents[j]
        world[:, j] = local[:, j] if parent == -1 else transforms_multiply(world[:, parent], local[:, j])
    return world


def positions_global(anim):
    """Global joint positions, ``(F, J, 3)``."""
    return transforms_global(anim)[:, :, :3, 3]


def rotations_global(anim):
    """Global joint rotations, ``(F, J)`` Quaternions."""
    world = Quaternions.id(anim.shape)
    for j in _topological_order(anim.parents):
        parent = anim.parents[j]
        world[:, j] = anim.rotations[:, j] if parent == -1 else world[:, parent] * anim.rotations[:, j]
    return world


def offsets_from_positions(positions, parents):
    """Parent-relative offsets from global positions ``(J, 3)`` or ``(F, J, 3)``.
    Roots keep their global position."""
    parents = np.asarray(parents)
    single = positions.ndim == 2
    if single:
        positions = positions[np.newaxis]
    offsets = positions.copy()
    child = np.flatnonzero(parents != -1)
    offsets[:, child] = positions[:, child] - positions[:, parents[child]]
    return offsets[0] if single else offsets
