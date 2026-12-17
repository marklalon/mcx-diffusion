"""Native glTF 2.0 skeletal reader; no Blender scene or optional glTF library.

``load`` returns the motion_lib contract (total local WXYZ rotations, local
positions, bind orientations/offsets, DFS parents, seconds per frame). Bone
axes, bind-pose guessing, quaternion nlerp and key-time merging deliberately
match Blender's default glTF importer, rather than changing training features.
Mesh/material/image data is never decoded.
"""
from __future__ import annotations

import base64
import json
import struct
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline

from mcx_diffusion.utils.input_error import InputError
from .Animation import Animation
from .Quaternions import Quaternions
from .root_collapse import collapse_root_skeleton

_DTYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
# Resource bounds for untrusted files. Accessor data with a bufferView is bounded
# by the file itself; a zero-initialized (sparse-only) accessor is not.
_MAX_ZERO_ACCESSOR_ELEMENTS = 2**24
# Sampling allocates several (frames, nodes, 4, 4) float64 arrays. The dataset's
# largest clip is ~64k frames x nodes; this allows 16x that (~0.8 GB peak).
_MAX_SAMPLED_FRAME_NODES = 2**20
# Key times and values over all of a clip's channels, counted before they are
# copied. The dataset's largest clip has ~358k; this allows ~12x that.
_MAX_CHANNEL_ELEMENTS = 2**22


def _uint(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise InputError(f'glTF {label} must be a non-negative integer')
    return value


@contextmanager
def _malformed_as_value_error(path):
    """Report a structurally malformed glTF (missing key, wrong JSON type, bad
    index) as the ValueError every other invalid-file check raises."""
    try:
        yield
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise InputError(f'Malformed glTF {Path(path).name}: {type(exc).__name__}: {exc}') from exc
_WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
# The glTF -> Blender coordinate conversion is Rx(90). Blender also appends
# Rx(90) in bone-local space: these cancel when expressing heads/axes back in
# Y-up. Thus the effective bone basis below is exactly the original glTF basis.


def _compose(t, q, s):
    shape = np.broadcast_shapes(np.shape(t)[:-1], np.shape(q)[:-1], np.shape(s)[:-1])
    m = np.broadcast_to(np.eye(4), shape + (4, 4)).copy()
    m[..., :3, :3] = Rotation.from_quat(np.asarray(q).reshape(-1, 4)).as_matrix().reshape(shape + (3, 3)) * np.asarray(s)[..., None, :]
    m[..., :3, 3] = t
    return m


def _decompose(m, *, bind_matrix=False):
    """mathutils-compatible column normalization, including negative determinant."""
    translation = m[..., :3, 3].copy()
    a = np.array(m[..., :3, :3], copy=True)
    s = np.linalg.norm(a, axis=-2)
    s *= np.where(np.linalg.det(a) < 0, -1., 1.)[..., None]
    a /= np.where(np.abs(s) > 1e-15, s, 1)[..., None, :]
    if np.any(np.abs(s) < 1e-15):
        raise InputError('Singular node transform (zero scale) is not supported')
    # Node TRS has no shear, but inverse bind matrices can contain it (including
    # small exporter residuals). Blender's bind-pose guessing decomposes these
    # matrices and discards their scale/shear when constructing edit bones.
    if not bind_matrix and not np.allclose(np.swapaxes(a, -1, -2) @ a, np.eye(3), atol=2e-5):
        raise InputError('Sheared skeletal transform is not supported')
    if bind_matrix:
        # mathutils converts the column-normalized matrix directly to a
        # quaternion, then normalizes that quaternion. SciPy instead projects
        # a non-orthogonal matrix onto SO(3), which differs for sheared binds.
        flat = a.reshape(-1, 3, 3)
        q = np.empty((len(flat), 4))
        diagonal = np.diagonal(flat, axis1=1, axis2=2)
        trace = diagonal.sum(axis=-1)
        # Choose the same stable quaternion component as mathutils. The branch
        # matters for non-orthogonal input even though all branches coincide
        # for an exact rotation matrix.
        lower = diagonal[:, 2] < 0
        largest = np.where(lower, np.where(diagonal[:, 0] > diagonal[:, 1], 0, 1),
                           np.where(diagonal[:, 0] < -diagonal[:, 1], 2, 3))
        positive = largest == 3
        m = flat[positive]
        s4 = 2 * np.sqrt(1 + trace[positive])
        q[positive] = np.stack([(m[:, 2, 1] - m[:, 1, 2]) / s4,
                                (m[:, 0, 2] - m[:, 2, 0]) / s4,
                                (m[:, 1, 0] - m[:, 0, 1]) / s4, s4 / 4], axis=-1)
        for i in range(3):
            selected = ~positive & (largest == i)
            m = flat[selected]
            j, k = (i + 1) % 3, (i + 2) % 3
            s4 = 2 * np.sqrt(1 + m[:, i, i] - m[:, j, j] - m[:, k, k])
            q[selected, i] = s4 / 4
            q[selected, j] = (m[:, j, i] + m[:, i, j]) / s4
            q[selected, k] = (m[:, k, i] + m[:, i, k]) / s4
            q[selected, 3] = (m[:, k, j] - m[:, j, k]) / s4
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        q = q.reshape(a.shape[:-2] + (4,))
    else:
        q = Rotation.from_matrix(a.reshape(-1, 3, 3)).as_quat().reshape(a.shape[:-2] + (4,))
    # mathutils matrix.to_quaternion returns the hemisphere with nonnegative W.
    q *= np.where(q[..., 3:4] < 0, -1., 1.)
    return translation, q, s


class Document:
    """Selective JSON/buffer reader. Accessors support stride, sparse and normalization."""
    def __init__(self, filepath):
        self.path = Path(filepath)
        raw = self.path.read_bytes()
        self.tail = b''
        self.binary = b''
        if self.path.suffix.lower() == '.glb':
            if len(raw) < 20 or struct.unpack_from('<III', raw) != (0x46546C67, 2, len(raw)):
                raise InputError(f'Invalid GLB 2.0 header: {self.path}')
            length, kind = struct.unpack_from('<II', raw, 12)
            if kind != 0x4E4F534A or 20 + length > len(raw):
                raise InputError('Invalid GLB JSON chunk')
            self.data = self._parse_json(raw[20:20 + length], 'GLB JSON chunk')
            self.tail = raw[20 + length:]
            offset = 20 + length
            while offset < len(raw):
                if offset + 8 > len(raw):
                    raise InputError('Truncated GLB chunk')
                size, kind = struct.unpack_from('<II', raw, offset)
                if offset + 8 + size > len(raw):
                    raise InputError('Truncated GLB chunk payload')
                if kind == 0x004E4942:
                    self.binary = raw[offset + 8:offset + 8 + size]
                offset += 8 + size
        elif self.path.suffix.lower() == '.gltf':
            self.data = self._parse_json(raw, 'glTF JSON')
        else:
            raise InputError('GLB reader accepts .glb/.gltf only')
        if not isinstance(self.data, dict) or not isinstance(self.data.get('asset'), dict):
            raise InputError('Invalid glTF JSON: expected an object with an asset')
        if self.data.get('asset', {}).get('version') != '2.0':
            raise InputError('Only glTF 2.0 is supported')
        self._buffers = {}
        self._accessors = {}

    @staticmethod
    def _parse_json(text, label):
        try:
            return json.loads(text)
        except RecursionError:
            raise InputError(f'Invalid {label}: nested too deeply') from None
        except ValueError as exc:  # JSONDecodeError, or bytes that are not valid text.
            raise InputError(f'Invalid {label}: {exc}') from None



    def buffer(self, index):
        if index not in self._buffers:
            desc = self.data['buffers'][index]
            uri = desc.get('uri')
            if uri is None:
                value = self.binary
            elif not isinstance(uri, str):
                raise InputError('glTF buffer uri must be a string')
            elif uri.startswith('data:'):
                try:
                    header, value = uri.split(',', 1)
                    value = base64.b64decode(value) if ';base64' in header else unquote(value).encode()
                except ValueError as exc:  # No comma, or invalid base64.
                    raise InputError(f'Invalid glTF buffer data URI: {exc}') from None
            else:
                if '://' in uri:
                    raise InputError('Remote glTF buffers are not supported')
                value = (self.path.parent / unquote(uri)).read_bytes()
            if len(value) < desc['byteLength']:
                raise InputError('Truncated glTF buffer')
            self._buffers[index] = value
        return self._buffers[index]

    def _view_array(self, view_index, offset, count, width, dtype):
        view = self.data['bufferViews'][view_index]
        if 'EXT_meshopt_compression' in view.get('extensions', {}):
            raise InputError('Compressed skeletal accessors are not supported')
        dtype = np.dtype(dtype)
        count = _uint(count, 'accessor count')
        offset = _uint(offset, 'accessor byteOffset')
        stride = _uint(view.get('byteStride', width * dtype.itemsize), 'bufferView byteStride')
        end = offset + (count - 1) * stride + width * dtype.itemsize if count else offset
        if offset < 0 or end > view['byteLength'] or stride < width * dtype.itemsize:
            raise InputError('Accessor exceeds its buffer view')
        return np.ndarray((count, width), dtype=dtype, buffer=self.buffer(view['buffer']),
                          offset=view.get('byteOffset', 0) + offset,
                          strides=(stride, dtype.itemsize)).copy()

    def accessor(self, index):
        if index in self._accessors:
            return self._accessors[index]
        a = self.data['accessors'][index]
        dtype, width, count = _DTYPES[a['componentType']], _WIDTHS[a['type']], a['count']
        if a['type'] in ('MAT2', 'MAT3') and np.dtype(dtype).itemsize < 4:
            raise InputError('Padded integer matrix accessors are not supported')
        if 'bufferView' in a:
            result = self._view_array(a['bufferView'], a.get('byteOffset', 0), count, width, dtype)
        else:
            if count * width > _MAX_ZERO_ACCESSOR_ELEMENTS:
                raise InputError(f'Accessor without a bufferView is too large: {count} x {a["type"]}')
            result = np.zeros((count, width), dtype=dtype)
        sparse = a.get('sparse')
        if sparse:
            ids, vals = sparse['indices'], sparse['values']
            indices = self._view_array(ids['bufferView'], ids.get('byteOffset', 0), sparse['count'], 1, _DTYPES[ids['componentType']])[:, 0]
            result[indices] = self._view_array(vals['bufferView'], vals.get('byteOffset', 0), sparse['count'], width, dtype)
        if a.get('normalized') and np.issubdtype(result.dtype, np.integer):
            info = np.iinfo(result.dtype)
            result = np.maximum(result.astype(float) / info.max, -1.)
        self._accessors[index] = result
        return result



def skin_mesh_nodes(nodes, order):
    """Skin index -> nodes instancing a mesh with it, in traversal order."""
    found = {}
    for i in order:
        node = nodes[i]
        if 'mesh' in node and 'skin' in node:
            found.setdefault(node['skin'], []).append(i)
    return found


# Median rotation residual (max abs entry) of a candidate IBM frame: below
# _FRAME_FITS it fits; above _FRAME_RULED_OUT (several degrees) it cannot be.
_FRAME_FITS, _FRAME_RULED_OUT = 1e-3, .1


def _frame_residual(authored, frame):
    rotation = (np.linalg.inv(frame) @ authored)[:, :3, :3]
    rotation = rotation / np.linalg.norm(rotation, axis=-2, keepdims=True)
    return float(np.median(np.abs(rotation - np.eye(3)).max(axis=(-2, -1))))


def _affine_frame_residual(authored, frame, joint_span):
    """Compare full frames, scaling translation error by the size of the rig."""
    linear = frame[..., :3, :3]
    scale = np.linalg.norm(linear, axis=-2)
    linear_error = np.max(
        np.abs(authored[..., :3, :3] - linear) / np.maximum(scale[..., None, :], 1e-30),
        axis=(-2, -1),
    )
    translation_error = np.max(np.abs(authored[..., :3, 3] - frame[..., :3, 3]), axis=-1)
    return np.maximum(linear_error, translation_error / joint_span)


def meshless_ibm_rebase(node_world, joints, matrices, meshes, meshless, *, legacy_scale_nodes):
    """The matrix moving a skin's IBMs into the frame a mesh-less skin is read in.

    ``jointRestWorld @ IBM`` must fit the mesh frame and rule out the mesh-less
    frame. For minimal skeleton-only files, recover only a uniform scale
    difference corroborated by an explicitly scaled node.
    """
    joint_world = np.array([node_world[j] for j in joints])
    authored = joint_world @ matrices
    target = node_world[meshless]
    joint_span = max(float(np.ptp(joint_world[:, :3, 3], axis=0).max()), 1e-9)
    if np.median(_affine_frame_residual(authored, target, joint_span)) <= _FRAME_RULED_OUT:
        return None
    if meshes:
        sources = [node_world[mesh] for mesh in meshes]
        residual, index = min((np.median(_affine_frame_residual(authored, source, joint_span)), index)
                              for index, source in enumerate(sources))
        if residual < _FRAME_FITS:
            return np.linalg.inv(sources[index]) @ target
        # Some exporters provide only enough evidence to identify the rotation.
        if _frame_residual(authored, target) > _FRAME_RULED_OUT:
            fits = [source for source in sources if _frame_residual(authored, source) < _FRAME_FITS]
            if len(fits) == 1:
                return np.linalg.inv(fits[0]) @ target
        return None
    if not legacy_scale_nodes or len(joints) < 2:
        return None
    source = authored[0]
    if np.max(_affine_frame_residual(authored, source, joint_span)) >= _FRAME_FITS:
        return None
    # A pure rotation or translation can also be an intentional change in
    # the default pose over the bind. An unrelated empty is common evidence
    # for those transforms, even in a GLB that never had a mesh.
    if np.max(np.abs(source[:3, 3] - target[:3, 3])) >= _FRAME_FITS * joint_span:
        return None
    relative = np.linalg.solve(target[:3, :3], source[:3, :3])
    scale = float(np.trace(relative)) / 3
    if (scale <= 0 or abs(scale - 1) <= _FRAME_RULED_OUT
            or not np.allclose(relative, np.eye(3) * scale, atol=_FRAME_FITS * scale, rtol=0)):
        return None
    candidates = np.asarray([node_world[i] for i in legacy_scale_nodes])
    fits = np.flatnonzero(_affine_frame_residual(source, candidates, joint_span) < _FRAME_FITS)
    if fits.size == 1:
        return np.linalg.inv(candidates[fits[0]]) @ target
    return None


def _stripped_mesh_scale_nodes(data, order, parents, trs, all_joints):
    """Scaled scene nodes that could have supplied a stripped mesh's units."""
    # Only a minimal document (no generator, no meshes or materials) whose mesh
    # was stripped can carry this evidence.
    if (data.get('asset') != {'version': '2.0'}
            or set(data) - {'asset', 'scene', 'scenes', 'nodes', 'skins', 'animations',
                            'accessors', 'bufferViews', 'buffers'}):
        return []
    skeletal_nodes = set(all_joints)
    for i in reversed(order):
        if i in skeletal_nodes:
            skeletal_nodes.add(int(parents[i]))
    candidates = []
    for i in order:
        if i in skeletal_nodes:
            continue
        s = trs[i][2]
        if s[0] > 0 and abs(s[0] - 1) > _FRAME_RULED_OUT and np.allclose(s, s[0], rtol=_FRAME_FITS, atol=0):
            candidates.append(i)
    return candidates


class Rig:
    """The first imported armature."""
    def __init__(self, filepath):
        with _malformed_as_value_error(filepath):
            self._parse(filepath)

    def _parse(self, filepath):
        self.document = Document(filepath)
        data = self.document.data
        self.nodes = data.get('nodes', [])
        self.parent = np.full(len(self.nodes), -1, dtype=int)
        for i, node in enumerate(self.nodes):
            for child in node.get('children', []):
                _uint(child, 'child index')
                if child < 0 or child >= len(self.nodes) or self.parent[child] != -1:
                    raise InputError('Invalid glTF node hierarchy')
                self.parent[child] = i
        self.order = []
        def visit(i, active):
            if i in active:
                raise InputError('Cyclic glTF hierarchy')
            self.order.append(i)
            for child in self.nodes[i].get('children', []):
                visit(child, active | {i})
        for i in np.flatnonzero(self.parent < 0):
            visit(int(i), set())
        if len(self.order) != len(self.nodes):
            raise InputError('Cyclic glTF hierarchy')
        self.trs = []
        for n in self.nodes:
            if 'matrix' in n:
                # JSON writers may serialize whole-valued matrix elements as integers.
                self.trs.append(_decompose(np.array(n['matrix'], dtype=float).reshape(4, 4).T))
            else:
                self.trs.append((np.array(n.get('translation', [0., 0, 0])),
                                 np.array(n.get('rotation', [0., 0, 0, 1])),
                                 np.array(n.get('scale', [1., 1, 1]))))
        def ancestors(i):
            path = [-1]
            while i >= 0:
                path.append(int(i))
                i = self.parent[i]
            return [-1] + list(reversed(path[1:]))
        bones, armatures, armature_names = set(), set(), {}
        self.inv_bind = {-1: np.eye(4)}
        # Blender's importer reads IBMs in the frame of the skin's skeleton parent
        # (or of its armature): an armature-relative bind. Exporters disagree,
        # though. Some write them in the skinned mesh node's frame instead, so
        # an armature rotated -90 X over a root bone rotated +90 X, with the
        # mesh under their unrotated parent, would bind rotated by the armature
        # and a standing rig would lie on the ground. Others (Truebones' FBX->
        # glTF) write a rotated mesh node whose frame the IBMs are not in. The
        # frame is therefore read from the data: jointRestWorld @ IBM is the
        # frame the IBMs were authored in. Blender's frame is kept unless that
        # evidence clearly rules it out and clearly fits the mesh node; then the
        # skin's IBMs are rebased into Blender's frame (``meshless_ibm_rebase``,
        # which skeleton-only exports apply too, since they drop mesh nodes).
        # Build world transforms only if a skin needs frame detection. Minimal
        # skeleton-only files can still have IBMs in the frame of a stripped mesh.
        node_world = None
        skin_mesh = skin_mesh_nodes(self.nodes, self.order)
        all_joints = {j for skin in data.get('skins', []) for j in skin['joints']}
        legacy_scale_nodes = _stripped_mesh_scale_nodes(data, self.order, self.parent, self.trs, all_joints)
        self.meshless_ibm_rebase = {}
        # Each skin's IBMs, read in that skin's own frame. glTF ties a skin's
        # IBMs to the space of the mesh it binds, not to one shared frame, so
        # two skins over the same joints may disagree by a rigid transform (a
        # 3ds Max Biped export binds its head/body skins in Bip001's frame and a
        # full-body one in the armature's). Mixing their IBMs on one parent/
        # child edge rotates everything below it; one skin is chosen below.
        skin_binds = []
        for skin_index, skin in enumerate(data.get('skins', [])):
            joints = skin['joints']
            if not joints:
                continue
            if any(i < 0 or i >= len(self.nodes) for i in joints + ([skin['skeleton']] if 'skeleton' in skin else [])):
                raise InputError('Skin references an invalid node index')
            paths = [ancestors(i) for i in joints + ([skin['skeleton']] if 'skeleton' in skin else [])]
            common = -1
            for group in zip(*paths):
                if len(set(group)) != 1:
                    break
                common = group[0]
            arma = int(self.parent[common]) if common in joints else common
            if arma not in bones:
                armatures.add(arma)
                armature_names[arma] = (self.nodes[arma].get('name') if arma >= 0 else None) or skin.get('name') or 'Armature'
            for joint in joints:
                while joint != arma:
                    bones.add(joint)
                    armatures.discard(joint)
                    joint = int(self.parent[joint])
            if 'inverseBindMatrices' in skin:
                skel = None
                if 'skeleton' in skin:
                    skel = skin['skeleton']
                    skel = int(self.parent[skel]) if skel in joints else skel
                rows = self.document.accessor(skin['inverseBindMatrices'])
                if len(rows) < len(joints):
                    raise InputError('Skin has fewer inverse bind matrices than joints')
                matrices = rows[:len(joints)].reshape(-1, 4, 4).transpose(0, 2, 1)
                # A skeleton parent that is itself a joint gets that joint's IBM,
                # not the identity, so only a non-joint one defines the frame.
                meshes = skin_mesh.get(skin_index, [])
                meshless = skel if skel is not None and skel not in all_joints else arma
                rebase = None
                if (meshes and meshes != [meshless]) or (not meshes and legacy_scale_nodes):
                    if node_world is None:
                        node_world = {-1: np.eye(4)}
                        for i in self.order:
                            node_world[i] = node_world[int(self.parent[i])] @ _compose(*self.trs[i])
                    rebase = meshless_ibm_rebase(
                        node_world, joints, matrices, meshes, meshless,
                        legacy_scale_nodes=legacy_scale_nodes,
                    )
                    if rebase is not None:
                        self.meshless_ibm_rebase[skin_index] = rebase
                skin_binds.append((skel, dict(zip(joints, matrices)), rebase))
        if not armatures:
            raise InputError(f'No skeletal skin/armature found in {filepath}; skeleton-only glTF requires a skin declaring its joints (a mesh is optional)')
        # Pick the armature Blender would: its objects are sorted by name, not
        # by skin or scene traversal order.
        traversal = {i: j for j, i in enumerate([-1] + self.order)}
        self.armature = min(armatures, key=lambda i: (armature_names[i], traversal[i]))
        def belongs(i):
            p = self.parent[i]
            while p in bones:
                p = self.parent[p]
            return p == self.armature
        self.all_bones = [i for i in self.order if i in bones and belongs(i)]
        self.names_by_node = {}
        used = set()
        # Per base name, the suffix to try next: every lower one is taken, so
        # deduplicating N equal names stays linear (and yields the same names).
        next_suffix = {}
        for i in self.all_bones:
            name = self.nodes[i].get('name') or f'Node_{i}'
            base, suffix = name, next_suffix.get(name, 1)
            while name in used:
                name = f'{base}.{suffix:03d}'
                suffix += 1
            next_suffix[base] = suffix
            used.add(name)
            self.names_by_node[i] = name
        roots = [i for i in self.all_bones if self.parent[i] not in bones]
        roots = [c for i in roots for c in (self.nodes[i].get('children', []) if self.names_by_node[i].lower() == 'null' else [i]) if c in bones]
        def subtree(i):
            return 1 + sum(subtree(c) for c in self.nodes[i].get('children', []) if c in bones)
        if not roots:
            raise InputError('No valid skeleton root after skipping null roots')
        root = max(roots, key=subtree)
        self.joints = []
        def append(i):
            self.joints.append(i)
            for c in self.nodes[i].get('children', []):
                if c in bones and 'mesh' not in self.names_by_node[c].lower():
                    append(c)
        append(root)
        index = {i: j for j, i in enumerate(self.joints)}
        self.parents = np.array([index.get(int(self.parent[i]), -1) for i in self.joints], dtype=np.int32)
        self.names = [self.names_by_node[i] for i in self.joints]
        self._select_bind_skin(skin_binds)

    def _select_bind_skin(self, skin_binds):
        """Read the bind pose from one skin: the first holding the root joint,
        then the one covering the most rig joints (the first on a tie).

        Other skins' IBMs may be in another frame, so they are never combined
        with this one. Bones this skin does not list keep their node rest
        transforms, as unskinned bones always have.
        """
        if not skin_binds:
            return
        rig_joints = set(self.joints)
        root = self.joints[0]
        chosen = min(range(len(skin_binds)), key=lambda k: (
            root not in skin_binds[k][1], -len(rig_joints & skin_binds[k][1].keys()), k))
        skel, matrices, rebase = skin_binds[chosen]
        if skel is not None:
            self.inv_bind[skel] = np.eye(4)
        if rebase is not None:
            frame_anchors = self.inv_bind.keys() - matrices.keys()
            has_anchor_edge = any(int(self.parent[i]) in frame_anchors
                                  for i in self.all_bones if i in matrices)
            # Keep the existing rotation-correction path. A scale/translation
            # rebase without an anchor edge cancels between the bound bones,
            # so skip it to preserve the original numeric precision.
            linear = rebase[:3, :3]
            axes = linear / np.linalg.norm(linear, axis=0)
            if has_anchor_edge or np.max(np.abs(axes - np.eye(3))) > _FRAME_RULED_OUT:
                matrices = {i: matrix @ rebase for i, matrix in matrices.items()}
        self.inv_bind.update(matrices)
        self._warn_unbound_bones(skin_binds, chosen)

    def _warn_unbound_bones(self, skin_binds, chosen):
        """Warn when a bone left to its node rest transform is bound differently
        by a skin that was not chosen: the rest pose there follows the node
        graph, which can then differ from the authored bind."""
        disagree = []
        for i in self.all_bones:
            if i in self.inv_bind:
                continue
            p = int(self.parent[i])
            for k, (_, matrices, _) in enumerate(skin_binds):
                if k == chosen or i not in matrices or p not in matrices:
                    continue
                bind = matrices[p] @ np.linalg.inv(matrices[i])
                bind = bind[:3, :3] / np.linalg.norm(bind[:3, :3], axis=0)
                node = Rotation.from_quat(self.trs[i][1]).as_matrix()
                if np.abs(bind - node).max() > _FRAME_RULED_OUT:
                    disagree.append(self.nodes[i].get('name') or f'Node_{i}')
                break
        if disagree:
            shown = ', '.join(disagree[:5]) + (f' (+{len(disagree) - 5} more)' if len(disagree) > 5 else '')
            print(f"\033[33m[WARN] {Path(str(self.document.path)).name}: {len(disagree)} bone(s) outside "
                  f"the skin read for the bind pose use node rest transforms that differ from another "
                  f"skin's bind: {shown}\033[0m")

    def _channels(self, animation):
        animations = self.document.data.get('animations', [])
        if not animations:
            return []
        clip = animations[animation]
        relevant = set(self.all_bones)
        i = self.armature
        while i >= 0:
            relevant.add(i)
            i = int(self.parent[i])
        # Select the channels and size their key arrays from accessor metadata
        # before copying any: channels sharing one sampler would otherwise each
        # copy its arrays, so a small file could demand unbounded memory.
        selected, targets, elements = [], set(), 0
        for ch in clip.get('channels', []):
            target = ch['target']
            if target.get('path') not in ('translation', 'rotation', 'scale') or target.get('node') not in relevant:
                continue
            key = (target['node'], target['path'])
            if key in targets:  # glTF 2.0: each node/path is animated at most once.
                raise InputError(f'Animation targets node {key[0]} {key[1]} more than once')
            targets.add(key)
            sampler = clip['samplers'][ch['sampler']]
            for index in (sampler['input'], sampler['output']):
                accessor = self.document.data['accessors'][index]
                elements += int(accessor['count']) * _WIDTHS[accessor['type']]
            if elements > _MAX_CHANNEL_ELEMENTS:
                raise InputError(f'Animation key data too large: over {_MAX_CHANNEL_ELEMENTS} values')
            selected.append((target, sampler))
        channels = []
        for target, sampler in selected:
            times = self.document.accessor(sampler['input'])[:, 0].astype(float)
            values = self.document.accessor(sampler['output']).astype(float)
            interpolation = sampler.get('interpolation', 'LINEAR')
            if interpolation == 'CUBICSPLINE':
                # Blender discards glTF tangents and uses AUTO / CONT_ACCEL
                # Bezier curves, with constant extrapolation at the endpoints.
                values = values[1::3]
            elif interpolation not in ('LINEAR', 'STEP'):
                raise InputError(f'Unsupported interpolation: {interpolation}')
            if not len(times) or np.any(np.diff(times) <= 0):
                raise InputError('Animation key times must be strictly increasing')
            width = 4 if target['path'] == 'rotation' else 3
            if values.shape != (len(times), width) or not np.all(np.isfinite(values)) or not np.all(np.isfinite(times)):
                raise InputError('Invalid skeletal animation accessor shape or non-finite values')
            if target['path'] == 'rotation':
                values = values.copy()
                for k in range(1, len(values)):
                    if np.dot(values[k - 1], values[k]) < 0:
                        values[k] *= -1
            channels.append((target['node'], target['path'], times, values, interpolation))
        return channels

    def sample(self, animation=0, rest_only=False):
        with _malformed_as_value_error(self.document.path):
            return self._sample(animation, rest_only)

    def _sample(self, animation, rest_only):
        channels = self._channels(animation)
        # Fcurves on the armature object and its pose bones determine sampling;
        # keys on a separate ancestor object do not add samples to this action.
        keys = sorted(t for i, _, ts, _, _ in channels if i in self.all_bones or i == self.armature for t in ts)
        times = []
        for t in keys:
            if not times or t - times[-1] >= 1e-3 / 24.:
                times.append(t)
        times = np.array(times or [0.])
        if rest_only:
            times = times[:1]
        if len(times) * len(self.nodes) > _MAX_SAMPLED_FRAME_NODES:
            raise InputError(f'Animation too large to sample: {len(times)} key times x '
                             f'{len(self.nodes)} nodes exceeds {_MAX_SAMPLED_FRAME_NODES}')
        local = np.broadcast_to(np.eye(4), (len(times), len(self.nodes), 4, 4)).copy()
        trs = [[np.broadcast_to(v, (len(times), len(v))).copy() for v in triplet] for triplet in self.trs]
        for i, path, ts, vs, interp in channels:
            ix = np.clip(np.searchsorted(ts, times, side='right') - 1, 0, len(ts) - 1)
            if interp == 'STEP' or len(ts) == 1:
                value = vs[ix]
            elif interp == 'CUBICSPLINE':
                value = CubicSpline(ts, vs, bc_type='clamped')(np.clip(times, ts[0], ts[-1]))
            else:
                hi = np.minimum(ix + 1, len(ts) - 1)
                weight = np.clip((times - ts[ix]) / np.where(hi == ix, 1., ts[hi] - ts[ix]), 0, 1)
                value = vs[ix] * (1 - weight[:, None]) + vs[hi] * weight[:, None]
            trs[i][{'translation': 0, 'rotation': 1, 'scale': 2}[path]] = value
        for i in self.order:
            local[:, i] = _compose(*trs[i])
        world = local.copy()
        for i in self.order:
            if self.parent[i] >= 0:
                world[:, i] = world[:, self.parent[i]] @ local[:, i]
        self.sample_local = local
        self.sample_world = world
        self.first_local = local[0].copy()
        arma_world = world[:, self.armature] if self.armature >= 0 else np.broadcast_to(np.eye(4), (len(times), 4, 4)).copy()
        self.armature_world = arma_world
        wt, wr, ws = _decompose(arma_world)
        uniform = np.abs(ws).mean(axis=-1)
        correction = _compose(wt / uniform[:, None], wr, np.ones_like(ws))
        arma_inv = np.linalg.inv(arma_world)
        pose = arma_inv[:, None] @ world[:, self.joints]
        # Bind orientations exclude bone scale, as Blender edit bones do. A
        # child's bind translation is in its parent's *scaled* frame, though:
        # Blender drops that scale from the child's head too and restores it
        # through the pose bone's scale, but an Animation has no scale channel,
        # so a scaled bone (an FBX->glTF pelvis at 2.54) would shrink everything
        # below it while the root keeps its height -- the rest pose floats. Each
        # translation is therefore rescaled by the magnitude of its parent's
        # accumulated node scale -- the scale Blender moves onto the pose bone
        # (column norms of the parents' node TRS chain). Magnitudes only: a -1
        # mirror is still the reflection logic's business, and with unit node
        # scales (bind-matrix shear residuals included) nothing changes.
        rest_world, node_chain = {}, {}
        reflection = any(np.any(trs[i][2][0] < 0) for i in self.all_bones)
        for i in self.all_bones:
            p = int(self.parent[i])
            bt, bq, _ = self.trs[i]
            if i in self.inv_bind and p in self.inv_bind:
                bt, bq, _ = _decompose(self.inv_bind[p] @ np.linalg.inv(self.inv_bind[i]), bind_matrix=True)
            if p in node_chain:
                bt = bt * np.linalg.norm(node_chain[p], axis=0)
            linear = _compose(np.zeros(3), self.trs[i][1], self.trs[i][2])[:3, :3]
            node_chain[i] = node_chain[p] @ linear if p in node_chain else linear
            bind = _compose(bt, bq, np.ones(3))
            if reflection:
                sign = np.sign(trs[i][2][0])
                bind = bind @ np.diag([*sign, 1.])
            rest_world[i] = rest_world[p] @ bind if p in rest_world else bind
        self.bind_world = rest_world
        # The accumulated node linear (rotation and scale) chain whose scale the
        # binds drop, so a writer keeping the source skin can restore it.
        self.bind_chain = node_chain
        offsets, orients, positions, rotations = [], [], [], []
        for j, i in enumerate(self.joints):
            p = self.parents[j]
            if p < 0:
                rm = correction[0] @ rest_world[i]
                pm = correction @ pose[:, j]
                parent_rest = parent_pose = None
            else:
                parent_rest = rest_world[self.joints[p]]
                parent_pose = pose[:, p]
                rm = np.linalg.inv(parent_rest) @ rest_world[i]
                pm = np.linalg.inv(parent_pose) @ pose[:, j]
                # The same unscaling as the rest translation above.
                pm[:, :3, 3] *= np.linalg.norm(parent_pose[:, :3, :3], axis=-2)
            if reflection:
                flip = np.diag([-1., 1, 1, 1])
                if parent_rest is not None and np.linalg.det(parent_rest[:3, :3]) < 0:
                    rm = flip @ rm
                if np.linalg.det(rest_world[i][:3, :3]) < 0:
                    rm = rm @ flip
                if parent_pose is not None:
                    mirrored = np.linalg.det(parent_pose[:, :3, :3]) < 0
                    pm[mirrored] = flip @ pm[mirrored]
                mirrored = np.linalg.det(pose[:, j, :3, :3]) < 0
                pm[mirrored] = pm[mirrored] @ flip
            rt, rq, _ = _decompose(rm)
            pt, pq, _ = _decompose(pm)
            offsets.append(rt)
            orients.append(rq[[3, 0, 1, 2]])
            positions.append(pt)
            rotations.append(pq[:, [3, 0, 1, 2]])
        return (np.array(offsets), np.array(orients), np.stack(positions, axis=1),
                np.stack(rotations, axis=1), times, uniform)




def _load_rig(rig, start=None, end=None, collapse_root=True, animation=0):
    offsets, rest, positions, rotations, times, _ = rig.sample(animation)
    names, parents, orients = rig.names, rig.parents, Quaternions(rest)
    frametime = float(np.median(np.diff(times))) if len(times) > 1 else 1. / 24.
    if collapse_root:
        names, parents, offsets, rotations, positions, orients = collapse_root_skeleton(
            names, parents, offsets, rotations, positions, orients, warn_path=str(rig.document.path))
    anim = Animation(Quaternions(rotations), positions, orients, offsets, parents)
    if start is not None or end is not None:
        anim = anim[start:end]
    return anim, names, frametime


def load(filepath, start=None, end=None, order=None, world=True, collapse_root=True, *, animation=0):
    """Return ``(Animation, names, frametime)`` without importing bpy.

    ``order``/``world`` are accepted and ignored. glTF
    animation zero is the default. Unsupported skeletal encodings fail explicitly;
    there is no implicit Blender fallback. Mesh-only files have no skeleton.
    """
    return _load_rig(Rig(filepath), start, end, collapse_root, animation)



def skeleton_metadata(filepath):
    """Return names, parents, bind offsets and WXYZ rotations without allocating a full clip."""
    rig = Rig(filepath)
    offsets, rest, *_ = rig.sample(rest_only=True)
    return rig.names, rig.parents, offsets, rest



def save(filepath, animation, names, frametime=1. / 30.):
    """Write total local transforms as a skeleton-only GLB, without Blender."""
    from .glb_writer import save_animation
    save_animation(filepath, animation, names, frametime)
