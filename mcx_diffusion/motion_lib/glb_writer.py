"""Native GLB resource packaging and skeletal animation writing.

Template meshes stay in their original vertex/bind coordinate system: animation
is changed in joint space rather than round-tripping geometry through Blender.
"""
from __future__ import annotations

import base64
import copy
import mimetypes
import struct
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from .GLB import _compose, _decompose


def write_glb_bytes(target, data):
    """Write finished GLB *data* to a path, or to a writable binary stream."""
    if hasattr(target, 'write'):
        target.write(data)
        return
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


class Builder:
    def __init__(self, document=None):
        self.data = copy.deepcopy(document.data) if document else {
            'asset': {'version': '2.0', 'generator': 'mcx-diffusion'},
            'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [],
        }
        self.blob = bytearray()
        self.extra_chunks = b''
        if document:
            # Consolidate external/data-URI buffers without decoding geometry.
            bases = [self.append(document.buffer(i)[:desc['byteLength']])
                     for i, desc in enumerate(self.data.get('buffers', []))]
            for view in self.data.get('bufferViews', []):
                view['byteOffset'] = bases[view['buffer']] + view.get('byteOffset', 0)
                view['buffer'] = 0
                compressed = view.get('extensions', {}).get('EXT_meshopt_compression')
                if compressed:
                    compressed['byteOffset'] += bases[compressed['buffer']]
                    compressed['buffer'] = 0
            for image in self.data.get('images', []):
                uri = image.pop('uri', None)
                if uri is None:
                    continue
                if uri.startswith('data:'):
                    header, encoded = uri.split(',', 1)
                    payload = base64.b64decode(encoded) if ';base64' in header else unquote(encoded).encode()
                    mime = header[5:].split(';')[0]
                else:
                    if '://' in uri:
                        raise ValueError('Remote glTF images are not supported')
                    payload = (document.path.parent / unquote(uri)).read_bytes()
                    mime = mimetypes.guess_type(unquote(uri))[0]
                if not mime:
                    raise ValueError(f'Cannot determine glTF image MIME type: {uri}')
                image.update(bufferView=self.view(payload), mimeType=mime)
            offset = 0
            while offset < len(document.tail):
                size, kind = struct.unpack_from('<II', document.tail, offset)
                if kind != 0x004E4942:
                    self.extra_chunks += document.tail[offset:offset + 8 + size]
                offset += 8 + size
        self.data['buffers'] = [{'byteLength': len(self.blob)}]

    def append(self, payload):
        self.blob.extend(b'\0' * (-len(self.blob) % 4))
        offset = len(self.blob)
        self.blob.extend(payload)
        return offset

    def view(self, payload):
        offset = self.append(payload)
        views = self.data.setdefault('bufferViews', [])
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(payload)})
        return len(views) - 1

    def accessor(self, values, kind, *, component=5126, bounds=False):
        dtype = {5126: '<f4', 5123: '<u2', 5125: '<u4'}[component]
        values = np.asarray(values, dtype=dtype)
        if not np.all(np.isfinite(values)):
            raise ValueError('Cannot export non-finite accessor values')
        entry = {'bufferView': self.view(values.tobytes()), 'componentType': component,
                 'count': len(values), 'type': kind}
        if bounds:
            rows = values.reshape(len(values), -1)
            entry.update(min=rows.min(axis=0).tolist(), max=rows.max(axis=0).tolist())
        self.data.setdefault('accessors', []).append(entry)
        return len(self.data['accessors']) - 1

    def animation(self, times, channels):
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times.astype('<f4')) <= 0):
            raise ValueError('Export times must be finite and strictly increasing in float32')
        time_input = self.accessor(times, 'SCALAR', bounds=True)
        samplers, targets = [], []
        for node, path, values in channels:
            values = np.asarray(values, dtype=float).copy()
            if path == 'rotation':
                norms = np.linalg.norm(values, axis=-1, keepdims=True)
                if np.any(norms < 1e-15):
                    raise ValueError('Cannot export zero-length quaternions')
                values /= norms
                # Continuous hemispheres prevent interpolation across antipodes.
                signs = np.where(np.sum(values[1:] * values[:-1], axis=-1) < 0, -1., 1.)
                values[1:] *= np.cumprod(signs)[:, None]
            width = 4 if path == 'rotation' else 3
            if values.shape != (len(times), width):
                raise ValueError(f'Invalid {path} channel shape: {values.shape}')
            output = self.accessor(values, f'VEC{width}')
            targets.append({'sampler': len(samplers), 'target': {'node': int(node), 'path': path}})
            samplers.append({'input': time_input, 'output': output, 'interpolation': 'LINEAR'})
        self.data['animations'] = [{'name': 'Animation', 'samplers': samplers, 'channels': targets}]

    def write(self, filepath):
        """Write the GLB to a ``.glb`` path or a writable binary stream."""
        import json
        if not hasattr(filepath, 'write') and Path(filepath).suffix.lower() != '.glb':
            raise ValueError('Native GLB export requires a .glb output path')
        for node in self.data.get('nodes', []):
            if not node.get('children'):
                node.pop('children', None)
        self.data['buffers'][0]['byteLength'] = len(self.blob)
        text = json.dumps(self.data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf8')
        text += b' ' * (-len(text) % 4)
        binary = bytes(self.blob) + b'\0' * (-len(self.blob) % 4)
        chunks = struct.pack('<II', len(text), 0x4E4F534A) + text
        chunks += struct.pack('<II', len(binary), 0x004E4942) + binary + self.extra_chunks
        write_glb_bytes(filepath, struct.pack('<III', 0x46546C67, 2, len(chunks) + 12) + chunks)

    def skeleton_resources_only(self, document, ibm_rebase=None):
        """Drop unused geometry/image payloads in a skeleton-only companion.

        Skin IBMs may have been rewritten by pruning, so copy them from this
        builder's views rather than from the original document's accessors.
        ``ibm_rebase`` is ``Rig.meshless_ibm_rebase``, as in ``skeleton_builder``.
        """
        skins = self.data.get('skins', [])
        matrices = []
        for skin in skins:
            index = skin.get('inverseBindMatrices')
            if index is None:
                matrices.append(None)
            elif index < len(document.data.get('accessors', [])):
                matrices.append(document.accessor(index))
            else:
                accessor = self.data['accessors'][index]
                view = self.data['bufferViews'][accessor['bufferView']]
                matrices.append(np.frombuffer(self.blob, dtype='<f4', count=accessor['count'] * 16,
                                              offset=view['byteOffset']).reshape(-1, 16).copy())
        self.blob.clear()
        self.extra_chunks = b''
        self.data['accessors'] = []
        self.data['bufferViews'] = []
        # Resource extensions such as compression/texture codecs no longer have
        # any mesh/material objects that use them in a skeleton-only output.
        for key in ('extensionsUsed', 'extensionsRequired', 'extensions'):
            self.data.pop(key, None)
        for obj in [self.data['asset'], *self.data.get('nodes', []), *self.data.get('scenes', []), *skins]:
            obj.pop('extensions', None)
        for skin_index, (skin, matrix) in enumerate(zip(skins, matrices)):
            if matrix is None:
                continue
            rebase = (ibm_rebase or {}).get(skin_index)
            if rebase is not None:
                matrix = _rebase_ibms(matrix, rebase)
            skin['inverseBindMatrices'] = self.accessor(matrix, 'MAT4')


def _rebase_ibms(rows, rebase):
    """Right-multiply ``rebase`` onto IBM accessor rows (column-major, so IBM^T)."""
    transposed = np.asarray(rows, dtype=float).reshape(-1, 4, 4)
    return (np.asarray(rebase, dtype=float).T @ transposed).reshape(-1, 16)



def set_transform(node, matrix):
    t, q, s = _decompose(np.asarray(matrix, dtype=float))
    node.pop('matrix', None)
    node.update(translation=t.tolist(), rotation=q.tolist(), scale=s.tolist())


def world_matrices(local, parents, order):
    world = np.array(local, copy=True)
    for i in order:
        if parents[i] >= 0:
            world[..., i, :, :] = world[..., parents[i], :, :] @ local[..., i, :, :]
    return world


def save_animation(filepath, animation, names, frametime):
    names = list(names)
    parents = np.asarray(animation.parents, dtype=int)
    positions = np.asarray(animation.positions, dtype=float)
    rotations = np.asarray(animation.rotations.qs, dtype=float)
    count = len(names)
    if count == 0 or len(set(names)) != count or any(not isinstance(n, str) or not n for n in names):
        raise ValueError('Skeleton needs nonempty unique joint names')
    if parents.shape != (count,) or positions.shape[1:] != (count, 3) or rotations.shape != positions.shape[:2] + (4,):
        raise ValueError('Animation shapes do not match the skeleton')
    if not len(positions) or not np.isfinite(frametime) or frametime <= 0:
        raise ValueError('Export requires at least one frame and a positive frame time')
    if np.any((parents >= np.arange(count)) | (parents < -1)):
        raise ValueError('Skeleton must be in parent-before-child order')
    builder = Builder()
    nodes = builder.data['nodes']
    nodes.append({'name': 'Armature', 'children': (np.flatnonzero(parents < 0) + 1).tolist()})
    rest = _compose(animation.offsets, animation.orients.qs[:, [1, 2, 3, 0]], np.ones((count, 3)))
    rest_world = world_matrices(rest, parents, range(count))
    for i, name in enumerate(names):
        node = {'name': name, 'children': (np.flatnonzero(parents == i) + 1).tolist()}
        set_transform(node, rest[i])
        nodes.append(node)
    ibm = builder.accessor(np.linalg.inv(rest_world).transpose(0, 2, 1).reshape(count, 16), 'MAT4')
    # An unused skin still defines actual bones for Blender/native importers;
    # no fake mesh is needed for a skeleton-only animation.
    builder.data['skins'] = [{'joints': list(range(1, count + 1)), 'skeleton': 0, 'inverseBindMatrices': ibm}]
    channels = []
    for i in range(count):
        channels.extend([(i + 1, 'translation', positions[:, i]), (i + 1, 'rotation', rotations[:, i, [1, 2, 3, 0]])])
    builder.animation(np.arange(len(positions)) * frametime, channels)
    builder.write(filepath)


def write_template(filepath, rig, positions, rotations, *, names=None, keep_nodes=None,
                   armature_world=None, export_mesh=True, fps=30.):
    """Write proper corrected-armature local transforms onto a source glTF skin.

    The mesh, materials, images, primitive modes, extra attributes and skin bind
    matrices are kept. Reflection is restored in joint matrices before skinning.
    """
    builder = Builder(rig.document)
    data, nodes = builder.data, builder.data['nodes']
    # Match the existing animation exporter: scene lights/cameras do not travel
    # into restored character clips.
    data.pop('cameras', None)
    data.get('extensions', {}).pop('KHR_lights_punctual', None)
    if 'extensions' in data and not data['extensions']:
        data.pop('extensions')
    for key in ('extensionsUsed', 'extensionsRequired'):
        if key in data:
            data[key] = [e for e in data[key] if e != 'KHR_lights_punctual']
            if not data[key]:
                data.pop(key)
    for node in nodes:
        node.pop('camera', None)
        node.get('extensions', {}).pop('KHR_lights_punctual', None)
        if 'extensions' in node and not node['extensions']:
            node.pop('extensions')
    original_world = world_matrices(rig.first_local, rig.parent, rig.order)
    old_arm = rig.armature_world[0]
    arm = old_arm if armature_world is None else np.asarray(armature_world)
    t, q, s = _decompose(arm)
    correction = _compose(t / np.abs(s).mean(), q, np.ones(3))
    # Freeze imported object animation at its first sample, as export replaces
    # all source actions. Mesh morph targets/weights retain their static values.
    for i in rig.order:
        # Static unrelated matrix nodes can legitimately contain shear.
        nodes[i].pop('translation', None)
        nodes[i].pop('rotation', None)
        nodes[i].pop('scale', None)
        nodes[i]['matrix'] = rig.first_local[i].T.reshape(-1).tolist()
    if rig.armature < 0:
        # A virtual glTF scene root needs an explicit wrapper to hold similarity.
        wrapper = len(nodes)
        nodes.append({'name': 'Armature', 'matrix': arm.T.reshape(-1).tolist(),
                      'children': np.flatnonzero(rig.parent < 0).tolist()})
        for scene in data.get('scenes', []):
            scene['nodes'] = [wrapper]
    else:
        p = int(rig.parent[rig.armature])
        matrix = np.linalg.inv(original_world[p]) @ arm if p >= 0 else arm
        nodes[rig.armature]['matrix'] = matrix.T.reshape(-1).tolist()
    local_pose = _compose(positions, rotations[..., [1, 2, 3, 0]], np.ones_like(positions))
    pose_world = world_matrices(local_pose, rig.parents, range(len(rig.joints)))
    pose_world = np.linalg.inv(correction) @ pose_world
    selected = {i: j for j, i in enumerate(rig.joints)}
    # rig.bind_world and the pose are unscaled frames: true (armature-unit) bone
    # lengths, no node scale. The kept skin IBMs still bind the source's scaled
    # joints (e.g. Jian's Root at 6.25), so the node scale must be written back.
    # Putting it on world frames only works for uniform scale: under a
    # nonuniform parent the true world is sheared. So rebuild glTF's own chain
    # instead, G_i = G_p @ [R, t / |G_p columns|] @ S_i, where [R, t] is the
    # unscaled local (inv(U_p) @ U_i) and S_i the bone's node scale magnitudes
    # (sign stays in the unscaled frames' reflection handling). Dividing by
    # G_p's column norms undoes Rig's rescale of child translations; with unit
    # scales G == U.
    bind_world = rig.bind_world
    chain = rig.bind_chain
    pose_raw, pose_frame, rest_raw = {}, {}, {}
    channels = []

    def scaled_local(parent_raw, parent_frame, frame, scale):
        local = np.linalg.solve(parent_frame, frame) if parent_frame is not None else np.array(frame, dtype=float)
        if parent_raw is not None:
            local[..., :3, 3] /= np.linalg.norm(parent_raw[..., :3, :3], axis=-2)
        return local @ scale
    kept = set(rig.all_bones) if keep_nodes is None else set(keep_nodes)
    # Pruning reparenting keeps world rest/pose frames and node indices stable.
    new_parent = {}
    for i in rig.all_bones:
        p = int(rig.parent[i])
        while p in bind_world and p not in kept:
            p = int(rig.parent[p])
        new_parent[i] = p
    removed = set(rig.all_bones) - kept
    for node in nodes:
        node['children'] = [c for c in node.get('children', []) if c not in removed and c not in kept]
    for i in rig.all_bones:
        if i not in kept:
            nodes[i].pop('children', None)
            continue
        p = new_parent[i]
        # No stored bone parent means the selected armature (or virtual wrapper).
        attach = p if p >= 0 else (wrapper if rig.armature < 0 else rig.armature)
        nodes[attach].setdefault('children', []).append(i)
        has_parent = p in kept
        rest_parent = bind_world[p] if has_parent else np.eye(4)
        # Node scale relative to the kept parent (pruned bones' scale included).
        relative = np.linalg.solve(chain[p], chain[i]) if has_parent else chain[i]
        scale = np.diag([*np.linalg.norm(relative, axis=0), 1.])
        rest_local = scaled_local(rest_raw.get(p), rest_parent if has_parent else None, bind_world[i], scale)
        rest_raw[i] = rest_raw[p] @ rest_local if has_parent else rest_local
        set_transform(nodes[i], rest_local)
        if names is not None and i in selected:
            nodes[i]['name'] = names[selected[i]]
        if i in selected:
            frame = pose_world[:, selected[i]].copy()
            if np.linalg.det(bind_world[i][:3, :3]) < 0:
                frame = frame @ np.diag([-1., 1, 1, 1])
            local = scaled_local(pose_raw.get(p), pose_frame.get(p), frame, scale)
        else:
            # Not animated: keep the written bind local (scale included) and
            # follow the parent. Rescaling by the posed parent's column norms
            # would slide it whenever a nonuniform ancestor rotates.
            local = np.broadcast_to(rest_local, (len(positions), 4, 4))
            unscaled_rest = np.linalg.inv(rest_parent) @ bind_world[i]
            frame = (pose_frame[p] @ unscaled_rest if p in pose_frame
                     else np.broadcast_to(unscaled_rest, (len(positions), 4, 4)))
        pose_frame[i] = frame
        pose_raw[i] = pose_raw[p] @ local if p in pose_raw else local
        lt, lq, ls = _decompose(local)
        channels.extend([(i, 'translation', lt), (i, 'rotation', lq), (i, 'scale', ls)])
    for scene in data.get('scenes', []):
        scene['nodes'] = [i for i in scene.get('nodes', []) if i not in removed]
    if removed:
        _prune_skin(builder, rig, kept, removed)
    if not export_mesh:
        for node in nodes:
            for key in ('mesh', 'skin', 'weights'):
                node.pop(key, None)
        for key in ('meshes', 'materials', 'textures', 'images', 'samplers'):
            data.pop(key, None)
        builder.skeleton_resources_only(rig.document, ibm_rebase=rig.meshless_ibm_rebase)
    builder.animation(np.arange(len(positions)) / fps, channels)
    builder.write(filepath)


def _prune_skin(builder, rig, kept, removed):
    """Redirect removed influences to the nearest kept ancestor and renormalize."""
    for skin_index, skin in enumerate(builder.data.get('skins', [])):
        joints = skin['joints']
        if not (set(joints) & removed):
            continue
        remaining = [i for i in joints if i not in removed]
        if not remaining:
            raise ValueError('Pruning would remove every joint of a skin')
        slots = {i: j for j, i in enumerate(remaining)}
        remap = []
        for i in joints:
            p = i
            while p in removed:
                p = int(rig.parent[p])
            remap.append(slots.get(p, -1))
        remap = np.array(remap)
        if 'inverseBindMatrices' in skin:
            matrices = rig.document.accessor(skin['inverseBindMatrices'])
            skin['inverseBindMatrices'] = builder.accessor(matrices[[k for k, i in enumerate(joints) if i not in removed]], 'MAT4')
        skin['joints'] = remaining
        if skin.get('skeleton') in removed:
            if rig.armature >= 0:
                skin['skeleton'] = rig.armature
            else:
                skin.pop('skeleton', None)
        # Meshes may be instantiated against different skins; isolate modified
        # primitives so rewriting one instance cannot corrupt another skin.
        for node in builder.data['nodes']:
            if node.get('skin') != skin_index or 'mesh' not in node:
                continue
            mesh = copy.deepcopy(builder.data['meshes'][node['mesh']])
            builder.data['meshes'].append(mesh)
            node['mesh'] = len(builder.data['meshes']) - 1
            for prim in mesh['primitives']:
                if 'KHR_draco_mesh_compression' in prim.get('extensions', {}):
                    raise ValueError('Pruning Draco-compressed skin weights is not supported')
                attrs = prim['attributes']
                keys = sorted(k for k in attrs if k.startswith('JOINTS_'))
                weights, ids = [], []
                for key in keys:
                    old = rig.document.accessor(attrs[key]).astype(int)
                    if np.any(old >= len(joints)) or np.any(old < 0):
                        raise ValueError('Invalid skin joint index')
                    mapped = remap[old]
                    weight = rig.document.accessor(attrs['WEIGHTS_' + key[7:]]).astype(float)
                    weight[mapped < 0] = 0
                    weights.append(weight)
                    ids.append(np.maximum(mapped, 0))
                if not keys:
                    continue
                total = np.sum(np.concatenate(weights, axis=1), axis=1)
                zero = total <= 1e-15
                weights[0][zero, 0] = 1.
                total[zero] = 1.
                flat_ids, flat_weights = np.concatenate(ids, axis=1), np.concatenate(weights, axis=1)
                merged_ids = np.zeros_like(flat_ids)
                merged_weights = np.zeros_like(flat_weights)
                counts = np.zeros(len(total), dtype=int)
                # glTF forbids duplicate nonzero joint influences per vertex.
                # Merge redirected slots across every JOINTS_n / WEIGHTS_n set.
                for slot in range(flat_ids.shape[1]):
                    rows = np.flatnonzero(flat_weights[:, slot] > 0)
                    match = (merged_ids[rows] == flat_ids[rows, slot, None]) & (merged_weights[rows] > 0)
                    exists = match.any(axis=1)
                    destination = np.where(exists, match.argmax(axis=1), counts[rows])
                    counts[rows] += ~exists
                    merged_ids[rows, destination] = flat_ids[rows, slot]
                    merged_weights[rows, destination] += flat_weights[rows, slot]
                for slot, key in enumerate(keys):
                    sl = slice(slot * 4, slot * 4 + 4)
                    attrs[key] = builder.accessor(merged_ids[:, sl], 'VEC4', component=5123)
                    attrs['WEIGHTS_' + key[7:]] = builder.accessor(merged_weights[:, sl] / total[:, None], 'VEC4')
