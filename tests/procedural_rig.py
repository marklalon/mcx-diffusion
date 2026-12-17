"""A small quadruped skeleton GLB built in code (no third-party assets)."""
from __future__ import annotations

import json
import struct

import numpy as np

# name, parent, local translation (metres, Y up, +Z forward)
QUADRUPED = [
    ("Hips", None, (0.0, 0.60, 0.0)),
    ("Spine", "Hips", (0.0, 0.02, 0.20)),
    ("Chest", "Spine", (0.0, 0.02, 0.20)),
    ("Neck", "Chest", (0.0, 0.10, 0.12)),
    ("Head", "Neck", (0.0, 0.08, 0.10)),
    ("Tail1", "Hips", (0.0, 0.02, -0.15)),
    ("Tail2", "Tail1", (0.0, -0.02, -0.15)),
]
for side, x in (("L", 0.10), ("R", -0.10)):
    for limb, root, z in (("Front", "Chest", 0.05), ("Back", "Hips", -0.05)):
        QUADRUPED += [
            (f"{side}_{limb}UpperLeg", root, (x, -0.05, z)),
            (f"{side}_{limb}LowerLeg", f"{side}_{limb}UpperLeg", (0.0, -0.25, 0.0)),
            (f"{side}_{limb}Foot", f"{side}_{limb}LowerLeg", (0.0, -0.25, 0.0)),
            (f"{side}_{limb}Toe", f"{side}_{limb}Foot", (0.0, -0.05, 0.06)),
        ]


def quadruped_glb_bytes(joints=QUADRUPED) -> bytes:
    index = {name: i for i, (name, _, _) in enumerate(joints)}
    world = {}
    for name, parent, t in joints:
        world[name] = np.asarray(t, np.float64) + (world[parent] if parent else 0.0)
    nodes = []
    for name, _, t in joints:
        children = [index[c] for c, p, _ in joints if p == name]
        node = {"name": name, "translation": list(map(float, t))}
        if children:
            node["children"] = children
        nodes.append(node)
    ibms = []
    for name, _, _ in joints:
        m = np.eye(4, dtype=np.float32)
        m[:3, 3] = -world[name]
        ibms.append(m.T.reshape(-1))  # glTF matrices are column-major
    blob = np.concatenate(ibms).astype("<f4").tobytes()
    doc = {
        "asset": {"version": "2.0", "generator": "mcx-diffusion tests"},
        "scene": 0,
        "scenes": [{"nodes": [len(nodes)]}],
        "nodes": nodes + [{"name": "Armature", "children": [0]}],
        "skins": [{"joints": list(range(len(joints))), "skeleton": 0, "inverseBindMatrices": 0}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(joints), "type": "MAT4"}],
        "bufferViews": [{"buffer": 0, "byteLength": len(blob)}],
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return (struct.pack("<III", 0x46546C67, 2, total)
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(blob), 0x004E4942) + blob)
