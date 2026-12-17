"""The precomputed T5 table of every legal species descriptor.

A species descriptor is ``[body-plan]`` or ``[body-plan, variant]`` drawn
from closed vocabularies (``dataset_tags.SPECIES_BODY_PLANS`` x
``SPECIES_VARIANTS``), so the set of descriptor texts is finite. All of them
are encoded into one table, and ``species_emb`` never lives in a dataset's cond.npy -- a cond only carries each species' baked
``species_tags``, and the vector is bound from a table in memory:

* training builds (or extends) the repo-global table
  ``species_descriptor_embs.npy`` at startup -- the only place T5 runs
  for a species -- binds the cond it trains on from it, and copies it into
  ``save_dir`` next to the checkpoint and its ``cond.npy``;
* generation and ``--species_tags`` (the CLI and the Python API alike)
  read only the checkpoint's copy, and refuse a descriptor it lacks rather
  than encoding one the weights never saw.

The rows are the descriptor text under the same frozen text encoder
(``build_text_conditioner``) that encodes the cond's joint names. Building the
table (the only place that encoder runs) is ``species_descriptor_build``; this
module loads, saves and binds it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


from mcx_diffusion.data.dataset_tags import (
    SPECIES_VARIANTS,
    parse_species_tags,
    species_descriptor_text,
)
from mcx_diffusion.data.param_utils import (
    SPECIES_DESCRIPTOR_TABLE_FILE,
)

# Bump when the on-disk payload layout changes.
SPECIES_DESCRIPTOR_TABLE_SCHEMA_VERSION = 1


class SpeciesDescriptorError(ValueError):
    """A descriptor or table that cannot condition the model."""


@dataclass(frozen=True)
class SpeciesDescriptorTable:
    """``{descriptor: T5 vector}`` over a closed set of descriptors."""

    t5_name: str
    descriptors: tuple[tuple[str, ...], ...]
    embeddings: np.ndarray
    source: str = ""
    _rows: Mapping[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        embeddings = np.asarray(self.embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(self.descriptors):
            raise SpeciesDescriptorError(
                f"species descriptor table {self.source or '<memory>'}: expected "
                f"({len(self.descriptors)}, D) embeddings, got {tuple(embeddings.shape)}"
            )
        rows = {}
        for index, tags in enumerate(self.descriptors):
            text = species_descriptor_text(tags)
            if text in rows:
                raise SpeciesDescriptorError(
                    f"species descriptor table {self.source or '<memory>'} holds "
                    f"{text!r} twice"
                )
            rows[text] = index
        object.__setattr__(self, "embeddings", embeddings)
        object.__setattr__(self, "_rows", rows)

    @property
    def embedding_dim(self) -> int:
        return int(self.embeddings.shape[1])

    def __contains__(self, tags) -> bool:
        return species_descriptor_text(parse_species_tags(tags)) in self._rows

    def missing(self, descriptors: Iterable) -> list[tuple[str, ...]]:
        """The descriptors in *descriptors* this table has no row for."""
        return [tuple(tags) for tags in descriptors if tags not in self]

    def lookup(self, tags, where: str) -> np.ndarray:
        """The vector for *tags* (a copy), or a ``SpeciesDescriptorError``."""
        parsed = parse_species_tags(tags)
        row = self._rows.get(species_descriptor_text(parsed))
        if row is None:
            raise SpeciesDescriptorError(
                f"{where}: species descriptor {list(parsed)!r} is not in the "
                f"precomputed species descriptor table ({self.source or '<memory>'}); "
                "only the combinations encoded before training can condition the model."
            )
        return self.embeddings[row].copy()


    def payload(self) -> dict:
        return {
            "schema_version": SPECIES_DESCRIPTOR_TABLE_SCHEMA_VERSION,
            "t5_name": self.t5_name,
            "descriptors": [list(tags) for tags in self.descriptors],
            "embeddings": self.embeddings,
        }


# ── Locations ────────────────────────────────────────────────────────────────


def sibling_species_descriptor_table_path(file_path) -> Path:
    """The table next to a checkpoint or its ``cond.npy``."""
    return Path(os.path.dirname(os.path.abspath(str(file_path)))) / SPECIES_DESCRIPTOR_TABLE_FILE


# ── Disk I/O ─────────────────────────────────────────────────────────────────
def load_species_descriptor_table(path) -> SpeciesDescriptorTable:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"species descriptor table not found: {path}")
    raw = np.load(str(path), allow_pickle=True).item()
    if not isinstance(raw, dict):
        raise SpeciesDescriptorError(f"{path}: not a species descriptor table")
    version = raw.get("schema_version")
    if version != SPECIES_DESCRIPTOR_TABLE_SCHEMA_VERSION:
        raise SpeciesDescriptorError(
            f"{path}: schema {version}, this code reads "
            f"{SPECIES_DESCRIPTOR_TABLE_SCHEMA_VERSION}"
        )
    return SpeciesDescriptorTable(
        t5_name=str(raw["t5_name"]),
        descriptors=tuple(tuple(str(tag) for tag in tags) for tags in raw["descriptors"]),
        embeddings=raw["embeddings"],
        source=str(path),
    )


def load_checkpoint_species_descriptor_table(file_path, what: str) -> SpeciesDescriptorTable:
    """The table next to *file_path* (a checkpoint or its cond.npy), required."""
    path = sibling_species_descriptor_table_path(file_path)
    if not path.is_file():
        raise SpeciesDescriptorError(
            f"no {SPECIES_DESCRIPTOR_TABLE_FILE} next to {what} {file_path}; training "
            "copies it into save_dir, so this checkpoint is incomplete"
        )
    return load_species_descriptor_table(path)


# ── Encoding ─────────────────────────────────────────────────────────────────
def cond_t5_name(cond_dict) -> str:
    """The text encoder a cond's joint names were encoded with (the table must match)."""
    names = {
        str((entry.get("joints_names_embs_meta") or {}).get("t5_name") or "")
        for entry in cond_dict.values()
    }
    names.discard("")
    if len(names) != 1:
        raise SpeciesDescriptorError(
            f"cond joint names were encoded with {sorted(names) or 'no'} text encoder(s); "
            "expected exactly one"
        )
    return names.pop()


# ── Species code ─────────────────────────────────────────────────────────────
def species_code(table: SpeciesDescriptorTable, tags, where: str) -> np.ndarray:
    """The species condition: ``[T5(body plan) || variant axes]``.

    The variant is not read through T5: "Winged" and "Winged Fluttering" encode
    to nearly the same vector, which leaves the variant a small difference
    inside the body plan's direction. As a code it is an axis of its own,
    exactly orthogonal to the body plan part and to the other variants; a
    descriptor without a variant has zeros there.

    The variant axis is set to the body plan row's norm rather than 1, so adding
    a variant moves the code as far as the body plan itself does: a unit axis
    next to a T5 row several times longer starts out, and under AdamW keeps
    growing, at a fraction of the body plan's pull on the FiLM.
    """
    parsed = parse_species_tags(tags)
    if not parsed:
        raise SpeciesDescriptorError(f"{where}: empty species descriptor")
    body_plan = table.lookup(parsed[:1], where)
    variant_value = float(np.linalg.norm(body_plan))
    variant = np.zeros(len(SPECIES_VARIANTS), dtype=np.float32)
    for tag in parsed[1:]:
        if tag not in SPECIES_VARIANTS:
            raise SpeciesDescriptorError(
                f"{where}: variant {tag!r} is not one of {', '.join(SPECIES_VARIANTS)}"
            )
        variant[SPECIES_VARIANTS.index(tag)] = variant_value
    return np.concatenate([body_plan, variant]).astype(np.float32, copy=False)


# ── Cond binding ─────────────────────────────────────────────────────────────
def _entry_species_tags(object_type, entry) -> tuple[str, ...]:
    tags = tuple(str(tag) for tag in (entry.get("species_tags") or ()))
    if not tags:
        raise SpeciesDescriptorError(
            f"cond entry '{object_type}' carries no baked species_tags; regenerate its cond.npy"
        )
    return tags


def bind_cond_species_embs(cond_dict, table: SpeciesDescriptorTable, where: str) -> None:
    """Set every entry's ``species_emb`` to its table row, by its baked ``species_tags``,
    and its ``species_code`` (what the model reads) from the same table.

    Training binds from the table it ships with the checkpoint, generation from
    that shipped copy; an entry whose descriptor the table lacks is refused.
    A ``species_emb`` already on an entry that no table bound is a cond baked
    before species vectors left cond.npy, and is refused: regenerate it.
    """
    cond_name = cond_t5_name(cond_dict)
    if table.t5_name != cond_name:
        raise SpeciesDescriptorError(
            f"{where}: species descriptor table {table.source or '<memory>'} was encoded "
            f"with {table.t5_name!r}, but the cond joint names were encoded with "
            f"{cond_name!r}"
        )
    stale, missing = [], []
    for object_type, entry in cond_dict.items():
        if "species_emb" in entry and "table" not in (entry.get("species_emb_meta") or {}):
            stale.append(str(object_type))
            continue
        tags = _entry_species_tags(object_type, entry)
        if tags not in table:
            missing.append(f"{object_type}: {list(tags)}")
            continue
        entry["species_emb"] = table.lookup(tags, where)
        entry["species_code"] = species_code(table, tags, f"{where}: {object_type}")
        entry["species_emb_meta"] = {
            "table": table.source,
            "t5_name": table.t5_name,
            "embedding_dim": table.embedding_dim,
            "embedding_text": species_descriptor_text(tags),
        }
    if stale:
        raise SpeciesDescriptorError(
            f"{where}: cond entries carry a baked species_emb, so the cond predates "
            f"the species descriptor table; regenerate it ({', '.join(stale[:5])}"
            f"{' ...' if len(stale) > 5 else ''})"
        )
    if missing:
        raise SpeciesDescriptorError(
            f"{where}: species descriptors not in the species descriptor table "
            f"{table.source}:\n  " + "\n  ".join(missing)
        )
