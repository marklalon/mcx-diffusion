"""Canonical species keys and dataset namespaces.

A cond's keys are ``<namespace>/<species>``; a user or filename names a
species in a shorter form. No dataset I/O.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Sequence

from mcx_diffusion.data.param_utils import _resolve_project_path

# cond.npy schema version. v4 re-keys every entry to ``<namespace>/<species>``
# and adds dataset_namespace / dataset_root / species_name / species_tags, so a
# merged cond is a plain union of single-dataset conds.
COND_SCHEMA_VERSION = 4

# A namespace is one or more ``[A-Za-z0-9_-]`` segments joined by ``/``.
_NAMESPACE_RE = re.compile(r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+)*$")
_NAMESPACE_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")

# Separator between a bare species name and its namespace in a file token.
# ``/`` cannot appear in a filename, so ``Horse@other_dataset`` is the
# disambiguated form (see ``species_file_token``).
FILE_TOKEN_SEPARATOR = "@"


# -- Paths -------------------------------------------------------------------
def resolve_path(path_value) -> Path:
    """An absolute path: *path_value* as given, or resolved against the working directory."""
    return _resolve_project_path(path_value)


def to_posix_path(path_value) -> str:
    """The absolute POSIX form of *path_value*, as a cond stores dataset roots."""
    return Path(path_value).resolve().as_posix()


# -- Namespaces and canonical keys -------------------------------------------
def normalize_namespace(namespace) -> str:
    """Validate a namespace and return it stripped of surrounding whitespace."""
    text = str(namespace or "").strip().strip("/")
    if not _NAMESPACE_RE.match(text):
        raise ValueError(
            f"Invalid dataset namespace {namespace!r}: expected one or more "
            "'[A-Za-z0-9_-]' segments joined by '/', e.g. 'vendor/set'."
        )
    return text


def sanitize_namespace_segment(segment) -> str:
    cleaned = _NAMESPACE_SANITIZE_RE.sub("_", str(segment).strip()).strip("_")
    return cleaned or "dataset"


def infer_namespace_from_root(dataset_root) -> str:
    """Namespace for a directory holding a cond that names none: its sanitized name."""
    return sanitize_namespace_segment(Path(dataset_root).resolve().name)


def canonical_key(namespace, species_name) -> str:
    """``<namespace>/<species>`` -- the one key form used by cond dicts."""
    return f"{normalize_namespace(namespace)}/{str(species_name).strip()}"


def split_canonical_key(key) -> tuple[str, str]:
    """``('vendor/set', 'Horse')``; a bare key yields an empty namespace."""
    text = str(key)
    namespace, separator, species = text.rpartition("/")
    if not separator:
        return "", text
    return namespace, species


def bare_species_name(key) -> str:
    return split_canonical_key(key)[1]



# -- Species key resolution (CLI input -> canonical key) ---------------------
def resolve_species_key(cond_dict: Mapping[str, object], user_input) -> str | None:
    """Resolve user-facing species text to a canonical cond key.

    Tried in order, case-sensitively first and then case-insensitively (the
    dataset carries real ``Rhino``/``rhino`` and ``Scorpion``/``scorpion``
    pairs, so an exact hit must win before any folded one):

    1. the canonical key itself -- ``vendor/set/Horse``
    2. a namespace suffix -- ``zoo/Horse``; accepted only when unique
    3. the bare species name -- ``Horse``, taking the first cond entry in
       insertion order (i.e. the first dataset in the manifest)

    A filename token (``Horse@other_dataset``) is translated back to its
    canonical form first, so anything read off a generated filename resolves the
    same way user input does.

    Returns ``None`` when nothing matches; raises when a suffix is ambiguous.
    """
    if user_input is None:
        return None
    needle = str(user_input).strip().strip("/")
    if not needle:
        return None
    keys = list(cond_dict.keys())
    if FILE_TOKEN_SEPARATOR in needle:
        # A namespace may itself contain '_', so the token is matched by
        # re-deriving each key's token rather than by substituting separators.
        species, _, namespace_token = needle.partition(FILE_TOKEN_SEPARATOR)
        for key in keys:
            namespace, key_species = split_canonical_key(key)
            if key_species == species and namespace.replace("/", "_") == namespace_token:
                return str(key)
        return None
    for fold in (False, True):
        match = _resolve_species_key_round(keys, needle, fold=fold)
        if match is not None:
            return match
    return None


def _resolve_species_key_round(keys: Sequence[str], needle: str, *, fold: bool) -> str | None:
    def norm(text: str) -> str:
        return text.lower() if fold else text

    target = norm(needle)

    for key in keys:
        if norm(str(key)) == target:
            return str(key)

    # Suffix matching applies only to a namespace-qualified selector
    # ('zoo/Horse'). A bare name deliberately falls through to the next round,
    # where the first dataset wins rather than the request being rejected.
    if "/" in needle:
        suffix_hits = [key for key in keys if norm(str(key)).endswith("/" + target)]
        if len(suffix_hits) == 1:
            return str(suffix_hits[0])
        if len(suffix_hits) > 1:
            raise ValueError(
                f"Species selector {needle!r} is ambiguous; it matches "
                f"{', '.join(sorted(str(hit) for hit in suffix_hits))}. "
                "Qualify it with the full namespace."
            )

    for key in keys:
        if norm(bare_species_name(key)) == target:
            return str(key)
    return None



# -- Filename tokens (canonical key -> filename-safe token and back) ---------
def build_species_file_tokens(cond_dict: Mapping[str, object]) -> dict[str, str]:
    """``{canonical key: filename token}``.

    A species whose bare name is unique across the whole cond keeps that bare
    name, so a single-dataset run produces exactly the filenames it always has.
    Collisions get the namespace appended: ``Horse@other_dataset``.
    """
    bare_counts: dict[str, int] = {}
    for key in cond_dict:
        species = bare_species_name(key)
        bare_counts[species] = bare_counts.get(species, 0) + 1

    tokens: dict[str, str] = {}
    for key in cond_dict:
        namespace, species = split_canonical_key(key)
        if bare_counts[species] == 1 or not namespace:
            tokens[str(key)] = species
        else:
            tokens[str(key)] = f"{species}{FILE_TOKEN_SEPARATOR}{namespace.replace('/', '_')}"
    return tokens

