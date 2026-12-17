from __future__ import annotations


# ---------------------------------------------------------------------------
# Action groups + controlled label vocabulary  (action_labels.jsonl)
# ---------------------------------------------------------------------------
# Two fields carry the action signal:
#
#   action_group  -- one of ACTION_GROUPS; partitions the dataset.
#   action_label  -- CONTROLLED KEYWORDS from the vocabulary below, in canonical
#                    order ("run, glide, forward, left"); may be empty (= no
#                    condition, routed to the learned null embedding).
#
# The vocabulary is CONTROLLED, not mutually exclusive classes: a label names
# as many words as apply ("idle, sniff"), and naming only part of what a clip
# does is legal ("run" with no direction = the marginal over directions).
#
# Labels are keywords, not prose: mean-pooled T5 dilutes a modifier in
# proportion to the surrounding text; keywords keep each word's signal intact.

ACTION_GROUPS: tuple[str, ...] = ("locomotion", "stationary", "transition")

# The action vocabulary (flat -- no core/detail split). Every word reaches the
# model through the same frozen-T5 embedding, so a rare word is just a point
# next to its pretrained neighbours.
#
# ADMISSION RULE: a word stays in only if the corpus shows variation
# attributable to it after species, group and base action are held fixed; a
# maintained controlled set, not a fixed list.
#
# HEAD_VOCAB is the closed set of words a label can be ABOUT: a state the body
# is in (idle, run, rear ...), an activity that IS the clip (talk, wave,
# fishing, dance), or an event that is the whole clip (die, getup, land, draw,
# sheathe, stop ...). Words are spelled in WRITTEN order;
# tuple position decides nothing. Every head word feeds the head slot, the
# FIRST weighted above the later ones (see slot_member_weights), so head order
# IS the condition: "attack, jump" and "jump, attack" are two labels, and one
# word set has only one head order per group
# (_validate_head_order_consistency). Head order carries no DIRECTION. At most
# ACTION_LABEL_MAX_HEADS heads per label.
#
# MODIFIER_VOCAB is every other action word; ITS ORDER IS THE CANONICAL
# SPELLING ORDER: the modifiers follow the heads in tuple order and direction
# words go last -- one combination, exactly one spelling
# (see canonical_action_label).
HEAD_VOCAB: tuple[str, ...] = (
    "attack", "burrow", "climb", "crawl", "dance", "die", "draw", "fall",
    "fishing", "fly", "getup", "hurt", "idle", "jump", "kneel", "land", "laydown",
    "lift", "pickup", "putdown", "rear", "rest", "roar", "roll", "run", "shake",
    "sheathe", "sitdown", "spawn", "stop", "swim", "takeoff", "talk", "turn", "walk",
    "wave", "work",
)

# Blocks order the spelling only; nothing weights a word by its block.
MODIFIER_VOCAB: tuple[str, ...] = (
    # -- block A: how the head is executed (suspension, wing state) --
    # hover is a held suspension state; hovering at rest is "idle, hover".
    # glide is a flight on still wings; plain "fly" beats them. A movement
    # style the whole species shows is its species_tags variant, not a word here.
    "hover", "glide", "flopping",
    # -- block B: secondary action layered on the head --
    "bite", "eat", "look", "throw", "taunt",
    "sniff", "yawn", "sting", "kick", "scratch",
    "crouch", "dead", "sit", "sleep",
    # -- block C: how a strike is delivered (manner before strike type) --
    "spin", "charge",
    "headbutt", "swat", "slash", "stab", "smash", "whip",
    "block", "cast", "firebreath", "projectile",
    # -- block D: affect / social gesture --
    "happy", "clap", "cry",
    # -- block E: activity and object handling --
    "aim", "carry", "cook", "reload",
    "saw", "shovel", "pull", "push",
    # -- block F: the implement an action is performed with: archery,
    # shooting, tool work, shield bash, and ``weapon`` -- the catch-all for a
    # held weapon no specific word names. See the note under DIRECTION_VOCAB.
    "bow", "gun", "hammer", "shield", "weapon",
)

# The block-F words that name a specific implement. ``weapon`` is their
# fallback, so a label carries at most one of it and these.
IMPLEMENT_WORDS: tuple[str, ...] = ("bow", "gun", "hammer", "shield")
WEAPON_FALLBACK_WORD = "weapon"
assert set(IMPLEMENT_WORDS) | {WEAPON_FALLBACK_WORD} <= set(MODIFIER_VOCAB)

ACTION_VOCAB: tuple[str, ...] = HEAD_VOCAB + MODIFIER_VOCAB

# The direction axis -- travel / facing direction. Directions bind after a
# ``turn`` head (or the last head), before the remaining modifiers, spelled
# BARE ("forward", not "leftward": the derived adjectives collapse to nearly
# the same T5 point). up/down are directions, not actions; the vertical word
# is spelled LAST after the planar ones, at most one per label.
DIRECTION_VOCAB: tuple[str, ...] = ("forward", "backward", "left", "right", "up", "down")

# A HELD WEAPON IS ONE MODIFIER, NOT A GRIP. ``bow`` / ``gun`` / ``hammer`` /
# ``shield`` name an implement whose motion is the action; ``weapon`` marks any
# other held weapon, one-handed or two-handed alike, and never joins them. There is no hand-count
# word and no hand slot, and a non-weapon prop never changes a label.
CONTROLLED_VOCAB: tuple[str, ...] = ACTION_VOCAB + DIRECTION_VOCAB

# The closed axis whose table rows are NOT T5 encodings but a synthetic
# orthonormal code (one unit axis per token; see the contract module's
# ``synthetic_code_rows``).
#
# T5 has nothing to offer this slot: the vocabulary is closed (an unknown
# token raises in ``action_label_slots``), so there is no unseen word to place
# and no data-sparse token to borrow from a neighbour. On these axes T5's
# geometry ran BACKWARDS -- measured on the old t5-base table (768d, after
# center_l2, vocabulary-wide |cos| p95 of 0.19),
#
#     left / right        +0.461      forward / backward  +0.384
#     up / down           +0.348
#
# the pairs a prompt most needs kept apart were the closest pairs in the table.
# The replacement is the geometry those axes actually want: mutually orthogonal
# unit rows, i.e. a one-hot in a rotated basis.
#
# This is a table change and not a learned ``nn.Embedding``: the slot channel
# feeds a learned Linear already, and a learned table followed by a learned
# Linear is just a learned Linear on a one-hot -- the embedding would buy no
# reachable geometry, at the cost of splitting ``assemble_slot_channels``
# across numpy and torch.
#
SYNTHETIC_CODE_VOCAB: tuple[str, ...] = DIRECTION_VOCAB
_SYNTHETIC_CODE_SET: frozenset[str] = frozenset(SYNTHETIC_CODE_VOCAB)

# The complement: the tokens the sidecar builder actually hands to T5, in
# vocabulary order. Only these take part in the ``center`` half of ``center_l2``
# -- centring a synthetic row would destroy its orthonormality, and letting the
# code rows drag the T5 mean would make the encoder's output depend on the
# vocabulary's composition.
T5_ENCODED_VOCAB: tuple[str, ...] = tuple(
    word for word in CONTROLLED_VOCAB if word not in _SYNTHETIC_CODE_SET
)

_CONTROLLED_VOCAB_ORDER: dict[str, int] = {
    word: index for index, word in enumerate(CONTROLLED_VOCAB)
}

assert len(_CONTROLLED_VOCAB_ORDER) == len(CONTROLLED_VOCAB), (
    "a word may appear only once across ACTION_VOCAB + DIRECTION_VOCAB: "
    + str(sorted({w for w in CONTROLLED_VOCAB if CONTROLLED_VOCAB.count(w) > 1}))
)
assert not any(char.isspace() for word in CONTROLLED_VOCAB for char in word), (
    "a vocabulary token must not contain whitespace -- multi-word text belongs "
    "on the T5 side only (_VOCAB_T5_TEXT): "
    + str([w for w in CONTROLLED_VOCAB if any(c.isspace() for c in w)])
)

# ---------------------------------------------------------------------------
# Direction semantics.
# These name which axis a direction word speaks to, and which actions carry no
# planar direction at all -- a corpus-wide rule about what these actions can
# spell.
# ---------------------------------------------------------------------------

# Direction words that name travel in the ground plane.
PLANAR_DIRECTIONS: tuple[str, ...] = ("forward", "backward", "left", "right")

# Words that name travel OUT of the ground plane. A jump-fall or a
# vertical take-off has no planar heading to spell, so no rule may demand one
# of them. ``fall`` is an ACTION_VOCAB word, not a direction, but
# it names the same vertical axis.
VERTICAL_WORDS: tuple[str, ...] = ("up", "down", "fall")

# ``hover`` holds the body in place: no heading of travel to spell. Distinct
# from VERTICAL_WORDS (travel OUT of the plane) -- this names the absence of a
# planar component. Matched anywhere in the label, not just as the head.
NO_HEADING_WORDS: tuple[str, ...] = ("hover",)

# Actions with NO PLANAR DIRECTION TO NAME, whatever their group. The planar
# words (left / right / forward / backward) say which way an action is aimed or
# travels; these actions are not aimed anywhere (a reaction or a body state,
# a draw/sheathe, or a bite), so no rule may demand a planar word of
# them and the prefill tools never propose one. The VERTICAL axis is
# untouched: "idle, up, aim, bow" aims upward and keeps its word. Matched
# anywhere in the label, not just as the head ("idle, right, look" ->
# "idle, look").
NO_PLANAR_DIRECTION_WORDS: tuple[str, ...] = (
    "hurt", "getup", "idle", "rest", "stop", "draw", "sheathe", "bite",
)

_unknown_directionless = set(NO_PLANAR_DIRECTION_WORDS) - set(ACTION_VOCAB)
if _unknown_directionless:
    raise RuntimeError(
        "NO_PLANAR_DIRECTION_WORDS names %s, which ACTION_VOCAB does not have: a "
        "word nothing can spell exempts nothing" % ", ".join(sorted(_unknown_directionless))
    )

# A renamed direction word would otherwise turn a direction rule into "every
# locomotion clip is a violation" without anything saying why.
_missing_directions = set(PLANAR_DIRECTIONS) - set(DIRECTION_VOCAB)
if _missing_directions:
    raise RuntimeError(
        "DIRECTION_VOCAB no longer contains %s; update PLANAR_DIRECTIONS to match "
        "DIRECTION_VOCAB in this file" % ", ".join(sorted(_missing_directions))
    )

# A word no label can spell would exempt or classify nothing, silently.
_unknown_axis_words = (
    set(VERTICAL_WORDS) | set(NO_HEADING_WORDS)
) - set(DIRECTION_VOCAB) - set(ACTION_VOCAB)
if _unknown_axis_words:
    raise RuntimeError(
        "VERTICAL_WORDS / NO_HEADING_WORDS name %s, which neither DIRECTION_VOCAB "
        "nor ACTION_VOCAB has" % ", ".join(sorted(_unknown_axis_words))
    )


_HEAD_VOCAB_SET: frozenset[str] = frozenset(HEAD_VOCAB)

assert _HEAD_VOCAB_SET.isdisjoint(DIRECTION_VOCAB), (
    "a direction word is not a head: "
    + str(sorted(_HEAD_VOCAB_SET & set(DIRECTION_VOCAB)))
)
assert _HEAD_VOCAB_SET.isdisjoint(MODIFIER_VOCAB), (
    "a word is a head or a modifier, never both: "
    + str(sorted(_HEAD_VOCAB_SET & set(MODIFIER_VOCAB)))
)

# The action_group a label's FIRST word (its primary head) commits it to: a
# closed map, exactly one group per head. A row whose action_group differs
# contradicts its own label -- "walk" under stationary, "die" under locomotion
# (see action_group_conflict). A new head word needs its group here.
HEAD_ACTION_GROUP: dict[str, str] = {
    "attack": "stationary", "dance": "stationary", "fishing": "stationary",
    "hurt": "stationary", "idle": "stationary", "jump": "stationary",
    "lift": "stationary", "pickup": "stationary", "putdown": "stationary",
    "rest": "stationary", "roar": "stationary", "shake": "stationary",
    "talk": "stationary", "wave": "stationary", "work": "stationary",
    "climb": "locomotion", "crawl": "locomotion", "fall": "locomotion",
    "fly": "locomotion", "roll": "locomotion", "run": "locomotion",
    "swim": "locomotion", "walk": "locomotion",
    "burrow": "transition", "die": "transition", "draw": "transition",
    "getup": "transition", "kneel": "transition", "land": "transition",
    "laydown": "transition", "rear": "transition", "sheathe": "transition",
    "sitdown": "transition", "spawn": "transition", "stop": "transition",
    "takeoff": "transition", "turn": "transition",
}
assert set(HEAD_ACTION_GROUP) == _HEAD_VOCAB_SET, (
    "HEAD_ACTION_GROUP must map every head word exactly: missing "
    + str(sorted(_HEAD_VOCAB_SET - set(HEAD_ACTION_GROUP)))
    + ", extra " + str(sorted(set(HEAD_ACTION_GROUP) - _HEAD_VOCAB_SET))
)
assert set(HEAD_ACTION_GROUP.values()) <= set(ACTION_GROUPS)
assert len(_HEAD_VOCAB_SET) == len(HEAD_VOCAB), "HEAD_VOCAB has a repeat"

# At most this many heads per label: a primary head, optionally qualified by
# one more. Three would have no defined reading.
ACTION_LABEL_MAX_HEADS = 2

# The heads whose loops are PHASE-FREE: a periodic state with no distinguished
# frame (a gait cycle, a wingbeat, breathing, a held pose), so any frame may
# start the window. Only a loop whose every head is listed here gets the
# circular roll and the tiling in the dataset. Every other loop is
# PHASE-ANCHORED -- an event (strike, flinch, roar, jump ...) that leaves a ready
# pose and returns to it: closed, but its frame 0 is the ready pose and the
# window holds exactly one event, which is what ``--loop`` must reproduce at
# inference. A whitelist, so a new head defaults to anchored: anchoring a
# phase-free loop only forgoes augmentation, while rolling an anchored one
# scrambles the event's timing.
PHASE_FREE_LOOP_HEADS: tuple[str, ...] = (
    "climb", "crawl", "fall", "fly", "idle", "rest", "roll", "run", "swim",
    "walk",
)
_PHASE_FREE_LOOP_HEAD_SET: frozenset[str] = frozenset(PHASE_FREE_LOOP_HEADS)
assert _PHASE_FREE_LOOP_HEAD_SET <= _HEAD_VOCAB_SET, (
    "PHASE_FREE_LOOP_HEADS names non-head words: "
    + str(sorted(_PHASE_FREE_LOOP_HEAD_SET - _HEAD_VOCAB_SET))
)

# The modifiers that leave a phase-free head phase-free: how the state is
# carried out (suspension, wing state), a posture held through it (sit,
# sleep), what is held during it (carry, weapon), or a SUBTLE secondary action
# layered on it (a glance, feeding, a yawn, scratching, sniffing). These have
# no single distinguished frame, so rolling or tiling the window keeps the
# label true. Every OTHER modifier names a one-shot EVENT -- a bite, a throw,
# a taunt -- that leaves a ready pose and returns to it; rolling
# "idle, bite" moves the bite to a random phase and cropping it keeps only
# part of it, so the label stops meaning any particular motion. A whitelist for
# the same reason as the heads: a new modifier defaults to anchored. Direction
# words are not modifiers and never anchor.
PHASE_FREE_LOOP_MODIFIERS: tuple[str, ...] = (
    "hover", "glide", "flopping",
    "crouch", "dead", "sit", "sleep",
    "aim", "carry",
    "bow", "gun", "hammer", "shield", "weapon",
    # subtle secondary actions: no distinguished frame, safe to roll/tile
    "look", "eat", "yawn", "scratch", "sniff",
)
_PHASE_FREE_LOOP_MODIFIER_SET: frozenset[str] = frozenset(PHASE_FREE_LOOP_MODIFIERS)
assert _PHASE_FREE_LOOP_MODIFIER_SET <= set(MODIFIER_VOCAB), (
    "PHASE_FREE_LOOP_MODIFIERS names non-modifier words: "
    + str(sorted(_PHASE_FREE_LOOP_MODIFIER_SET - set(MODIFIER_VOCAB)))
)
_PHASE_FREE_LOOP_WORD_SET: frozenset[str] = (
    _PHASE_FREE_LOOP_HEAD_SET | _PHASE_FREE_LOOP_MODIFIER_SET | frozenset(DIRECTION_VOCAB)
)


def phase_anchoring_words(label) -> list[str]:
    """The words of *label* that anchor its phase, in written order: every
    head outside :data:`PHASE_FREE_LOOP_HEADS` and every modifier outside
    :data:`PHASE_FREE_LOOP_MODIFIERS`. Empty for a phase-free label.

    A label whose primary head is ``idle`` has no anchoring words at all: idle
    carries no distinguished frame, so any state or event layered on it is
    treated as part of the idle state and its loop may be rolled and tiled
    regardless of what follows.
    """
    words = parse_action_label(label)
    heads = head_words_in(words)
    if heads and heads[0] == "idle":
        return []
    return [word for word in words if word not in _PHASE_FREE_LOOP_WORD_SET]


def loop_is_phase_free(label) -> bool:
    """Whether a loop clip carrying *label* may be circularly rolled and tiled.

    A label whose primary head is ``idle`` is always phase-free (see
    :func:`phase_anchoring_words`). Otherwise, True only when every head word
    is in :data:`PHASE_FREE_LOOP_HEADS` and every modifier in
    :data:`PHASE_FREE_LOOP_MODIFIERS`; one anchored head ("attack, hover") or
    one one-shot event modifier ("walk, bite") anchors the clip. An empty label
    has no evidence either way and is anchored.
    """
    words = parse_action_label(label)
    return bool(head_words_in(words)) and not phase_anchoring_words(label)


# ---------------------------------------------------------------------------
# token -> T5 text
# ---------------------------------------------------------------------------
# A token is the canonical ID (what the annotation writes, what keys the
# embedding sidecar); the T5 TEXT is what is actually encoded. A missing key
# means "encode the token itself". The entries below are the tokens whose bare
# spelling lands in the WRONG T5 neighbourhood (chosen by measurement: only
# tokens where the wrong sense WON as a different referent). An override
# carries only what the token itself contributes, not what a co-occurring
# token already spells.
#
# Only T5-encoded tokens may appear here: a SYNTHETIC_CODE_VOCAB token is
# never encoded, so text for one would be dead weight.
#
# Constraints, all asserted below: one-to-one on the EXPANDED table, no
# whitespace in a token, every key a T5-encoded vocabulary word. No reverse
# lookup -- this is not a synonym table.
_VOCAB_T5_TEXT: dict[str, str] = {
    "aim": "aiming a weapon",            # bare "aim" is a goal or an ambition
    "block": "raising a guard",          # bare "block" is a brick or a city block
    "bow": "archery bow",                # bare "bow" is bending forward -- a POSE
    "burrow": "digging underground",     # bare "burrow" is the hole, not the act
    "cast": "spellcasting",              # bare "cast" is plaster, or a film cast
    "charge": "rushing forward",         # bare "charge" is voltage or a fee
    "draw": "drawing a weapon",          # bare "draw" is pulling a line or a card
    "cry": "weeping",                    # bare "cry" reads as shouting out
    "firebreath": "breathing fire",      # glued compound is no English word; T5 splits it into subword shards
    "land": "touching down",             # bare "land" is terrain -- overwhelmingly
    "rear": "rearing up",                # bare "rear" is the back side
    "rest": "resting",                   # bare "rest" is the remainder
    "saw": "sawing wood",                # bare "saw" is the past tense of see
    "shake": "shaking",                  # bare "shake" is a milkshake
    "shield": "shield bash",             # bare "shield" is the verb "to protect"
    "stop": "run to stop",               # bare "stop" is ceasing in general, or a bus stop
    "wave": "waving a hand",             # bare "wave" is an ocean wave
}

assert set(_VOCAB_T5_TEXT) <= set(T5_ENCODED_VOCAB), (
    "_VOCAB_T5_TEXT has keys that are not T5-encoded vocabulary tokens: "
    + str(sorted(set(_VOCAB_T5_TEXT) - set(T5_ENCODED_VOCAB)))
)


def vocab_t5_text(word: str) -> str:
    """The text *word* is T5-encoded from. Identity unless overridden above.

    Raises on a :data:`SYNTHETIC_CODE_VOCAB` token: those rows come from
    ``synthetic_code_rows`` and are never encoded, so a caller that reaches one
    here has forgotten to split the vocabulary.
    """
    if word in _SYNTHETIC_CODE_SET:
        raise ValueError(
            f"{word!r} carries a synthetic orthonormal code, not a T5 encoding; it "
            "has no T5 text. Iterate T5_ENCODED_VOCAB instead of CONTROLLED_VOCAB."
        )
    return _VOCAB_T5_TEXT.get(word, word)


# One-to-one on the EXPANDED table, not the override dict: checking the
# overrides against each other would miss a collision with an identity token
# (an override reading "run" would share a vector with the run token).
# Synthetic-code tokens have no text to collide.
_EFFECTIVE_T5_TEXT: dict[str, str] = {w: vocab_t5_text(w) for w in T5_ENCODED_VOCAB}
assert len(set(_EFFECTIVE_T5_TEXT.values())) == len(T5_ENCODED_VOCAB), (
    "two tokens resolve to the same T5 text: "
    + str(sorted(
        text for text in set(_EFFECTIVE_T5_TEXT.values())
        if list(_EFFECTIVE_T5_TEXT.values()).count(text) > 1
    ))
)


class ActionLabelError(ValueError):
    """A label that breaks the canonical spelling contract."""


def head_words_in(words) -> list[str]:
    """The :data:`HEAD_VOCAB` members of *words*, in the order given (the
    written order: primary word first)."""
    return [word for word in words if word in _HEAD_VOCAB_SET]


def parse_action_label(label: str) -> list[str]:
    """Split a label into its tokens IN WRITTEN ORDER, enforcing the contract.

    Every comma-separated piece must be a vocabulary token verbatim: no empty
    segment, no repeat, at most :data:`ACTION_LABEL_MAX_WORDS` tokens, 1..
    :data:`ACTION_LABEL_MAX_HEADS` head words, ``weapon`` never beside an
    :data:`IMPLEMENT_WORDS` word. An empty label parses to ``[]``
    (= no condition).

    Raises :class:`ActionLabelError` rather than dropping anything: a silently
    dropped token is a silently changed condition.
    """
    text = "" if label is None else str(label).strip()
    if not text:
        return []
    tokens = [piece.strip() for piece in text.split(",")]
    if any(not token for token in tokens):
        raise ActionLabelError(f"action_label {label!r} has an empty comma segment")
    unknown = [token for token in tokens if token not in _CONTROLLED_VOCAB_ORDER]
    if unknown:
        raise ActionLabelError(
            f"action_label {label!r} names token(s) {unknown} that are not in the "
            f"controlled vocabulary. Labels are exact tokens now -- there is no "
            f"synonym translation. Valid tokens: {list(CONTROLLED_VOCAB)}"
        )
    seen = [token for token in tokens if tokens.count(token) > 1]
    if seen:
        raise ActionLabelError(
            f"action_label {label!r} repeats token(s) {sorted(set(seen))}"
        )
    if len(tokens) > ACTION_LABEL_MAX_WORDS:
        raise ActionLabelError(
            f"action_label {label!r} has {len(tokens)} tokens (max "
            f"{ACTION_LABEL_MAX_WORDS}). The model truncates past this silently."
        )
    heads = head_words_in(tokens)
    if not heads:
        raise ActionLabelError(
            f"action_label {label!r} names no head word. Every label needs at "
            f"least one HEAD_VOCAB word: {list(HEAD_VOCAB)}"
        )
    if len(heads) > ACTION_LABEL_MAX_HEADS:
        raise ActionLabelError(
            f"action_label {label!r} names {len(heads)} head words {heads} (max "
            f"{ACTION_LABEL_MAX_HEADS}). A label names a state, optionally "
            f"qualified by one more, and nothing longer has a defined reading."
        )
    if WEAPON_FALLBACK_WORD in tokens:
        implements = [token for token in tokens if token in IMPLEMENT_WORDS]
        if implements:
            raise ActionLabelError(
                f"action_label {label!r} names {WEAPON_FALLBACK_WORD!r} with "
                f"{implements}. {WEAPON_FALLBACK_WORD!r} is the fallback for a "
                f"weapon no implement word names; keep only the specific word."
            )
    return tokens


def canonical_action_label(words) -> str:
    """Spell *words* with stable head order and canonical modifier placement.

    HEAD ORDER IS NEVER TOUCHED -- it is the written order (primary word first),
    and the first head word is weighted above the rest in the head slot, so
    re-sorting here would change the condition, not just the spelling.
    Modifiers follow the heads, sorted by :data:`CONTROLLED_VOCAB` index, and
    direction words come last (also in vocab order, so planar before vertical):
    one combination, exactly one spelling.

    Repeats are dropped (first occurrence wins); an out-of-vocabulary word
    raises -- dropping it would quietly delete part of the condition.
    """
    ordered: list[str] = []
    for word in words:
        if word not in ordered:
            ordered.append(word)
    unknown = [word for word in ordered if word not in _CONTROLLED_VOCAB_ORDER]
    if unknown:
        raise ActionLabelError(
            f"{unknown} are not controlled-vocabulary tokens. "
            f"Valid tokens: {list(CONTROLLED_VOCAB)}"
        )
    heads = [word for word in ordered if word in _HEAD_VOCAB_SET]
    directions = sorted(
        (word for word in ordered if word in DIRECTION_VOCAB),
        key=_CONTROLLED_VOCAB_ORDER.__getitem__,
    )
    modifiers = sorted(
        (
            word for word in ordered
            if word not in _HEAD_VOCAB_SET and word not in directions
        ),
        key=_CONTROLLED_VOCAB_ORDER.__getitem__,
    )
    return ", ".join(heads + modifiers + directions)


# ---------------------------------------------------------------------------
# Clip-name words
# ---------------------------------------------------------------------------


# Clip-name words that spell a gait, e.g. "Run_Forward", "Trot".
LOCOMOTION_NAME_WORDS: frozenset[str] = frozenset({
    "walk", "walking", "run", "running", "fly", "flying", "swim", "swimming",
    "jump", "jumping", "roll", "rolling", "crawl", "crawling", "climb", "climbing",
    "fall", "falling", "move", "moving", "dash", "sprint", "strafe", "trot",
    "trotting", "jog", "jogging", "gallop", "galloping", "glide", "gliding",
    "leap", "hop", "hopping", "slither", "charge",
})

# Words that turn a gait-named clip into an event or a held state, e.g.
# "Fly_Attack", "Fall_Land", "RunToStop".
NON_LOCOMOTION_NAME_WORDS: frozenset[str] = frozenset({
    "attack", "idle", "start", "end", "land", "landing", "death", "die", "dead",
    "hurt", "hit", "damage", "take", "stop", "spell", "cast", "defend", "aim",
    "shoot", "shot", "swat", "recover", "startled", "getup", "to", "draw", "grenade",
})


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Metadata builders
# ---------------------------------------------------------------------------



# Hard cap on tokens per label: a label is a compact prompt, not a caption --
# past this the T5 mean-pool dilutes the words that carry the action. Total
# across slots, not a per-slot allowance.
ACTION_LABEL_MAX_WORDS = 8


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


