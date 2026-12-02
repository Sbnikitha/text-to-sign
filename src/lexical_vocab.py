"""English → ASL gloss lexical map (large everyday + school vocabulary).

Known words become lexical signs (not fingerspelled).
Unknown tokens (usually names) stay fingerspelled.

Note: gloss labels are for demo routing. Motions are illustrative, not a
certified ASL dictionary.
"""

from __future__ import annotations

from pathlib import Path

from src.text_rules import (
    ATTRIBUTE_ADJECTIVES,
    ATTRIBUTE_NOUNS,
    CANNOT_VERBS,
    DAYS,
    DUE_NOUNS,
    NEED_ITEMS,
    PLACES,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB_FILE = ROOT / "data" / "lexical" / "asl_core_vocab.txt"

SKIP_WORDS = {
    "is", "a", "an", "the", "am", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "for", "from", "with", "and", "or",
    "my", "your", "our", "their", "his", "her", "its",
    "this", "that", "these", "those", "it", "as", "by", "into", "onto",
    "than", "then",  # "then" also in file as THEN — prefer skip for filler
}


def _load_file_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            eng, gloss = line.split("\t", 1)
        elif " " in line:
            eng, gloss = line.split(None, 1)
        else:
            continue
        eng = eng.strip().lower()
        gloss = gloss.strip().upper()
        if eng and gloss:
            out[eng] = gloss
    return out


def _build_lexical_map() -> dict[str, str]:
    m = _load_file_map(VOCAB_FILE)
    # Ensure school grammar lists are covered
    for w in PLACES:
        m.setdefault(w, w.upper())
    for w in NEED_ITEMS:
        m.setdefault(w, w.upper())
    for w in DUE_NOUNS:
        m.setdefault(w, w.upper())
    for w in DAYS:
        m.setdefault(w, w.upper())
    for w in CANNOT_VERBS:
        m.setdefault(w, w.upper())
    for w in ATTRIBUTE_NOUNS:
        m.setdefault(w, w.upper())
    for w in ATTRIBUTE_ADJECTIVES:
        m.setdefault(w, w.upper())
    # Useful morphology aliases
    aliases = {
        "going": "GO",
        "goes": "GO",
        "went": "GO",
        "gone": "GO",
        "coming": "COME",
        "came": "COME",
        "wanna": "WANT",
        "gonna": "GO",
        "dont": "NOT",
        "can't": "NOT",
        "cannot": "NOT",
        "cant": "NOT",
        "schools": "SCHOOL",
        "classes": "CLASS",
        "friends": "FRIEND",
        "thanks": "THANK-YOU",
        "thank": "THANK-YOU",
        "university": "SCHOOL",
        "college": "SCHOOL",
        "restroom": "BATHROOM",
    }
    m.update(aliases)
    return m


LEXICAL_MAP = _build_lexical_map()


def _stem_candidates(token: str):
    """Light English stemming to hit more vocabulary forms."""
    t = token.lower()
    yield t
    for suf in ("ing", "ed", "es", "s", "ly", "er", "est"):
        if len(t) > len(suf) + 2 and t.endswith(suf):
            yield t[: -len(suf)]
            if suf == "ing" and t.endswith("ying"):
                yield t[:-4] + "ie"
            if suf == "ing" and len(t) > 5 and t[-4] == t[-5]:
                yield t[:-4]  # running -> runn -> run attempt
                yield t[:-4][:-1] if t[:-4] else t
            if suf == "ied":
                yield t[:-3] + "y"


def resolve_token(token: str):
    """Return ('lex', GLOSS) or ('fs', word) or None to skip."""
    t = token.lower().strip()
    if not t or t in SKIP_WORDS:
        return None
    # direct + stemmed lookup
    for cand in _stem_candidates(t):
        if cand in LEXICAL_MAP:
            return ("lex", LEXICAL_MAP[cand])
    # Unknown → fingerspell (names / rare words)
    return ("fs", t)


def sentence_to_segments(tokens):
    """Map token list → segments + gloss string + notes."""
    segments = []
    gloss_parts = []
    syn_bits = []
    oov = []
    for tok in tokens:
        resolved = resolve_token(tok)
        if resolved is None:
            continue
        kind, value = resolved
        if kind == "lex":
            segments.append(("lex", value))
            gloss_parts.append(value)
            if tok.lower() != value.lower() and tok.lower() != value.lower().replace("-", ""):
                syn_bits.append(f"{tok.lower()}->{value}")
        else:
            segments.append(("fs", tok.lower()))
            gloss_parts.append(f"{tok.upper()}(FS)")
            oov.append(tok.lower())
    return segments, " ".join(gloss_parts), syn_bits, oov


def known_vocab_count():
    return len(LEXICAL_MAP)


def reload_vocab():
    """Reload after editing asl_core_vocab.txt."""
    global LEXICAL_MAP
    LEXICAL_MAP = _build_lexical_map()
    return len(LEXICAL_MAP)
