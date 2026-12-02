"""Grammar-constrained English to ASL gloss rules.

Only the approved sentence templates produce a gloss. Anything outside that
grammar returns None so the notebook can reject it before training.
"""

import re
import string

PLACES = (
    "library", "bathroom", "classroom", "office", "cafeteria",
    "gym", "lab", "dorm", "bookstore", "clinic",
    "parking", "elevator", "auditorium", "hallway", "desk",
    "kitchen", "lounge", "reception", "stadium", "theater",
    "labyrinth", "courtyard", "basement", "rooftop", "entrance",
    "exit", "stairs", "locker", "pool", "studio",
)
NEED_ITEMS = (
    "water", "help", "paper", "pen", "book", "time", "food", "coffee",
    "rest", "directions", "charger", "key", "laptop", "notebook",
    "chair", "bag", "phone", "password", "receipt", "map",
    "ticket", "form", "id", "jacket", "umbrella", "medicine",
    "towel", "soap", "snack", "drink", "marker", "eraser",
    "pencil", "folder", "badge", "mask", "battery", "adapter",
    "mouse", "keyboard", "monitor", "printer", "stapler", "tape",
    "glue", "scissors", "ruler", "calculator", "flashlight", "blanket",
)
DUE_NOUNS = (
    "assignment", "homework", "paper", "project",
    "quiz", "exam", "essay", "report",
    "lab", "presentation", "thesis", "proposal",
)
DAYS = (
    "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday",
    "today", "tomorrow",
)
CANNOT_VERBS = (
    "hear", "see", "speak", "come", "stay", "wait", "find", "open",
    "read", "write", "sign", "understand", "attend", "finish",
    "start", "remember", "forget", "pay", "drive", "walk",
    "talk", "listen", "focus", "reply",
    "join", "leave", "enter", "close", "help", "type",
    "call", "email", "share", "print", "upload", "download",
)
ATTRIBUTE_NOUNS = (
    "class", "meeting", "test", "lecture", "course", "workshop",
    "seminar", "tutorial", "lesson", "session", "presentation", "review",
    "lab", "office", "clinic", "library", "event", "deadline",
)
ATTRIBUTE_ADJECTIVES = (
    "important", "required", "optional", "closed", "open", "full",
    "cancelled", "moved", "online", "recorded", "long", "short",
    "hard", "easy", "new", "old",
    "busy", "free", "urgent", "delayed", "available", "private",
)

_WHERE = re.compile(r"^where is the ([a-z]+)$")
_WHERE_ALT = re.compile(r"^wheres the ([a-z]+)$")
_WHERE_NO_THE = re.compile(r"^where is ([a-z]+)$")
_REPEAT = re.compile(r"^can you repeat that$")
_REPEAT_ALT = re.compile(
    r"^(please repeat that|could you repeat that|can you say that again|please say that again)$"
)
_NEED = re.compile(r"^i need ([a-z]+)$")
_NEED_DET = re.compile(r"^i need (?:a|an|some|the) ([a-z]+)$")
_DUE = re.compile(r"^the ([a-z]+) is due ([a-z]+)$")
_DUE_NO_THE = re.compile(r"^([a-z]+) is due ([a-z]+)$")
_CANNOT = re.compile(r"^i cannot ([a-z]+)$")
_CANT = re.compile(r"^i cant ([a-z]+)$")
_CAN_NOT = re.compile(r"^i can not ([a-z]+)$")
_ATTRIBUTE = re.compile(r"^the ([a-z]+) is ([a-z]+)$")
_ATTRIBUTE_NO_THE = re.compile(r"^([a-z]+) is ([a-z]+)$")


def normalize_text(text):
    """Lowercase the sentence and drop punctuation."""
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", cleaned).strip()


def gloss_to_text(gloss):
    """Join gloss tokens into one display string."""
    if gloss is None:
        return ""
    if isinstance(gloss, str):
        return gloss
    return " ".join(gloss)


def rule_based_gloss(sentence):
    """Map one approved English sentence to ASL gloss tokens.

    Returns None when the sentence is outside the controlled grammar.
    """
    text = normalize_text(sentence)

    match = _WHERE.match(text) or _WHERE_ALT.match(text) or _WHERE_NO_THE.match(text)
    if match and match.group(1) in PLACES:
        return [match.group(1).upper(), "WHERE"]

    if _REPEAT.match(text) or _REPEAT_ALT.match(text):
        return ["YOU", "REPEAT", "PLEASE"]

    match = _NEED.match(text) or _NEED_DET.match(text)
    if match and match.group(1) in NEED_ITEMS:
        return ["I", "NEED", match.group(1).upper()]

    match = _DUE.match(text) or _DUE_NO_THE.match(text)
    if match and match.group(1) in DUE_NOUNS and match.group(2) in DAYS:
        return [match.group(1).upper(), match.group(2).upper(), "DUE"]

    match = _CANNOT.match(text) or _CANT.match(text) or _CAN_NOT.match(text)
    if match and match.group(1) in CANNOT_VERBS:
        return ["I", match.group(1).upper(), "NOT"]

    match = _ATTRIBUTE.match(text)
    if match and match.group(1) in ATTRIBUTE_NOUNS and match.group(2) in ATTRIBUTE_ADJECTIVES:
        return [match.group(1).upper(), match.group(2).upper()]

    match = _ATTRIBUTE_NO_THE.match(text)
    if match and match.group(1) in ATTRIBUTE_NOUNS and match.group(2) in ATTRIBUTE_ADJECTIVES:
        return [match.group(1).upper(), match.group(2).upper()]

    return None
