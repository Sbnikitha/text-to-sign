"""Pointers to real ASL dictionary resources (NOT our demo poses).

LipSign procedural motions are research demos. They are NOT Deaf-certified ASL.
For how signs actually look/move, open these instructor dictionaries.
"""

from __future__ import annotations

# Lifeprint (ASL University, Dr. Bill Vicars — Deaf instructor) + Handspeak / Signing Savvy
# Movement notes paraphrased from public Lifeprint pages for common school glosses.

ASL_REFS = {
    "LIBRARY": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/l/library.htm",
        "handspeak": "https://www.handspeak.com/word/search/index.php?id=1287",
        "signing_savvy_search": "https://www.signingsavvy.com/search/library",
        "how_it_looks": (
            "Dominant hand: L-handshape. Circle the L in the air "
            "(right-handers typically clockwise from signer’s view). "
            "Smooth circular movement — not a static L."
        ),
    },
    "WHERE": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/w/where.htm",
        "handspeak": "https://www.handspeak.com/word/search/index.php?id=2450",
        "signing_savvy_search": "https://www.signingsavvy.com/search/where",
        "how_it_looks": (
            "Index-finger handshape (1-hand, not a D). Hold in front of you and "
            "pivot the hand side-to-side from the wrist/elbow (finger itself stays straight). "
            "Furrowed eyebrows are part of the WH-question."
        ),
    },
    "HELP": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/h/help.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/help",
        "how_it_looks": (
            "Fist (A) on open flat palm; raise both hands upward together "
            "(as if the palm is lifting the fist)."
        ),
    },
    "PLEASE": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/p/please.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/please",
        "how_it_looks": (
            "Open flat hand on chest; rub in a small circle over the heart area."
        ),
    },
    "WATER": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/w/water.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/water",
        "how_it_looks": (
            "W-handshape taps the chin a couple of times (near the mouth)."
        ),
    },
    "SCHOOL": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/s/school.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/school",
        "how_it_looks": (
            "Two flat hands: clap/brush palms together twice (like clapping dust)."
        ),
    },
    "GO": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/g/go.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/go",
        "how_it_looks": (
            "Index fingers point forward/outward away from the body "
            "(direction of going)."
        ),
    },
    "THANK-YOU": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/t/thankyou.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/thank+you",
        "how_it_looks": (
            "Flat hand starts at chin/lips and moves forward/down toward the person."
        ),
    },
    "GOOD": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/g/good.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/good",
        "how_it_looks": (
            "Flat hand from chin/mouth down onto the palm of the other hand."
        ),
    },
    "I": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/i/i.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/i",
        "how_it_looks": "Point to your own chest with the index finger.",
    },
    "YOU": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/y/you.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/you",
        "how_it_looks": "Point index finger toward the person you mean.",
    },
    "NEED": {
        "lifeprint": "https://www.lifeprint.com/asl101/pages-signs/n/need.htm",
        "signing_savvy_search": "https://www.signingsavvy.com/search/need",
        "how_it_looks": (
            "Bent index (X) hand moves downward firmly in front of the body "
            "(related to MUST/SHOULD family)."
        ),
    },
}

def _extra(word: str, how: str) -> dict:
    """Entry with dictionary SEARCH links (no guessed deep links) + paraphrased description."""
    q = word.lower().replace("-", " ").replace(" ", "+")
    return {
        "lifeprint": f"https://www.lifeprint.com/search/index.htm?q={q}",
        "signing_savvy_search": f"https://www.signingsavvy.com/search/{q}",
        "how_it_looks": how,
    }


# More school / daily glosses (paraphrased; always confirm in the linked dictionary video).
ASL_REFS.update(
    {
        "NAME": _extra(
            "name",
            "Both hands in H-handshape (index+middle fingers extended together), palms facing "
            "each other. Dominant H taps across the non-dominant H twice, forming an X.",
        ),
        "HELLO": _extra(
            "hello",
            "Flat hand (B) at the temple/forehead, then moves outward and away like a relaxed salute.",
        ),
        "MORNING": _extra(
            "morning",
            "Non-dominant arm held horizontally across body (the horizon). Dominant flat hand "
            "starts at the inside of that elbow and rises upward like a sun coming up.",
        ),
        "MEETING": _extra(
            "meeting",
            "Both hands in flattened-O (fingertips together) facing each other; "
            "bring them together as people gathering.",
        ),
        "EASY": _extra(
            "easy",
            "Both hands in bent-hand shape; the dominant hand brushes upward across the "
            "fingertips of the non-dominant hand (repeated).",
        ),
        "IMPORTANT": _extra(
            "important",
            "Both F-hands start together in front of the chest, then move up and out in an arc "
            "and meet again.",
        ),
        "CLASS": _extra(
            "class",
            "Both hands in C-handshape facing each other; make a circle outward and "
            "finish with the pinky edges together.",
        ),
        "CLOSED": _extra(
            "closed",
            "Both flat hands point up with palms facing out and fingers apart; "
            "bring them together side by side (like closing a door).",
        ),
        "CLOSE": _extra(
            "close",
            "Same idea as CLOSED: two flat hands come together (context decides open/close meaning).",
        ),
        "BATHROOM": _extra(
            "bathroom",
            "T-handshape (fist with thumb between index and middle) shaken side to side.",
        ),
        "TEST": _extra(
            "test",
            "Both index fingers hooked like question marks, moving downward together.",
        ),
        "EXAM": _extra(
            "exam",
            "Same family as TEST: hooked index fingers drawing small question-mark curves downward.",
        ),
        "HOMEWORK": _extra(
            "homework",
            "Compound: HOME (flat-O touches cheek near mouth, then cheek near ear) + "
            "WORK (S-fists, dominant wrist taps on the other wrist).",
        ),
        "HOME": _extra(
            "home",
            "Flattened-O hand touches near the mouth, then moves to the cheek near the ear.",
        ),
        "WORK": _extra(
            "work",
            "Both hands in S-fists; the dominant wrist taps down on the back of the other wrist twice.",
        ),
        "MONDAY": _extra(
            "monday",
            "M-handshape making a small circle in front of the shoulder.",
        ),
        "TUESDAY": _extra("tuesday", "T-handshape making a small circle in front of the shoulder."),
        "FRIDAY": _extra("friday", "F-handshape making a small circle in front of the shoulder."),
        "HEAR": _extra(
            "hear", "Index finger points to / taps near the ear."
        ),
        "SEE": _extra(
            "see", "V-handshape starts at the eyes and moves outward toward what is being seen."
        ),
        "NOT": _extra(
            "not",
            "A-handshape with thumb under the chin; flick the thumb forward/outward.",
        ),
        "UNDERSTAND": _extra(
            "understand",
            "Fist near the forehead; the index finger flicks upward.",
        ),
        "BOOK": _extra(
            "book", "Two flat hands palm-to-palm, then opened like a book."
        ),
        "COFFEE": _extra(
            "coffee", "Two S-fists stacked; the top fist grinds in a circle like a coffee grinder."
        ),
        "LONG": _extra(
            "long", "Dominant index finger draws up along the non-dominant forearm."
        ),
        "HARD": _extra(
            "hard",
            "Both hands in bent-V (claw); the dominant knuckles strike down against the "
            "non-dominant knuckles.",
        ),
        "CAN": _extra(
            "can", "Both S-fists move downward together once (firm, like a nod)."
        ),
        "TOMORROW": _extra(
            "tomorrow", "A-handshape with thumb on the cheek; arc the hand forward."
        ),
        "REPEAT": _extra(
            "repeat",
            "AGAIN family: bent dominant hand arcs over and taps the fingertips into the other palm.",
        ),
        "AGAIN": _extra(
            "again",
            "Bent dominant hand arcs over and taps the fingertips into the non-dominant open palm.",
        ),
        "DUE": _extra(
            "due",
            "OWE/DUE family: index finger taps the other palm (variants exist; check the video).",
        ),
        "MY": _extra("my", "Flat hand pressed against the chest."),
        "LEARN": _extra(
            "learn",
            "Open hand (palm up) takes ‘information’ and brings it with fingertips to the forehead.",
        ),
        "STUDENT": _extra(
            "student",
            "LEARN + person-marker: take information from the palm to the forehead, then person marker.",
        ),
        "TEACHER": _extra(
            "teacher",
            "TEACH (both flattened-O hands near the temples moving out) + person-marker.",
        ),
        "WANT": _extra(
            "want", "Both hands in claw shape (palms up) pulled toward the body."
        ),
        "LOVE": _extra("love", "Both fists (A) crossed over the chest."),
        "SORRY": _extra("sorry", "A-fist makes a circle on the chest."),
        "YES": _extra("yes", "S-fist nods up and down like a head nodding."),
        "NO": _extra("no", "Index+middle fingers snap against the thumb (like a beak closing)."),
        "WHAT": _extra(
            "what", "Both open hands palm up shaking slightly side-to-side, brows furrowed."
        ),
        "WHEN": _extra("when", "Index fingers circle around each other and land together."),
        "WHO": _extra("who", "L/index near chin circles around the mouth, brows furrowed."),
        "WHY": _extra("why", "Fingers touch the forehead, then pull away into a Y-handshape."),
        "HOW": _extra(
            "how",
            "Lifeprint: curved C-hands, palms down, knuckles touching like McDonald's Golden "
            "Arches; roll both hands FORWARD until the arches are upside-down, ending palm-up "
            "in cupping hands. Furrow brows for a real WH-question; in the greeting "
            "'How are you?' brows are RAISED and HOW is one reduced roll (compound HOW-YOU). "
            "Our 2-D skeleton cannot show palm orientation, the forward roll (depth), or brows.",
        ),
    }
)

ASL_REFS.update(
    {
        "BAD": _extra("bad", "Flat hand, palm down, moves down and forward (like swatting something down)."),
        "BOY": _extra("boy", "Flat hand, palm down, at the forehead, then moves down."),
        "BYE": _extra("bye", "Open hand waving side to side."),
        "CLASSROOM": _extra("classroom", "Compound: CLASS (C-hands circle out) + ROOM. Check the dictionary video for the compound."),
        "COME": _extra("come", "Index/middle fingers beckon repeatedly toward the signer (curling in)."),
        "FINISH": _extra("finish", "Both flat hands move outward/down to finish. Check the dictionary video."),
        "FOOD": _extra("food", "Flattened-O at the mouth moves to the palm repeatedly (eating)."),
        "FRIEND": _extra("friend", "Both X-hands hook together, then swap (dominant over non-dominant)."),
        "GIRL": _extra("girl", "Thumb down along the cheek from ear to chin."),
        "HAVE": _extra("have", "Both flat hands, palms down, pull toward the body."),
        "HERE": _extra("here", "Both hands point down in front of you. Check the dictionary video."),
        "KNOW": _extra("know", "Flat hand at the temple moves down to the palm."),
        "LATER": _extra("later", "L-hand waves side to side."),
        "LIKE": _extra("like", "Thumb+pinky (Y) at the chin moves forward."),
        "MORE": _extra("more", "Fingertips tap together repeatedly."),
        "NOW": _extra("now", "Both flat hands, palms down, move down."),
        "STOP": _extra("stop", "Flat hand moves down onto the other palm."),
        "STUDY": _extra("study", "Non-dominant hand held like a book; dominant fingers wiggle at it (Lifeprint)."),
        "THERE": _extra("there", "Flat hand points out to the side."),
        "THEY": _extra("they", "Flat hand points out to the side (plural pointing)."),
        "TIME": _extra("time", "Index finger taps the wrist twice."),
        "WE": _extra("we", "Index points to self, then out to the side."),
        "WEDNESDAY": _extra("wednesday", "W-handshape makes a small circle in front of the shoulder."),
        "SATURDAY": _extra("saturday", "S-handshape makes a small circle in front of the shoulder (check video; some use a wave)."),
        "SUNDAY": _extra("sunday", "S-handshape makes a small circle in front of the shoulder (check video)."),
        "THURSDAY": _extra("thursday", "T/H weekday family: small circle in front of the shoulder. Check the dictionary video."),
        "TODAY": _extra("today", "Both index fingers point/in: check the dictionary video for the exact form."),
    }
)

# ASL manual alphabet — static handshapes (J and Z are traced in the air).
FS_HANDSHAPES = {
    "A": "Fist, thumb alongside the index finger.",
    "B": "Flat hand, fingers up and together, thumb folded across the palm.",
    "C": "Curved hand forming a C.",
    "D": "Index up; other fingers touch the thumb.",
    "E": "Fingertips curled down onto the folded thumb.",
    "F": "Index+thumb circle; other three fingers up.",
    "G": "Index and thumb point sideways, parallel.",
    "H": "Index+middle point sideways together.",
    "I": "Pinky up, others in a fist.",
    "J": "Pinky up (I), then traces a J in the air.",
    "K": "Index+middle up in a V, thumb touches the middle finger.",
    "L": "Index up, thumb out (L shape).",
    "M": "Thumb tucked under three fingers.",
    "N": "Thumb tucked under two fingers.",
    "O": "All fingertips touch the thumb (round O).",
    "P": "Like K but pointing downward.",
    "Q": "Like G but pointing downward.",
    "R": "Index and middle fingers crossed.",
    "S": "Fist, thumb across the front of the fingers.",
    "T": "Fist with thumb between index and middle fingers.",
    "U": "Index+middle up and together.",
    "V": "Index+middle up and apart (peace sign).",
    "W": "Index, middle, ring up and spread.",
    "X": "Index finger hooked.",
    "Y": "Thumb and pinky out (shaka).",
    "Z": "Index finger traces a Z in the air.",
}

FS_PORTAL = "https://www.lifeprint.com/asl101/fingerspelling/abc.htm"


def html_fingerspell_panel(words) -> str:
    """Per-letter real handshape notes for fingerspelled (OOV / name) words."""
    rows = []
    for w in words or []:
        letters = [c.upper() for c in str(w) if c.isalpha()]
        cells = "".join(
            f'<div class="fs-cell"><b>{c}</b><span>{FS_HANDSHAPES.get(c, "")}</span></div>'
            for c in letters
        )
        rows.append(
            f'<div class="asl-card"><div class="asl-gloss">FINGERSPELL · {str(w).upper()}</div>'
            f'<div class="fs-grid">{cells}</div></div>'
        )
    if not rows:
        return ""
    return "".join(rows) + (
        f'<div class="asl-links">Full alphabet chart: '
        f'<a href="{FS_PORTAL}" target="_blank">Lifeprint fingerspelling</a></div>'
    )


PORTALS = {
    "Lifeprint ASL University (Dr. Bill Vicars)": "https://www.lifeprint.com/",
    "Lifeprint sign search": "https://www.lifeprint.com/search/index.htm",
    "HandSpeak dictionary": "https://www.handspeak.com/",
    "Signing Savvy dictionary": "https://www.signingsavvy.com/dictionary",
}


def refs_for_gloss_list(glosses) -> list[dict]:
    out = []
    for g in glosses or []:
        key = str(g).upper().replace("_", "-")
        info = ASL_REFS.get(key)
        if info:
            out.append({"gloss": key, **info})
        else:
            out.append(
                {
                    "gloss": key,
                    "lifeprint": f"https://www.lifeprint.com/search/index.htm?q={key}",
                    "signing_savvy_search": f"https://www.signingsavvy.com/search/{key}",
                    "how_it_looks": (
                        "No baked-in note — open Lifeprint / Signing Savvy video for this gloss."
                    ),
                }
            )
    return out


def html_real_asl_panel(glosses) -> str:
    """HTML card: how certified-dictionary ASL actually moves + links."""
    refs = refs_for_gloss_list(glosses)
    portals = "".join(
        f'<li><a href="{url}" target="_blank" rel="noopener">{name}</a></li>'
        for name, url in PORTALS.items()
    )
    cards = []
    for r in refs:
        links = []
        if r.get("lifeprint"):
            links.append(f'<a href="{r["lifeprint"]}" target="_blank">Lifeprint video</a>')
        if r.get("signing_savvy_search"):
            links.append(
                f'<a href="{r["signing_savvy_search"]}" target="_blank">Signing Savvy</a>'
            )
        if r.get("handspeak"):
            links.append(f'<a href="{r["handspeak"]}" target="_blank">HandSpeak</a>')
        cards.append(
            f"""
            <div class="asl-card">
              <div class="asl-gloss">{r['gloss']}</div>
              <div class="asl-move"><b>How it actually looks:</b> {r['how_it_looks']}</div>
              <div class="asl-links">{' · '.join(links)}</div>
            </div>
            """
        )
    return f"""
    <div class="asl-wrap">
      <div class="asl-warn">
        ⚠ LipSign demo skeletons are <b>NOT certified ASL</b>.
        Real movement = Deaf-instructor dictionaries below (open the videos).
      </div>
      {''.join(cards)}
      <div class="asl-portals"><b>Full dictionaries:</b><ul>{portals}</ul></div>
    </div>
    """
