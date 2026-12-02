"""HTML helpers for the flow UI: gloss plan, gloss strip, ASL-dictionary comparison."""

from __future__ import annotations

from html import escape

from src.asl_dictionary_refs import PORTALS, html_fingerspell_panel, refs_for_gloss_list
from src.asl_motion_check import checks_for_sentence


def build_gloss_plan(sentence: str, exact_h2s: bool = False) -> dict:
    """What actually drives the keypoints.

    template     : school grammar (rule_based_gloss)
    progressive  : exact How2Sign val sentence → Progressive Transformer
    lexical      : everything else → lexical glosses, unknown words/names fingerspelled
    """
    from src.lexical_vocab import resolve_token, sentence_to_segments
    from src.pose_dataset import tokenize
    from src.text_rules import rule_based_gloss

    toks = tokenize(sentence)
    ruled = rule_based_gloss(sentence)
    rows = []
    for t in toks:
        r = resolve_token(t)
        if r is None:
            rows.append({"token": t, "kind": "skip", "value": "—"})
        elif r[0] == "lex":
            rows.append({"token": t, "kind": "sign", "value": r[1]})
        else:
            rows.append({"token": t, "kind": "fs", "value": t.upper()})
    segs, lex_gloss, _syn, oov = sentence_to_segments(toks)
    if ruled:
        mode = "template"
        glosses = list(ruled) if isinstance(ruled, list) else str(ruled).split()
        segments = [("lex", g) for g in glosses]
        gloss_text = " ".join(glosses)
        rows = [{"token": g, "kind": "sign", "value": g} for g in glosses]
    elif exact_h2s:
        mode = "progressive"
        segments, gloss_text = segs, lex_gloss
        glosses = [v for k, v in segs if k == "lex"]
    else:
        mode = "lexical"
        segments, gloss_text = segs, lex_gloss
        glosses = [v for k, v in segs if k == "lex"]
    fs_words = [v for k, v in segments if k == "fs"]
    return {
        "mode": mode,
        "toks": toks,
        "rows": rows,
        "segments": segments,
        "gloss_text": gloss_text,
        "glosses": glosses,
        "fs_words": fs_words,
    }


MODE_LABEL = {
    "template": "school-grammar rules → gloss-aligned signs",
    "lexical": "lexical router → signs + fingerspelling",
    "progressive": "How2Sign sentence → Progressive Transformer",
}


def html_gloss_strip(plan: dict | None) -> str:
    if not plan:
        return '<div class="gloss-strip"><span class="gs-tag">GLOSS</span><span class="na">run STEP 1 to see the gloss</span></div>'
    parts = []
    for kind, val in plan["segments"]:
        if kind == "lex":
            parts.append(f'<span class="gs-sign">{escape(val)}</span>')
        else:
            parts.append(f'<span class="gs-fs">{escape(val.upper())}(FS)</span>')
    body = " ".join(parts) or '<span class="na">(nothing to sign)</span>'
    return (
        f'<div class="gloss-strip"><span class="gs-tag">GLOSS</span>{body}'
        f'<span class="gs-mode">{escape(MODE_LABEL.get(plan["mode"], plan["mode"]))}</span></div>'
    )


def html_token_table(plan: dict) -> str:
    rows = []
    for r in plan["rows"]:
        cls = {"sign": "tk-sign", "fs": "tk-fs", "skip": "tk-skip"}[r["kind"]]
        what = {
            "sign": "SIGN (lexical gloss)",
            "fs": "FINGERSPELL (not in vocab)",
            "skip": "skipped (function word)",
        }[r["kind"]]
        rows.append(
            f'<tr><td>{escape(r["token"])}</td><td class="{cls}"><b>{escape(r["value"])}</b></td>'
            f'<td class="{cls}">{what}</td></tr>'
        )
    return '<table class="tok-tab"><tr><th>English</th><th>→ gloss</th><th>type</th></tr>' + "".join(rows) + "</table>"


def _links(r: dict) -> str:
    ls = []
    if r.get("lifeprint"):
        ls.append(f'<a href="{r["lifeprint"]}" target="_blank">Lifeprint</a>')
    if r.get("signing_savvy_search"):
        ls.append(f'<a href="{r["signing_savvy_search"]}" target="_blank">SigningSavvy</a>')
    if r.get("handspeak"):
        ls.append(f'<a href="{r["handspeak"]}" target="_blank">HandSpeak</a>')
    return " · ".join(ls)


def html_asl_compare(plan: dict | None, pose=None, captions=None) -> str:
    """Right-panel box: real ASL (dictionary) vs what this video does."""
    if not plan:
        return '<div class="asl-box"><div class="asl-title">REAL ASL vs MODEL VIDEO</div><span class="na">Lock a sentence and run step 1.</span></div>'
    checks = {}
    if pose is not None and captions:
        signs, _letters = checks_for_sentence(pose, captions)
        for c in signs:
            checks.setdefault(c["gloss"], c)
    try:
        from src.fingerspell import SIGN_SPECS

        designed = set(SIGN_SPECS)
    except Exception:
        designed = set()
    refs = refs_for_gloss_list(plan["glosses"])
    rows = []
    for r in refs:
        c = checks.get(r["gloss"])
        is_designed = r["gloss"] in designed
        badge = (
            '<br/><span class="ok">designed sign</span>'
            if is_designed
            else '<br/><span class="bad">PLACEHOLDER motion — not real ASL</span>'
        )
        if c is None:
            verdict = '<span class="na">not measured yet</span>' if pose is None else '<span class="na">no per-sign frames</span>'
        elif c["match"] == True:  # noqa: E712 (numpy bool safe)
            verdict = f'<span class="ok">✓ plausible</span><br/><span class="na">{escape(c["reason"])}</span>'
        elif c["match"] == False:  # noqa: E712
            verdict = f'<span class="bad">✗ differs</span><br/><span class="na">{escape(c["reason"])}</span>'
        else:
            verdict = f'<span class="na">– {escape(c["reason"])}</span>'
        rows.append(
            f'<tr><td class="g">{escape(r["gloss"])}{badge}</td>'
            f'<td>{escape(r["how_it_looks"])}<br/>{_links(r)}</td><td>{verdict}</td></tr>'
        )
    table = ""
    if rows:
        table = (
            '<table class="cmp"><tr><th>sign</th><th>how it really looks (ASL dictionary)</th>'
            "<th>our keypoints (heuristic)</th></tr>" + "".join(rows) + "</table>"
        )
    fs_html = html_fingerspell_panel(plan["fs_words"])
    note = (
        '<div class="na" style="margin-top:4px">Demo poses are procedural/model output — '
        "<b>not Deaf-certified ASL</b>. Open the dictionary links to see the real signer.</div>"
    )
    portals = " · ".join(f'<a href="{u}" target="_blank">{escape(n.split(" (")[0])}</a>' for n, u in PORTALS.items())
    if plan["mode"] == "progressive":
        note = (
            '<div class="na">Progressive Transformer output has no per-sign alignment, so the motion check is skipped; '
            "dictionary notes below are for the lexical gloss of the same sentence.</div>" + note
        )
    return (
        '<div class="asl-box"><div class="asl-title">REAL ASL (DICTIONARY) vs OUR VIDEOS</div>'
        f"{table}{fs_html}{note}<div class=\"asl-portals\">{portals}</div></div>"
    )
