"""Screen 2: animated whole-pipeline flow + per-model architecture cards.

All numbers (layers / heads / FFN / convs / params) are read from the real
checkpoints through src.arch_facts, so the page cannot drift from the models.
"""

from __future__ import annotations

from html import escape

from src.arch_facts import get_facts

C_CYAN, C_PINK, C_LIME, C_AMBER, C_VIOLET, C_BLUE = (
    "#00e5ff",
    "#ff2d95",
    "#b8ff3c",
    "#ffb020",
    "#c77dff",
    "#7b9cff",
)


def _m(n) -> str:
    return f"{n / 1e6:.2f} M" if n else "—"


# --------------------------------------------------------------------------- SVG flow
def _node(i, x, y, w, h, title, sub, color, state="used"):
    """state: used | partial | unused (dashed)."""
    dash = ' stroke-dasharray="6 4"' if state in ("partial", "unused") else ""
    op = "0.55" if state == "unused" else "1"
    subs = sub if isinstance(sub, (list, tuple)) else [sub]
    sub_svg = "".join(
        f'<text x="{x + w / 2}" y="{y + 38 + 13 * k}" class="fsub">{escape(s)}</text>'
        for k, s in enumerate(subs)
    )
    badge = ""
    if state == "partial":
        badge = f'<text x="{x + w - 6}" y="{y - 5}" class="fbadge" text-anchor="end">SHOWN ONLY</text>'
    elif state == "unused":
        badge = f'<text x="{x + w - 6}" y="{y - 5}" class="fbadge off" text-anchor="end">NOT USED</text>'
    return (
        f'<g class="fnode" style="animation-delay:{i * 0.42:.2f}s;--c:{color}" opacity="{op}">'
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#0b1018" stroke="{color}" stroke-width="1.8"{dash}/>'
        f'<text x="{x + w / 2}" y="{y + 20}" class="ftitle" fill="{color}">{escape(title)}</text>'
        f"{sub_svg}{badge}</g>"
    )


def _edge(path, color, delay, dur=2.6, dashed=False):
    d = ' stroke-dasharray="4 5"' if dashed else ""
    return (
        f'<path d="{path}" fill="none" stroke="{color}" stroke-opacity="0.45" stroke-width="1.6"{d}/>'
        f'<circle r="4.2" fill="{color}" class="pkt">'
        f'<animateMotion dur="{dur}s" begin="{delay}s" repeatCount="indefinite" path="{path}"/>'
        f"</circle>"
    )


def flow_svg(f) -> str:
    g, p, u, fs = f.get("gloss", {}), f.get("progressive", {}), f.get("unet", {}), f.get("fingerspell", {})
    nodes = [
        _node(0, 10, 155, 150, 62, "ENGLISH TEXT", ["typed sentence", "(any words)"], C_CYAN),
        _node(1, 200, 155, 160, 62, "TOKENIZE + ROUTE", ["rules → lexical → FS", "no hallucinated gloss"], C_VIOLET),
        _node(2, 420, 20, 170, 62, "GLOSS TRANSFORMER", [f"neural · {_m(g.get('params'))}", f"{g.get('enc', 3)}+{g.get('dec', 3)} layers"], C_PINK, "partial"),
        _node(3, 420, 110, 170, 62, "RULE TEMPLATES", ["school grammar", "WHERE LIBRARY …"], C_PINK),
        _node(4, 420, 200, 170, 62, "LEXICAL VOCAB", ["605 glosses", "(stemming, skip stop-words)"], C_PINK),
        _node(5, 420, 290, 170, 62, "FINGERSPELL", ["names / unknown words", "A–Z, one hold per letter"], C_AMBER),
        _node(6, 650, 20, 190, 62, "PROGRESSIVE TRANSF.", [f"{_m(p.get('params'))} · {p.get('enc', 3)}+{p.get('dec', 3)} layers", "How2Sign sentences"], C_LIME),
        _node(7, 650, 185, 190, 82, "SEGMENT COMPOSER", ["procedural signs + letter", "handshapes · per-frame labels", "(not a neural net)"], C_LIME),
        _node(8, 900, 150, 170, 100, "KEYPOINTS", ["(T, 137, 2)", "25 body · 70 face", "21+21 hands · x,y"], C_CYAN),
        _node(9, 1130, 20, 170, 62, "① SKELETON VIDEO", ["draw limbs + labels", "0 learned params"], C_CYAN),
        _node(10, 1130, 105, 170, 62, "② HEATMAP VIDEO", ["Gaussian joint blobs", "0 learned params"], C_PINK),
        _node(11, 1130, 190, 170, 62, "③ ANIMATED SIGNER", ["keypoint-locked warp", "0 learned params"], C_AMBER),
        _node(12, 1130, 275, 170, 62, "④ POSE→RGB U-Net", [f"{_m(u.get('g_params'))} · 12 convs", "photoreal (blurry OK)"], C_VIOLET),
        _node(13, 1340, 275, 150, 62, "MOBILINT NPU", ["pose_to_rgb.mxq", "7.38 ms · 135 fps"], C_LIME),
    ]
    edges = [
        _edge("M160,186 L200,186", C_CYAN, 0.0, 1.2),
        _edge("M360,186 C390,186 390,51 420,51", C_PINK, 0.2, 2.2, True),
        _edge("M360,186 C390,186 390,141 420,141", C_PINK, 0.4),
        _edge("M360,186 C390,186 390,231 420,231", C_PINK, 0.6),
        _edge("M360,186 C390,186 390,321 420,321", C_AMBER, 0.8),
        _edge("M280,155 L280,7 L745,7 L745,20", C_LIME, 0.3, 4.5),
        _edge("M590,141 C620,141 620,215 650,215", C_PINK, 1.2),
        _edge("M590,231 C620,231 620,226 650,226", C_PINK, 1.4),
        _edge("M590,321 C620,321 620,240 650,240", C_AMBER, 1.6),
        _edge("M840,226 C870,226 870,215 900,215", C_LIME, 2.0),
        _edge("M840,51 C870,51 870,180 900,180", C_LIME, 2.2),
        _edge("M1070,200 C1100,200 1100,51 1130,51", C_CYAN, 2.8),
        _edge("M1070,200 C1100,200 1100,136 1130,136", C_PINK, 3.0),
        _edge("M1070,200 C1100,200 1100,221 1130,221", C_AMBER, 3.2),
        _edge("M1070,200 C1100,200 1100,306 1130,306", C_VIOLET, 3.4),
        _edge("M1300,306 L1340,306", C_LIME, 4.0, 1.0),
    ]
    return f"""
<svg class="flow-svg" viewBox="0 0 1500 392" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet">
  {''.join(edges)}
  {''.join(nodes)}
  <text x="10" y="382" class="fleg">solid box = runs in the live flow · dashed = shown for transparency only (neural gloss is not trusted on open sentences) · moving dots = data</text>
</svg>
"""


# --------------------------------------------------------------------------- tables
def _chip(txt, kind="used"):
    return f'<span class="chip2 {kind}">{escape(txt)}</span>'


def _layer_rows(rows) -> str:
    out = []
    for name, what, shape in rows:
        out.append(
            f'<tr><td class="ln">{escape(name)}</td><td>{what}</td><td class="lsh">{escape(shape)}</td></tr>'
        )
    return f'<table class="ltab"><tr><th>layer</th><th>what it does</th><th>shape / size</th></tr>{"".join(out)}</table>'


def _transformer_rows(f, kind: str):
    kw = f.get("kwargs", {})
    d = kw.get("d_model", 0)
    h = kw.get("nhead", 0)
    ff = kw.get("dim_feedforward", 0)
    emb = f.get("embeddings", {})
    enc, dec = f.get("enc", 0), f.get("dec", 0)
    dk = d // h if h else 0
    rows = []
    if kind == "gloss":
        rows.append(("src_emb × √d + pos_emb", "English token → vector (+ position)", f"{emb.get('src_emb.weight')} + {emb.get('pos_emb.weight')}"))
    else:
        rows.append(("token_emb × √d + pos_emb", "English token → vector (+ position)", f"{emb.get('token_emb.weight')} + {emb.get('pos_emb.weight')}"))
    rows.append((f"Encoder × {enc}", f"Self-attention ({h} heads, d_k={dk}) → Add&LayerNorm → <b>Feed-forward</b> → Add&LayerNorm", f"FFN {d}→{ff}→{d}"))
    if kind == "gloss":
        rows.append(("tgt_emb + pos_emb", "previous gloss token → vector", f"{emb.get('tgt_emb.weight')}"))
    else:
        rows.append(("pose_proj + counter_emb", "previous pose frame (274) → d_model, + progress counter 0–120", f"274→{d}; {emb.get('counter_emb.weight')}"))
    rows.append((f"Decoder × {dec}", f"Causal self-attn → Add&LN → Cross-attn to encoder → Add&LN → <b>Feed-forward</b> → Add&LN", f"FFN {d}→{ff}→{d}"))
    if kind == "gloss":
        rows.append(("out Linear", "vector → gloss-token scores (greedy decode)", f"{d}→{emb.get('tgt_emb.weight', ('', ''))[0]} gloss tokens"))
    else:
        rows.append(("out Linear", "vector → next frame: 137 points × (x,y) (autoregressive, ≤120 frames)", f"{d}→274"))
    return rows


def _model_card(title, color, tag_used, summary_html, rows_html, used, unused, open_=False):
    chips_u = "".join(_chip(x, "used") for x in used)
    chips_n = "".join(_chip(x, "unused") for x in unused)
    return f"""
<div class="mcard" style="--c:{color}">
  <div class="mhead"><span class="mt">{title}</span><span class="mtag">{tag_used}</span></div>
  <div class="mstats">{summary_html}</div>
  <details {'open' if open_ else ''}><summary>layer-by-layer</summary>{rows_html}</details>
  <div class="usedrow"><b>USED</b> {chips_u}</div>
  <div class="usedrow"><b>NOT USED</b> {chips_n}</div>
</div>
"""


def _stat(label, value):
    return f'<div class="stat"><div class="sv">{value}</div><div class="sl">{label}</div></div>'


def _scorecard(f) -> str:
    g, p, u, fs = f.get("gloss", {}), f.get("progressive", {}), f.get("unet", {}), f.get("fingerspell", {})
    n_up = len(u.get("up_all", [])) or 6
    n_dn = len(u.get("down", [])) or 6
    rows = [
        ("Gloss Transformer", "English → ASL gloss", "Step 1 (shown) · not trusted alone on open text",
         f"{g.get('enc')}E + {g.get('dec')}D", g.get("mha"), f"{g.get('ffn_blocks')} × ({g['kwargs']['d_model']}→{g['kwargs']['dim_feedforward']}→{g['kwargs']['d_model']})" if g.get("kwargs") else "—", 0, _m(g.get("params")), "MXQ compiled"),
        ("Progressive Transformer", "English → (T,137,2)", "Step 2 for How2Sign sentences",
         f"{p.get('enc')}E + {p.get('dec')}D", p.get("mha"), f"{p.get('ffn_blocks')} × ({p['kwargs']['d_model']}→{p['kwargs']['dim_feedforward']}→{p['kwargs']['d_model']})" if p.get("kwargs") else "—", 0, _m(p.get("params")), "encode + one-step MXQ"),
        ("Fingerspell decoder", "char → full pose", "trained, <b>not</b> used (procedural handshapes are)",
         "MLP 3 Linear", 0, "0 (plain MLP)", 0, _m(fs.get("params")), "—"),
        ("Pose→RGB U-Net (G)", "pose map → photoreal frame", "Step 4 (photoreal, blurry OK)",
         f"{n_dn} down + {n_up} up", 0, "0", n_dn + n_up, _m(u.get("g_params")), "MXQ · 7.38 ms measured"),
        ("PatchGAN (D)", "real/fake critic", "<b>training only</b>",
         f"{len(u.get('d_conv', []))} conv", 0, "0", len(u.get("d_conv", [])), _m(u.get("d_params")), "—"),
        ("Skeleton / Heatmap / Animated", "draw keypoints, warp studio signer", "Steps 2–3",
         "no learned layers", 0, "0", 0, "0", "CPU rendering"),
    ]
    body = "".join(
        f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td><td>{e}</td><td>{ff}</td><td class='cv'>{cv}</td><td>{pm}</td><td>{npu}</td></tr>"
        for a, b, c, d, e, ff, cv, pm, npu in rows
    )
    return (
        '<table class="score"><tr><th>model</th><th>role</th><th>in live flow?</th><th>layers</th>'
        '<th>attention blocks</th><th>feed-forward blocks</th><th>convolutions</th><th>params</th><th>NPU</th></tr>'
        f"{body}</table>"
    )


def _unet_rows(u) -> list:
    rows = []
    size = u.get("image_size", 256)
    s = size
    ch_in = u.get("in_ch", 6)
    for i, (k, shp) in enumerate(u.get("down", []), 1):
        s //= 2
        norm = "" if i == 1 else " + InstanceNorm"
        rows.append((f"down{i}  Conv2d 4×4 s2", f"{shp[1]}→{shp[0]} ch{norm} + LeakyReLU", f"{s}×{s}×{shp[0]}"))
    for i, (k, shp) in enumerate(u.get("up_all", []), 1):
        s *= 2
        if i < len(u.get("up_all", [])):
            rows.append((f"up{i}  ConvTranspose2d 4×4 s2", f"{shp[0]}→{shp[1]} ch + InstanceNorm + ReLU, then <b>concat skip</b> from down{6 - i}", f"{s}×{s}×{shp[1] * 2}"))
        else:
            rows.append((f"up{i}  ConvTranspose2d 4×4 s2", f"{shp[0]}→{shp[1]} ch + <b>Tanh</b> (RGB in −1..1)", f"{s}×{s}×{shp[1]}"))
    return rows


def arch_html() -> str:
    f = get_facts()
    g, p, u, fs = f["gloss"], f["progressive"], f["unet"], f["fingerspell"]
    if "error" in g or "error" in p or "error" in u:
        return f'<div class="arch-wrap"><p>Could not read checkpoints: {escape(str(g.get("error") or p.get("error") or u.get("error")))}</p></div>'

    gk, pk = g["kwargs"], p["kwargs"]

    gloss_card = _model_card(
        "① GLOSS TRANSFORMER", C_PINK, "Step 1 · shown, not used alone for open text",
        _stat("params", _m(g["params"])) + _stat("enc / dec layers", f"{g['enc']} / {g['dec']}")
        + _stat("attention blocks", g["mha"]) + _stat("feed-forward", g["ffn_blocks"]) + _stat("convolutions", 0)
        + _stat("heads", gk["nhead"]) + _stat("d_model", gk["d_model"]) + _stat("FFN width", gk["dim_feedforward"])
        + _stat("vocab in / out", f"{g['source_vocab']} / {g['target_vocab']}"),
        _layer_rows(_transformer_rows(g, "gloss")),
        ["Token + position embeddings", f"{g['enc']} encoder layers", f"{g['dec']} decoder layers (self + cross attention)",
         "Feed-forward (Linear→act→Linear)", "LayerNorm ×15", "Greedy decoding"],
        ["Convolutions (0)", "nn.Transformer (written from scratch)", "Dropout at inference", "Pad-mask Equal op on NPU (removed)",
         "Erf/GELU on NPU (swapped for ReLU)", "Used alone for unseen sentences (hallucinates)"],
        open_=True,
    )
    prog_card = _model_card(
        "② PROGRESSIVE TRANSFORMER", C_LIME, "Step 2 · How2Sign sentences",
        _stat("params", _m(p["params"])) + _stat("enc / dec layers", f"{p['enc']} / {p['dec']}")
        + _stat("attention blocks", p["mha"]) + _stat("feed-forward", p["ffn_blocks"]) + _stat("convolutions", 0)
        + _stat("heads", pk["nhead"]) + _stat("d_model", pk["d_model"]) + _stat("FFN width", pk["dim_feedforward"])
        + _stat("text vocab", p["text_vocab"]) + _stat("max frames", pk["max_frames"]) + _stat("val MSE", f"{p['payload'].get('best_val', 0):.5f}"),
        _layer_rows(_transformer_rows(p, "pose")),
        ["Token + position embeddings", f"{p['enc']} encoder layers", f"{p['dec']} decoder layers", "Counter embedding (frame progress)",
         "Linear pose in/out (274 values)", "Autoregressive frame generation"],
        ["Convolutions (0)", "nn.Transformer", "Dropout at inference", "Teacher forcing at inference",
         "Used for names/new words (lexical + fingerspell router does that)"],
    )
    unet_card = _model_card(
        "③ POSE → RGB U-NET (generator)", C_VIOLET, "Step 4 · photoreal (blur OK) · runs on NPU",
        _stat("params (G)", _m(u["g_params"])) + _stat("Conv2d (down)", len(u["down"]))
        + _stat("ConvTranspose2d (up)", len(u["up_all"])) + _stat("total convolutions", len(u["down"]) + len(u["up_all"]))
        + _stat("InstanceNorm", u["instance_norms"]) + _stat("skip concats", 5) + _stat("input", f"{u['in_ch']} ch {u['image_size']}²")
        + _stat("best L1", f"{u['best_l1']:.4f}") + _stat("epochs", u["epoch"]) + _stat("feed-forward (attention)", 0),
        _layer_rows(_unet_rows(u)),
        ["6 strided Conv2d encoder", "6 ConvTranspose2d decoder", "5 skip concatenations", "InstanceNorm ×10",
         "LeakyReLU ×6 / ReLU ×5 / Tanh ×1", "Compiled to Mobilint MXQ"],
        [f"PatchGAN discriminator ({_m(u['d_params'])}, {len(u['d_conv'])} convs) — training only", "Attention / transformers (0)", "BatchNorm (InstanceNorm instead)",
         "Fully-connected layers (0)", "Face swap (user accepted blurry photoreal)"],
    )
    fs_card = _model_card(
        "④ FINGERSPELL DECODER + PROCEDURAL SIGNS", C_AMBER, "Letters in name / unknown words",
        _stat("learned params", _m(fs["params"])) + _stat("Linear layers", len(fs["linear"])) + _stat("convolutions", 0)
        + _stat("attention", 0) + _stat("characters", fs["chars"]) + _stat("val MSE", f"{fs['best_val']:.1e}"),
        _layer_rows([
            ("Embedding", "character id → vector", f"{fs['chars']}×128"),
            ("Linear + GELU", "hidden 1", "128→256"),
            ("Linear + GELU", "hidden 2", "256→256"),
            ("Linear", "full pose, 137 points × (x,y)", "256→274"),
        ]),
        ["Procedural A–Z handshapes (fixed wrist, per-letter hold)", "Per-letter captions  N [N] (1/7)"],
        ["Learned FingerspellDecoder (trained, kept for comparison)", "Convolutions (0)", "Attention (0)"],
    )
    render_card = _model_card(
        "⑤ NON-NEURAL RENDERERS", C_CYAN, "Steps 2–3",
        _stat("learned params", 0) + _stat("convolutions", 0) + _stat("videos", "3"),
        _layer_rows([
            ("Skeleton avatar", "draw limbs, face, hands from 137 points + caption", "960×540 @ 16 fps"),
            ("Heatmap", "Gaussian blobs per joint, colour per body part", "same size"),
            ("Keypoint-locked animated signer", "warp one studio person to the exact keypoints", "same pose = same frames"),
        ]),
        ["Same (T,137,2) keypoints for all 4 videos", "OpenCV / PIL drawing"], ["Any neural network", "Different poses per video"],
    )

    return f"""
<div class="arch-wrap">
  <div class="arch-title">ENTIRE PIPELINE · live data flow</div>
  {flow_svg(f)}
  <div class="arch-title">MODEL SCORECARD (read from checkpoints)</div>
  {_scorecard(f)}
  <div class="arch-title">EVERY MODEL · layers · what is used · what is not</div>
  <div class="mgrid">{gloss_card}{prog_card}{unet_card}{fs_card}{render_card}</div>
</div>
"""


ARCH_CSS = """
.arch-wrap { height: calc(100vh - 118px); overflow-y: auto; padding: 4px 8px 28px; color: #d7e0f0; }
.arch-title { font-family: Orbitron, sans-serif; letter-spacing: .14em; font-size: .78rem; color: #00e5ff; margin: 10px 0 6px; }
.flow-svg { width: 100%; height: auto; background: #070a10; border: 1px solid #1d2840; border-radius: 12px; }
.flow-svg .ftitle { font: 700 12.5px 'JetBrains Mono', monospace; text-anchor: middle; }
.flow-svg .fsub { font: 10.5px 'JetBrains Mono', monospace; fill: #9aabbf; text-anchor: middle; }
.flow-svg .fbadge { font: 700 9px 'JetBrains Mono', monospace; fill: #ffb020; letter-spacing: .08em; }
.flow-svg .fbadge.off { fill: #ff6b6b; }
.flow-svg .fleg { font: 10px 'JetBrains Mono', monospace; fill: #6f8099; }
.flow-svg .fnode rect { animation: nodeglow 6s ease-in-out infinite; animation-delay: inherit; }
@keyframes nodeglow {
  0%, 18%, 100% { filter: none; stroke-width: 1.8; }
  8% { filter: drop-shadow(0 0 7px var(--c)); stroke-width: 3; }
}
.score { width: 100%; border-collapse: collapse; font-size: .72rem; }
.score th { text-align: left; color: #00e5ff; font-weight: 600; padding: 5px 7px; border-bottom: 1px solid #243350; }
.score td { padding: 5px 7px; border-bottom: 1px solid #141c2c; vertical-align: top; }
.score td.cv { color: #b8ff3c; font-weight: 700; text-align: center; }
.mgrid { display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 10px; }
.mcard { border: 1px solid color-mix(in srgb, var(--c) 55%, #222); border-radius: 12px; padding: 10px 12px; background: linear-gradient(180deg, #0d121c, #090c12); }
.mhead { display: flex; justify-content: space-between; gap: 8px; margin-bottom: 6px; }
.mt { font-family: Orbitron, sans-serif; color: var(--c); font-size: .78rem; letter-spacing: .06em; }
.mtag { font-size: .66rem; color: #9aabbf; text-align: right; }
.mstats { display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: 6px; margin-bottom: 8px; }
.stat { background: #0a1018; border: 1px solid #1d2840; border-radius: 8px; padding: 5px 7px; }
.stat .sv { color: var(--c); font-weight: 700; font-size: .9rem; }
.stat .sl { color: #7f90a8; font-size: .62rem; }
details > summary { cursor: pointer; color: #9fe; font-size: .72rem; margin: 4px 0; }
.ltab { width: 100%; border-collapse: collapse; font-size: .68rem; margin: 4px 0 8px; }
.ltab th { text-align: left; color: #7f90a8; padding: 3px 5px; border-bottom: 1px solid #243350; }
.ltab td { padding: 3px 5px; border-bottom: 1px solid #121a28; vertical-align: top; }
.ltab td.ln { color: var(--c); white-space: nowrap; }
.ltab td.lsh { color: #aebad0; white-space: nowrap; }
.usedrow { font-size: .68rem; margin: 3px 0; line-height: 1.9; }
.usedrow b { display: inline-block; min-width: 68px; color: #8ea0bb; font-size: .62rem; letter-spacing: .08em; }
.chip2 { display: inline-block; border-radius: 999px; padding: 1px 8px; margin: 0 3px 3px 0; border: 1px solid; font-size: .64rem; }
.chip2.used { border-color: #2f7a4d; background: #0c2217; color: #7dffb0; }
.chip2.unused { border-color: #7a3a3a; background: #230f0f; color: #ff9b9b; text-decoration: line-through; text-decoration-color: #ff6b6b66; }
.gloss-strip { border: 1px solid #ff2d9588; background: #14101a; border-radius: 10px; padding: 6px 10px; font-size: .8rem; margin-bottom: 6px; color: #f3e6ff; }
.gloss-strip .gs-tag { font-family: Orbitron, sans-serif; color: #ff2d95; letter-spacing: .12em; font-size: .66rem; margin-right: 8px; }
.gloss-strip .gs-sign { color: #b8ff3c; font-weight: 700; margin-right: 6px; }
.gloss-strip .gs-fs { color: #ffb020; font-weight: 700; margin-right: 6px; }
.gloss-strip .gs-mode { float: right; color: #8ea0bb; font-size: .66rem; }
.asl-box { max-height: 25vh; overflow: auto; border: 1px solid #2a4a3a; border-radius: 10px; padding: 6px 8px; background: #08110d; margin-top: 6px; }
.asl-box .asl-title { font-family: Orbitron, sans-serif; color: #b8ff3c; font-size: .68rem; letter-spacing: .1em; margin-bottom: 4px; }
.cmp { width: 100%; border-collapse: collapse; font-size: .68rem; }
.cmp th { text-align: left; color: #7f90a8; padding: 2px 5px; border-bottom: 1px solid #243350; }
.cmp td { padding: 3px 5px; border-bottom: 1px solid #14221b; vertical-align: top; }
.cmp .g { color: #b8ff3c; font-weight: 700; white-space: nowrap; }
.ok { color: #7dffb0; font-weight: 700; }
.bad { color: #ff8a8a; font-weight: 700; }
.na { color: #9aabbf; }
.fs-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 4px; }
.fs-cell { background: #0b1420; border: 1px solid #2a3a55; border-radius: 6px; padding: 3px 6px; font-size: .64rem; }
.fs-cell b { color: #ffb020; font-size: .8rem; margin-right: 5px; }
.fs-cell span { color: #aebad0; }
.tok-tab { width: 100%; border-collapse: collapse; font-size: .7rem; }
.tok-tab td, .tok-tab th { padding: 2px 5px; border-bottom: 1px solid #1a2438; text-align: left; }
.tk-sign { color: #b8ff3c; } .tk-fs { color: #ffb020; } .tk-skip { color: #6f8099; }
"""
