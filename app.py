import base64
import html
import io

import numpy as np
import streamlit as st
from PIL import Image

from agent import run_agent, USING_REAL_MODEL, USING_REAL_GRADCAM
from src.report_generator import generate_report

st.set_page_config(
    page_title="BoneGuard AI",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# class -> (hex, rgb)
SEV = {
    "Normal": ("#22F2A0", "34,242,160"),
    "Benign": ("#FFC24B", "255,194,75"),
    "Malignant": ("#FF4D6A", "255,77,106"),
}

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stHeader"] {background: transparent;}
html, body, .stApp {color-scheme: dark;}
.stApp {background: radial-gradient(ellipse at 12% 8%, #0B2A5B 0%, transparent 45%),
        radial-gradient(ellipse at 92% 85%, #06306B 0%, transparent 42%), #030A18;}
.stApp::before {content: ""; position: fixed; inset: 0; pointer-events: none;
        background-image: linear-gradient(rgba(57,208,255,.05) 1px, transparent 1px),
                          linear-gradient(90deg, rgba(57,208,255,.05) 1px, transparent 1px);
        background-size: 40px 40px; animation: grid 8s linear infinite;}
.block-container {max-width: 1280px; padding-top: 1rem; padding-bottom: 3rem;}
.stApp p, .stApp label, .stApp li, .stApp span, .stApp div {color: #DCEBFF;}

@keyframes grid {to {background-position: 40px 40px;}}
@keyframes rise {from {opacity: 0; transform: translateY(14px);}}
@keyframes grow {from {width: 0;}}
@keyframes fill {from {stroke-dashoffset: 326.7;}}
@keyframes sweep {from {top: -22%;} to {top: 100%;}}
@keyframes wipe {from {clip-path: inset(0 100% 0 0);}}
@keyframes glow {0%,100% {box-shadow: 0 0 10px 0 var(--g);} 50% {box-shadow: 0 0 30px 6px var(--g);}}
@keyframes pulse {0% {box-shadow: 0 0 0 0 rgba(34,242,160,.7);} 100% {box-shadow: 0 0 0 10px rgba(34,242,160,0);}}
@keyframes s1 {from {transform: rotateX(72deg) rotateZ(0);} to {transform: rotateX(72deg) rotateZ(360deg);}}
@keyframes s2 {from {transform: rotateX(72deg) rotateZ(360deg);} to {transform: rotateX(72deg) rotateZ(0);}}
@keyframes pulse2 {50% {transform: scale(1.5); opacity: .7;}}
@keyframes float {50% {transform: translateY(-12px);}}
@keyframes ecg {from {stroke-dashoffset: 600;} to {stroke-dashoffset: 0;}}
@keyframes ring {0% {transform: scale(.8); opacity: .8;} 100% {transform: scale(1.6); opacity: 0;}}

.neon {position: relative; background: linear-gradient(160deg, rgba(10,34,76,.8), rgba(4,14,36,.86));
       border: 1px solid rgba(57,208,255,.5); border-radius: 20px; padding: 1.2rem 1.3rem; margin-bottom: 1rem;
       box-shadow: 0 0 26px rgba(0,140,255,.22), inset 0 0 36px rgba(0,110,255,.1); animation: rise .6s ease-out both;}
.neon::before, .neon::after {content: ""; position: absolute; width: 22px; height: 22px;
       border: 3px solid #39D0FF; filter: drop-shadow(0 0 6px #39D0FF);}
.neon::before {top: -2px; left: -2px; border-right: 0; border-bottom: 0; border-top-left-radius: 20px;}
.neon::after {bottom: -2px; right: -2px; border-left: 0; border-top: 0; border-bottom-right-radius: 20px;}
.neon h3 {margin: 0 0 .8rem 0; font-size: 1.15rem; color: #fff !important;}
.muted {color: #7FA3C7 !important; font-size: .88rem;}

.top {display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 1rem; margin-bottom: 1.1rem;}
.brand {display: flex; align-items: center; gap: 1rem;}
.logo {width: 64px; height: 72px; filter: drop-shadow(0 0 10px #39D0FF);}
.bn {font-size: 2.5rem; font-weight: 800; line-height: 1; color: #fff !important; text-shadow: 0 0 18px rgba(57,208,255,.8);}
.tg {color: #39D0FF !important; font-size: 1.05rem; margin-top: .25rem;}
.chip {display: inline-block; border: 1px solid rgba(57,208,255,.5); border-radius: 999px; padding: .3rem .95rem;
       margin-left: .5rem; font-size: .85rem; background: rgba(57,208,255,.08);}
.dot {display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #22F2A0; margin-right: .45rem;
      animation: pulse 1.8s infinite;}

.holo {position: relative; height: 250px; perspective: 700px;}
.holo .bone {position: absolute; left: 50%; top: 12%; width: 74px; height: 195px; margin-left: -37px;
             filter: drop-shadow(0 0 14px #39D0FF); animation: float 4s ease-in-out infinite;}
.holo .r {position: absolute; left: 50%; top: 50%; border-radius: 50%; border: 2px solid rgba(57,208,255,.8);
          box-shadow: 0 0 18px rgba(57,208,255,.6), inset 0 0 18px rgba(57,208,255,.3);}
.holo .core {position: absolute; left: 50%; top: 50%; width: 26px; height: 26px; margin: -13px; border-radius: 50%;
             background: radial-gradient(circle, #fff, #39D0FF 60%, transparent 72%); box-shadow: 0 0 30px 8px rgba(57,208,255,.8);
             animation: pulse2 2s ease-in-out infinite;}
.holo .r1 {width: 230px; height: 230px; margin: -115px; animation: s1 6s linear infinite;}
.holo .r2 {width: 170px; height: 170px; margin: -85px; border-style: dashed; animation: s2 9s linear infinite;}
.holo .r3 {width: 110px; height: 110px; margin: -55px; border-color: #22F2A0; animation: s1 4s linear infinite;}
.checks {list-style: none; padding: 0; margin: 0;}
.checks li {display: flex; align-items: center; gap: .7rem; padding: .42rem 0; font-size: .95rem;
            animation: rise .5s ease-out both; animation-delay: calc(var(--i) * .3s);}
.ic {width: 22px; height: 22px; border-radius: 6px; text-align: center; line-height: 21px; font-weight: 800;
     font-size: .85rem; border: 2px solid #3A5578; color: #3A5578 !important;}
.ic.done {border-color: #22F2A0; color: #22F2A0 !important; background: rgba(34,242,160,.12);}
.ic.skip {border-color: #FFC24B; color: #FFC24B !important; background: rgba(255,194,75,.12);}
.ic.stop {border-color: #FF4D6A; color: #FF4D6A !important; background: rgba(255,77,106,.12);}

.xwrap {position: relative; overflow: hidden; border-radius: 12px; background: #000;
        box-shadow: inset 0 0 0 1px rgba(57,208,255,.4);}
.xray {width: 100%; display: block;}
.xwrap.scan::after {content: ""; position: absolute; left: 0; right: 0; height: 22%; top: -22%;
        background: linear-gradient(180deg, transparent, rgba(57,208,255,.55));
        border-bottom: 2px solid #7DFFF0; animation: sweep 2.2s ease-in-out 2 both;}
.cmp .cam {position: absolute; inset: 0; height: 100%; animation: wipe 1.6s ease-out .3s both; transition: opacity .4s;}
.cmp:hover .cam {opacity: 0;}

.rhead {display: flex; justify-content: space-between; align-items: center; margin-bottom: .8rem; gap: .5rem; flex-wrap: wrap;}
.rhead h3 {margin: 0;}
.cchip {border: 1px solid #22F2A0; border-radius: 999px; padding: .25rem .9rem; font-weight: 700;
        background: rgba(34,242,160,.12); color: #22F2A0 !important;}
.banner {border: 2px solid var(--c); border-radius: 14px; padding: .8rem 1.1rem; margin-bottom: 1rem;
         background: linear-gradient(90deg, var(--g), transparent); animation: glow 2.4s ease-in-out infinite;}
.banner .k {font-size: .8rem; color: #9FC2E6 !important;}
.banner .v {font-size: 1.9rem; font-weight: 800; color: var(--c) !important; line-height: 1.1;}
.banner .s {font-size: .95rem; margin-top: .25rem;}
.mid {display: flex; align-items: center; gap: 1.2rem; flex-wrap: wrap;}
.gauge {width: 130px; height: 130px; filter: drop-shadow(0 0 8px rgba(57,208,255,.5));}
.ring {animation: fill 1.4s cubic-bezier(.2,.8,.2,1) both;}
.bars {flex: 1; min-width: 200px;}
.bar {display: flex; align-items: center; gap: .6rem; margin: .5rem 0; font-size: .9rem;}
.bar .n {width: 78px; font-weight: 600;}
.bar .t {flex: 1; height: 10px; background: rgba(255,255,255,.08); border-radius: 6px; overflow: hidden;}
.bar .f {height: 100%; border-radius: 6px; box-shadow: 0 0 10px currentColor; animation: grow 1.2s cubic-bezier(.2,.8,.2,1) .4s both;}
.bar .p {width: 56px; text-align: right; font-variant-numeric: tabular-nums;}
.ins {margin-top: .8rem; border-top: 1px solid rgba(57,208,255,.25); padding-top: .7rem;}
.ins div {padding: .15rem 0; font-size: .93rem;}
.ins b {margin-right: .5rem;}
.alert {background: rgba(255,194,75,.12); border-left: 4px solid #FFC24B; border-radius: 10px;
        padding: .6rem 1rem; font-weight: 600; margin-top: .8rem;}
.alert.err {background: rgba(255,77,106,.12); border-left-color: #FF4D6A;}

.legend {height: 12px; border-radius: 6px; margin: .8rem 0 .3rem 0;
         background: linear-gradient(90deg, #1B2BD6, #00C2FF, #2BFF7A, #FFE600, #FF2D2D);}
.lg {display: flex; justify-content: space-between;}
.grid2 {display: grid; grid-template-columns: 1.3fr 1fr; gap: 1.2rem; align-items: center;}
@media (max-width: 800px) {.grid2 {grid-template-columns: 1fr;}}

.empty {text-align: center; padding: 2.4rem 1rem;}
.orb {position: relative; width: 64px; height: 64px; margin: 0 auto 1rem auto; font-size: 2rem; line-height: 64px;
      border-radius: 50%; background: rgba(57,208,255,.12);}
.orb::after {content: ""; position: absolute; inset: 0; border-radius: 50%; border: 2px solid #39D0FF;
             animation: ring 2s ease-out infinite;}
.up h2 {margin: 0; font-size: 1.6rem; color: #fff !important;}
.mission {display: flex; align-items: center; gap: 1.2rem; flex-wrap: wrap;}
.mission svg {width: 220px; height: 50px;}
.mission path {fill: none; stroke: #39D0FF; stroke-width: 2.5; stroke-dasharray: 600; stroke-dashoffset: 600;
               animation: ecg 3s linear infinite; filter: drop-shadow(0 0 5px #39D0FF);}
.tiles {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-top: 1rem;}
@media (max-width: 800px) {.tiles {grid-template-columns: 1fr;}}
.tile {text-align: center; padding: 1rem .6rem;}
.tile .n {font-size: 2rem; font-weight: 800; color: #39D0FF !important; text-shadow: 0 0 14px rgba(57,208,255,.7);}
.disclaimer {text-align: center; margin-top: 1rem; font-size: .85rem; color: #7FA3C7 !important;}

[data-testid="stFileUploaderDropzone"] {background: rgba(8,28,64,.7); border: 2px dashed #39D0FF; border-radius: 18px;
        box-shadow: 0 0 22px rgba(57,208,255,.2);}
[data-testid="stFileUploaderDropzone"] * {color: #BFE6FF !important;}
[data-testid="stFileUploaderDropzone"] button {background: transparent; border: 1px solid #39D0FF; border-radius: 999px;}
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] * {background: transparent !important; color: #BFE6FF !important;}
.stButton > button[kind="primary"] {background: linear-gradient(90deg, #0A63FF, #19D3FF); border: 0; border-radius: 999px;
        padding: .65rem 2.4rem; font-weight: 800; box-shadow: 0 0 22px rgba(25,211,255,.55); transition: all .25s;}
.stButton > button[kind="primary"] * {color: #fff !important;}
.stButton > button[kind="primary"]:hover {transform: translateY(-2px); box-shadow: 0 0 34px rgba(25,211,255,.9);}
[data-testid="stExpander"] {background: rgba(8,24,52,.7); border: 1px solid rgba(57,208,255,.35); border-radius: 14px;}
[data-testid="stExpander"] * {color: #DCEBFF;}
[data-testid="stExpander"] pre, [data-testid="stText"] {background: #061226 !important; color: #BFE6FF !important;}
[data-testid="stDownloadButton"] button {background: transparent; border: 1px solid #39D0FF; border-radius: 999px;}
[data-testid="stDownloadButton"] button * {color: #39D0FF !important;}
[data-testid="stSpinner"] * {color: #BFE6FF !important;}

@media (prefers-reduced-motion: reduce) {* {animation: none !important; transition: none !important;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

LOGO = (
    '<svg class="logo" viewBox="0 0 60 70" fill="none" stroke="#39D0FF" stroke-width="2.5">'
    '<path d="M30 3 L56 12 V34 C56 50 44 60 30 66 C16 60 4 50 4 34 V12 Z" fill="rgba(57,208,255,.1)"/>'
    '<path d="M30 20 V50 M23 20 H37 M23 50 H37" stroke-width="5" stroke-linecap="round"/></svg>'
)
BONE = (
    '<svg class="bone" viewBox="0 0 60 160" fill="rgba(57,208,255,.15)" stroke="#7DFFF0" stroke-width="2.5">'
    '<rect x="22" y="18" width="16" height="124" rx="8"/>'
    '<circle cx="17" cy="16" r="12"/><circle cx="43" cy="16" r="12"/>'
    '<circle cx="17" cy="144" r="12"/><circle cx="43" cy="144" r="12"/></svg>'
)


def esc(x):
    return html.escape(str(x))


def to_b64(img, max_side=900):
    """PIL image or numpy array -> base64 JPEG (works on any Streamlit version)."""
    if isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = (arr * 255 if arr.max() <= 1.0 else arr).astype("uint8")
        img = Image.fromarray(arr)
    img = img.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def src(img):
    return f"data:image/jpeg;base64,{to_b64(img)}"


def topbar():
    clf = "Trained model" if USING_REAL_MODEL else "Demo mock"
    cam = "Grad-CAM" if USING_REAL_GRADCAM else "Grad-CAM (demo mock)"
    st.markdown(
        f'<div class="top"><div class="brand">{LOGO}<div><div class="bn">BoneGuard AI</div>'
        '<div class="tg">Explainable AI for bone X-ray triage</div></div></div>'
        f'<div><span class="chip"><i class="dot"></i>Classifier: {clf}</span>'
        f'<span class="chip"><i class="dot"></i>{cam}</span></div></div>',
        unsafe_allow_html=True,
    )


def pipeline_states(o):
    if o is None:
        return ["", "", "", "", ""]
    if o["status"] == "rejected":
        return ["stop", "", "", "", ""]
    if o["status"] == "error":
        return ["done", "stop", "", "", ""]
    has_cam = o.get("gradcam_image") is not None
    return ["done", "done", "done", "done" if has_cam else "skip", "done"]


def left_panel(o):
    names = ["Image validation", "Deep learning model", "Confidence review",
             "Grad-CAM visualization", "Smart report generation"]
    mark = {"done": "✓", "skip": "–", "stop": "✕", "": ""}
    items = "".join(
        f'<li style="--i:{i}"><span class="ic {s}">{mark[s]}</span>{n}</li>'
        for i, (n, s) in enumerate(zip(names, pipeline_states(o)))
    )
    st.markdown(
        f'<div class="neon"><div class="holo"><div class="core"></div><div class="r r1"></div>'
        '<div class="r r2"></div><div class="r r3"></div></div>'
        f'<h3>AI analysis</h3><ul class="checks">{items}</ul></div>',
        unsafe_allow_html=True,
    )


def gauge(conf, color):
    off = 326.7 * (1 - conf)
    return (
        '<svg class="gauge" viewBox="0 0 120 120">'
        '<circle cx="60" cy="60" r="52" fill="none" stroke="rgba(255,255,255,.1)" stroke-width="10"/>'
        f'<circle class="ring" cx="60" cy="60" r="52" fill="none" stroke="{color}" stroke-width="10" '
        f'stroke-linecap="round" stroke-dasharray="326.7" stroke-dashoffset="{off:.1f}" transform="rotate(-90 60 60)"/>'
        f'<text x="60" y="67" text-anchor="middle" font-size="21" font-weight="800" fill="#fff">{conf:.1%}</text></svg>'
    )


def result_panel(o):
    if o["status"] in ("rejected", "error"):
        title = "Image rejected" if o["status"] == "rejected" else "Analysis failed"
        return (
            f'<div class="neon"><div class="rhead"><h3>{title}</h3></div>'
            f'<div class="alert err">{esc(o["message"])}</div>'
            '<p class="muted">Upload a clear bone X-ray in JPG or PNG format and try again.</p></div>'
        )
    label = o["label"]
    color, rgb = SEV.get(label, ("#39D0FF", "57,208,255"))
    conf = float(o["confidence"])
    level = o.get("confidence_level") or "Moderate"
    review = bool(o.get("needs_human_review"))
    has_cam = o.get("gradcam_image") is not None
    bars = ""
    for name in ("Normal", "Benign", "Malignant"):
        v = (o.get("probabilities") or {}).get(name)
        if v is None:
            continue
        c = SEV[name][0]
        bars += (
            f'<div class="bar"><span class="n">{name}</span><div class="t">'
            f'<div class="f" style="width:{float(v) * 100:.1f}%;background:{c};color:{c}"></div></div>'
            f'<span class="p">{float(v):.1%}</span></div>'
        )
    ins = [
        ("#22F2A0", "✓", f"Top class: {label} ({conf:.1%})"),
        ("#22F2A0", "✓", f"Confidence level: {level}"),
        ("#FFC24B", "!", "Human review required") if review else ("#22F2A0", "✓", "Human review not required"),
        ("#22F2A0", "✓", "Grad-CAM heatmap generated") if has_cam else ("#FFC24B", "–", "Grad-CAM skipped"),
    ]
    ins_html = "".join(f'<div><b style="color:{c} !important">{m}</b>{esc(t)}</div>' for c, m, t in ins)
    return (
        f'<div class="neon"><div class="rhead"><h3>Analysis result</h3>'
        f'<span class="cchip">Confidence: {conf:.1%}</span></div>'
        f'<div class="banner" style="--c:{color};--g:rgba({rgb},.3)"><div class="k">Predicted class</div>'
        f'<div class="v">{esc(label)}</div><div class="s">{esc(o["message"])}</div></div>'
        f'<div class="mid">{gauge(conf, color)}<div class="bars">{bars}</div></div>'
        f'<div class="ins">{ins_html}</div></div>'
    )


def cam_panel(orig, cam):
    return (
        '<div class="neon"><h3>Where the model looked (Grad-CAM)</h3><div class="grid2">'
        f'<div class="xwrap cmp"><img class="xray" src="{src(orig)}"/>'
        f'<img class="xray cam" src="{src(cam)}"/></div>'
        '<div><p>Warm colors mark the regions that influenced the prediction most. '
        "Hover or tap the image to see the original.</p>"
        '<div class="legend"></div><div class="lg muted"><span>Less influence</span><span>More influence</span></div>'
        '<p class="muted">This explains the model. It does not outline a lesion.</p></div></div></div>'
    )


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
topbar()

col_l, col_c, col_r = st.columns([1, 1.25, 1.5], gap="large")

with col_c:
    st.markdown(
        '<div class="up"><h2>Upload your X-ray</h2>'
        '<p class="muted">JPG or PNG. The agent validates it before analysis.</p></div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader("X-ray image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    image = None
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        key = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.get("file_key") != key:
            st.session_state["file_key"] = key
            st.session_state.pop("outcome", None)
        if st.button("Analyze X-ray", type="primary"):
            with st.spinner("The agent is working..."):
                st.session_state["outcome"] = run_agent(image)
    else:
        st.session_state.pop("outcome", None)
        st.session_state.pop("file_key", None)

    outcome = st.session_state.get("outcome")

    if image is not None:
        scan = " scan" if outcome is not None else ""
        st.markdown(
            f'<div class="neon"><h3>Uploaded X-ray</h3><div class="xwrap{scan}">'
            f'<img class="xray" src="{src(image)}"/></div></div>',
            unsafe_allow_html=True,
        )

with col_l:
    left_panel(outcome)

with col_r:
    if outcome is None:
        st.markdown(
            '<div class="neon empty"><div class="orb">🔬</div><h3>Awaiting analysis</h3>'
            '<p class="muted">Upload an X-ray and press Analyze X-ray. '
            "The result, confidence and explanation appear here.</p></div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(result_panel(outcome), unsafe_allow_html=True)

if outcome is not None and image is not None and outcome["status"] not in ("rejected", "error"):
    cam = outcome.get("gradcam_image")
    if cam is not None:
        st.markdown(cam_panel(image, cam), unsafe_allow_html=True)
    else:
        why = (
            "Skipped because confidence was low and the case goes to a radiologist."
            if outcome.get("needs_human_review")
            else "Skipped because the image is Normal with high confidence."
        )
        st.markdown(f'<div class="neon"><h3>Grad-CAM</h3><p class="muted">{why}</p></div>', unsafe_allow_html=True)

if outcome is not None:
    with st.expander("Agent decision trace"):
        for step in outcome["trace"]:
            st.write("•", step)
    report = generate_report(outcome)
    with st.expander("Full report"):
        st.text(report)
    st.download_button("Download report (.txt)", data=report, file_name="boneguard_report.txt")

st.markdown(
    '<div class="neon mission"><svg viewBox="0 0 300 60"><path pathLength="600" '
    'd="M0 30 H40 L50 30 L58 8 L68 52 L76 30 H120 L130 30 L138 14 L146 44 L152 30 H190 L200 30 '
    'L208 8 L218 52 L226 30 H300"/></svg><div><h3>Our approach</h3>'
    '<p style="margin:0">Decision support for early screening. When the model is not sure, '
    "the agent asks for a radiologist instead of guessing.</p></div></div>"
    '<div class="tiles">'
    '<div class="neon tile"><div class="n">3</div>Classes: Normal, Benign, Malignant</div>'
    '<div class="neon tile"><div class="n">5</div>Agent steps, all logged in the trace</div>'
    '<div class="neon tile"><div class="n">Grad-CAM</div>Visual explanation of where the model looked</div></div>'
    '<div class="disclaimer">BoneGuard AI is a decision-support tool, not a diagnosis. '
    "A qualified radiologist must confirm all findings.</div>",
    unsafe_allow_html=True,
)
