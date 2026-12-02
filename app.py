"""SignGuard - Streamlit website.   Run:  streamlit run app.py

Every number shown here is computed from real images (uploaded or from your CEDAR folders).
Experiment pages only display files that experiments/*.py wrote to results/.
"""
import json
import zipfile
from io import BytesIO

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src import similarity as sim
from src.data_loader import build_index, load_gray, to_gray
from src.enhancement import process_from_config, process_signature, stroke_preservation
from src.feature_extraction import extract_all
from src.verification import decide, reference_spread

st.set_page_config(page_title="SignGuard", page_icon="✍️", layout="wide")

NAVY, PURPLE = "#1e2a78", "#5b3df5"
st.markdown(f"""
<style>
h1, h2, h3 {{ color: {NAVY}; }}
[data-testid="stSidebar"] {{ background: #f3f2fc; border-right: 1px solid #dcd9f5; }}
.sg-hero {{ background: linear-gradient(120deg, {NAVY}, {PURPLE}); color: white; padding: 2rem 2.2rem;
           border-radius: 14px; margin-bottom: 1.2rem; }}
.sg-hero h1 {{ color: white; margin: 0 0 .4rem 0; }}
.sg-hero p {{ margin: 0; max-width: 60rem; opacity: .95; }}
.sg-card {{ background: #f7f6fd; border: 1px solid #e2dff7; border-radius: 12px; padding: 1rem 1.2rem; height: 100%; }}
.sg-ok {{ background:#e8f6ee; border-left:6px solid #1e8e4e; padding:1rem 1.2rem; border-radius:8px; font-size:1.3rem; font-weight:600; color:#14532d; }}
.sg-bad {{ background:#fdecec; border-left:6px solid #c0392b; padding:1rem 1.2rem; border-radius:8px; font-size:1.3rem; font-weight:600; color:#7f1d1d; }}
.block-container {{ padding-top: 2rem; }}
.sg-card {{ transition: box-shadow .15s; }}
.sg-card:hover {{ box-shadow: 0 4px 14px rgba(91,61,245,.15); }}
.sg-card b {{ color: {NAVY}; font-size: 1.05rem; }}
div[data-testid="stMetric"] {{ background:#f7f6fd; border:1px solid #e2dff7; border-radius:12px; padding:.7rem 1rem; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
.sg-flow {{ display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; margin:.4rem 0 1rem; }}
.sg-chip {{ background:#ece9fd; color:{NAVY}; border-radius:999px; padding:.35rem .9rem; font-weight:600; font-size:.9rem; }}
.sg-arrow {{ color:{PURPLE}; font-weight:700; }}
.sg-gauge {{ position:relative; height:78px; margin:1.8rem .5rem 1rem; }}
.sg-gauge-bar {{ position:absolute; top:28px; left:0; right:0; height:14px; border-radius:7px; }}
.sg-gauge-thr {{ position:absolute; top:20px; width:2px; height:30px; background:#1a1f4d; }}
.sg-gauge-thr span {{ position:absolute; top:34px; left:-48px; width:98px; text-align:center; font-size:.8rem; color:#1a1f4d; }}
.sg-gauge-pt {{ position:absolute; top:24px; width:16px; height:22px; border-radius:50%; transform:translateX(-50%); border:2px solid white; }}
.sg-gauge-pt span {{ position:absolute; top:-24px; left:50%; transform:translateX(-50%); white-space:nowrap; font-weight:700; font-size:.85rem; }}
.sg-gauge-lbl {{ position:absolute; top:-2px; font-size:.75rem; color:#667; }}
</style>""", unsafe_allow_html=True)

# ---- Home page design (plain string, single braces) ----
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

.sg-hero2 { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:1.5rem;
            background:#141b4d; color:#fff; padding:2.6rem 2.6rem 2.2rem; border-radius:6px 28px 6px 28px;
            margin-bottom:1.6rem; }
.sg-hero2-text { flex:1 1 340px; max-width:34rem; }
.sg-hero2 h1 { font-family:'Fraunces',Georgia,serif; font-weight:700; font-size:3.4rem; line-height:1.05;
               color:#fff; margin:0 0 1rem 0; letter-spacing:.3px; }
.sg-lead { font-size:1.08rem; line-height:1.65; color:#e4e7ff; margin:0 0 .8rem 0; }
.sg-sub { font-size:.92rem; color:#9aa3e6; margin:0; }
.sg-ink { flex:0 1 380px; width:100%; max-width:380px; height:auto; }
.sg-ink path { fill:none; stroke-linecap:round; stroke-linejoin:round; }
.sg-ink-a { stroke:#f4f1ff; stroke-width:3.2; stroke-dasharray:900; stroke-dashoffset:900;
            animation:sg-draw 2.6s ease-out .3s forwards; }
.sg-ink-b { stroke:#ff8a6b; stroke-width:2.2; stroke-dasharray:420; stroke-dashoffset:420;
            animation:sg-draw 1.2s ease-out 2.6s forwards; }
.sg-ink-c { stroke:#7c86e8; stroke-width:1.2; stroke-dasharray:3 6; opacity:.7; }
@keyframes sg-draw { to { stroke-dashoffset:0; } }
@media (prefers-reduced-motion: reduce) {
  .sg-ink-a, .sg-ink-b { animation:none; stroke-dashoffset:0; }
}

.sg-h2 { font-family:'Fraunces',Georgia,serif; font-weight:600; font-size:1.55rem; color:#141b4d;
         margin:2.2rem 0 .5rem; }
.sg-p { color:#454b73; line-height:1.7; max-width:46rem; margin:0 0 1.1rem; }

.sg-note { border-left:4px solid #3b4cca; padding:.2rem 0 .2rem 1rem; margin:0 0 1.3rem; }
.sg-note b { display:block; color:#141b4d; font-size:1.08rem; margin-bottom:.25rem; }
.sg-note span { color:#4a5078; line-height:1.6; font-size:.95rem; }
.sg-note.n2 { border-left-color:#7c5cf0; }
.sg-note.n3 { border-left-color:#1e8e8e; }
.sg-note.n4 { border-left-color:#c8412b; }

.sg-track { display:flex; flex-wrap:wrap; gap:1.2rem 0; margin:1rem 0 .5rem; }
.sg-pt { flex:1 1 140px; position:relative; border-top:2px solid #c9ccef; padding:.9rem .8rem 0 0; }
.sg-pt::before { content:""; position:absolute; top:-7px; left:0; width:12px; height:12px; border-radius:50%;
                 background:#3b4cca; }
.sg-pt.end::before { background:#c8412b; }
.sg-pt b { display:block; color:#141b4d; font-size:.98rem; }
.sg-pt span { color:#5a608a; font-size:.85rem; line-height:1.45; }
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------- helpers
def mask_img(mask):
    return np.where(mask, 0, 255).astype(np.uint8)          # ink black on white


def png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def show(img, caption):
    st.image(img, caption=caption, use_container_width=True, clamp=True)


@st.cache_data(show_spinner=False)
def dataset_index():
    try:
        df, skipped = build_index()
        return df, None
    except Exception as exc:
        return None, str(exc)


def read_upload(uploaded):
    """Uploaded file -> grayscale array, or shows a friendly error and returns None."""
    try:
        return to_gray(load_gray(uploaded.getvalue()))
    except Exception as exc:
        st.error(f"Invalid image '{uploaded.name}': {exc}")
        return None


def load_calibration():
    p = config.CACHE_DIR / "calibration.joblib"
    return joblib.load(p) if p.exists() else None



def gauge_html(score, thr, genuine):
    """Visual: green zone = accepted (score <= threshold), red zone = rejected. Pure display, no logic."""
    top = max(thr * 2.0, score * 1.15)
    pos = lambda v: min(max(v / top * 100.0, 0.0), 100.0)
    tp, sp = pos(thr), pos(score)
    color = "#1e8e4e" if genuine else "#c0392b"
    return (f'<div class="sg-gauge">'
            f'<div class="sg-gauge-bar" style="background:linear-gradient(90deg,#bfe6cf {tp:.1f}%,#f6c7c3 {tp:.1f}%);"></div>'
            f'<div class="sg-gauge-lbl" style="left:0">genuine zone</div>'
            f'<div class="sg-gauge-lbl" style="right:0">mismatch zone</div>'
            f'<div class="sg-gauge-thr" style="left:{tp:.1f}%"><span>threshold {thr:.3f}</span></div>'
            f'<div class="sg-gauge-pt" style="left:{sp:.1f}%;background:{color}">'
            f'<span style="color:{color}">score {score:.3f}</span></div></div>')


# ------------------------------------------------------------- pages
def page_home():
    hero = (
        '<div class="sg-hero2">'
        '<div class="sg-hero2-text">'
        '<h1>SignGuard</h1>'
        '<p class="sg-lead">Check a signature against a signer\'s genuine samples. SignGuard cleans up a poor scan, '
        'keeps the pen strokes intact, and reports a likely match or a possible mismatch.</p>'
        '<p class="sg-sub">Classical image processing only. No deep learning.</p>'
        '</div>'
        '<svg class="sg-ink" viewBox="0 0 380 150" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<path class="sg-ink-c" d="M14 118 C 130 108, 250 118, 366 102"/>'
        '<path class="sg-ink-a" d="M18 92 C 44 18, 84 16, 72 66 C 62 108, 30 120, 92 80 '
        'C 132 54, 150 24, 168 56 C 184 86, 176 108, 204 76 C 228 48, 240 38, 250 62 '
        'C 262 92, 276 100, 300 64 C 318 38, 340 40, 358 58"/>'
        '<path class="sg-ink-b" d="M40 128 C 120 116, 240 130, 340 112"/>'
        '</svg>'
        '</div>'
    )
    st.markdown(hero, unsafe_allow_html=True)

    df, err = dataset_index()
    if err:
        st.warning(f"Dataset not found yet. Put CEDAR images in `{config.GENUINE_DIR}` and `{config.FORGED_DIR}`.")
    else:
        m = st.columns(4)
        m[0].metric("Signature scans", len(df))
        m[1].metric("Signers", df["signer"].nunique())
        m[2].metric("Genuine", int((df["label"] == "genuine").sum()))
        m[3].metric("Forged", int((df["label"] == "forged").sum()))

    st.markdown('<div class="sg-h2">From a rough scan to a decision</div>', unsafe_allow_html=True)
    st.markdown('<p class="sg-p">A scanned signature is dark ink on a lighter background. SignGuard removes noise '
                'and paper texture, extracts the pen strokes, turns them into numbers, and measures how close '
                'those numbers are to the signer\'s known genuine signatures.</p>', unsafe_allow_html=True)

    notes = [
        ("n1", "Enhance", "Median filtering, background removal, thresholding and morphology clean the scan "
                          "without thinning or breaking the pen strokes."),
        ("n2", "Analyse", "SSIM, skeleton overlap, stroke length, endpoints and junctions show whether the strokes "
                          "survived enhancement."),
        ("n3", "Extract", "Shape, HOG, texture (LBP and GLCM) and stroke features become one vector per signature."),
        ("n4", "Verify", "Euclidean, cosine and SSIM distances to several genuine references are compared "
                         "with a threshold chosen on validation signers."),
    ]
    left, right = st.columns(2)
    for i, (cls, title, text) in enumerate(notes):
        target = left if i % 2 == 0 else right
        target.markdown(f'<div class="sg-note {cls}"><b>{title}</b><span>{text}</span></div>',
                        unsafe_allow_html=True)

    st.markdown('<div class="sg-h2">How a check runs</div>', unsafe_allow_html=True)
    steps_ = [("Input scan", "Upload a file or pick one from the dataset."),
              ("Enhance", "Denoise, remove background, threshold."),
              ("Normalize", "Crop, centre and resize the strokes."),
              ("Extract features", "Shape, HOG, texture and stroke."),
              ("Compare", "Distance to each genuine reference."),
              ("Decision", "Likely genuine match or possible mismatch.")]
    track = '<div class="sg-track">' + "".join(
        f'<div class="sg-pt{" end" if i == len(steps_) - 1 else ""}"><b>{t}</b><span>{d}</span></div>'
        for i, (t, d) in enumerate(steps_)) + '</div>'
    st.markdown(track, unsafe_allow_html=True)

    st.markdown('<div class="sg-h2">Project status</div>', unsafe_allow_html=True)
    if (config.TABLES_DIR / "feature_comparison.csv").exists():
        st.success("Experiment results are ready. Open 'Experiment Results' in the sidebar.")
    else:
        st.info("Experiment results are not generated yet. Run `python -m experiments.compare_enhancement` and "
                "`python -m experiments.compare_features`.")
    st.caption("Use the sidebar to open the other pages.")


def page_enhancement():
    st.title("Signature Enhancement")
    src_mode = st.radio("Image source", ["Upload an image", "Pick from dataset"], horizontal=True)
    gray, name = None, ""
    if src_mode == "Upload an image":
        up = st.file_uploader("Signature image (PNG, JPG, BMP, TIF)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        if up is not None:
            gray, name = read_upload(up), up.name
    else:
        df, err = dataset_index()
        if err:
            st.error(err)
        else:
            lab = st.selectbox("Folder", ["genuine", "forged"])
            sub = df[df["label"] == lab]
            fn = st.selectbox("File", sub["filename"].tolist())
            row = sub[sub["filename"] == fn].iloc[0]
            gray, name = to_gray(load_gray(row["path"])), fn
    if gray is None:
        st.info("Upload a signature image (or pick one from the dataset) to begin.")
        return
    method = st.radio("Thresholding method", ["otsu", "adaptive"], horizontal=True,
                      help="Otsu = one global threshold. Adaptive = local threshold for uneven lighting.")
    try:
        steps = process_signature(gray, enhance=True, method=method)
        pres = stroke_preservation(gray, method)
    except Exception as exc:
        st.error(f"Could not process this image: {exc}")
        return
    noise = steps["noise"]
    st.caption(f"Estimated noise sigma = {noise['sigma']:.2f} ({noise['level']}). Image size {gray.shape[1]}x{gray.shape[0]}.")

    k_ = pres["table"]
    mc = st.columns(3)
    mc[0].metric("SSIM (original vs enhanced)", k_["SSIM (original vs enhanced mask)"])
    mc[1].metric("Original strokes kept", f'{k_["Skeleton overlap: original kept in enhanced (%)"]}%')
    mc[2].metric("Noise level", noise["level"])

    panels = [("1. Grayscale", steps["grayscale"]), ("2. Denoised (median)", steps["denoised"]),
              ("3. Background removed", steps["background_removed"]), ("4. Thresholded", mask_img(steps["thresholded"])),
              ("5. Cleaned (morphology)", mask_img(steps["cleaned"])), ("6. Normalized", mask_img(steps["normalized_mask"])),
              ("7. Skeleton", mask_img(steps["skeleton"]))]
    for start in range(0, len(panels), 4):
        cols = st.columns(4)
        for col, (cap, img) in zip(cols, panels[start:start + 4]):
            with col:
                show(img, cap)

    st.subheader("Before / after")
    a, b = st.columns(2)
    with a:
        show(mask_img(pres["orig_mask"]), "Before: plain Otsu on the raw image")
    with b:
        show(mask_img(pres["enh_mask"]), "After: enhanced mask")

    st.subheader("Stroke preservation")
    t = pd.DataFrame({"Measure": list(pres["table"].keys()), "Value": list(pres["table"].values())})
    st.dataframe(t, use_container_width=True, hide_index=True)
    overlay = np.full(pres["orig_skel"].shape + (3,), 255, np.uint8)
    d = cv2.dilate(pres["enh_skel"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    overlay[pres["orig_skel"]] = (0, 0, 220)          # RGB red = original skeleton
    overlay[d & pres["orig_skel"]] = (0, 150, 0)      # green = also present in enhanced skeleton
    show(overlay, "Skeleton overlap (green = kept, red = original-only)")
    st.caption("SSIM near 1 and skeleton overlap near 100% mean the enhancement kept the stroke structure.")

    st.subheader("Download processed images")
    files = {"grayscale": steps["grayscale"], "denoised": steps["denoised"],
             "background_removed": steps["background_removed"], "thresholded": mask_img(steps["thresholded"]),
             "cleaned": mask_img(steps["cleaned"]), "normalized": mask_img(steps["normalized_mask"]),
             "skeleton": mask_img(steps["skeleton"])}
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k, v in files.items():
            z.writestr(f"{k}.png", png_bytes(v))
    c1, c2 = st.columns(2)
    c1.download_button("Download all steps (ZIP)", buf.getvalue(), f"{name or 'signature'}_steps.zip", "application/zip")
    pick = c2.selectbox("Single image", list(files))
    c2.download_button(f"Download {pick}.png", png_bytes(files[pick]), f"{pick}.png", "image/png")


def _process_ref_or_query(gray, pipeline):
    steps = process_from_config(gray, pipeline)
    return steps, extract_all(steps)


def page_verification():
    st.title("Signature Verification")
    cal = load_calibration()
    if cal is None:
        st.warning("The verification model is not calibrated yet. Run `python -m experiments.compare_features` "
                   "once (it picks the threshold from validation signers only), then reload this page.")
        return
    df, err = dataset_index()
    ref_items, q_item = [], None

    st.subheader("1. Reference signatures (genuine, same signer)")
    mode = st.radio("Reference source", ["From dataset (choose signer)", "Upload genuine references"], horizontal=True)
    if mode.startswith("From"):
        if err:
            st.error(err)
            return
        signer = st.selectbox("Signer ID", sorted(df["signer"].unique().tolist()))
        gen = df[(df["signer"] == signer) & (df["label"] == "genuine")].sort_values("sample")
        default = gen["filename"].tolist()[:config.N_REFERENCES]
        chosen = st.multiselect("Genuine reference files (genuine files of the selected signer only)",
                                gen["filename"].tolist(), default=default)
        for fn in chosen:
            p = gen[gen["filename"] == fn].iloc[0]["path"]
            ref_items.append((fn, to_gray(load_gray(p))))
    else:
        ups = st.file_uploader("Upload 2 or more genuine signatures of the SAME person", accept_multiple_files=True,
                               type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        for u in ups or []:
            g = read_upload(u)
            if g is not None:
                ref_items.append((u.name, g))
    st.caption("The threshold was calibrated with 5 references per signer; 5 or more is recommended.")

    st.subheader("2. Query signature")
    qmode = st.radio("Query source", ["Upload", "Pick from dataset"], horizontal=True)
    truth = None
    if qmode == "Upload":
        qu = st.file_uploader("Query signature", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="q")
        if qu is not None:
            g = read_upload(qu)
            if g is not None:
                q_item = (qu.name, g)
    else:
        if err:
            st.error(err)
            return
        pool = df.copy()
        chosen_names = {n for n, _ in ref_items}
        pool = pool[~pool["filename"].isin(chosen_names)]
        if mode.startswith("From"):
            pool = pool[pool["signer"] == signer]
        fn = st.selectbox("Query file (not one of the references)", pool["filename"].tolist())
        row = pool[pool["filename"] == fn].iloc[0]
        q_item, truth = (fn, to_gray(load_gray(row["path"]))), row["label"]

    if not st.button("Verify signature", type="primary"):
        return
    if len(ref_items) < 2:
        st.error("Select or upload at least 2 genuine reference signatures.")
        return
    if q_item is None:
        st.error("Provide a query signature.")
        return

    try:
        refs = [(n, *_process_ref_or_query(g, cal["pipeline"])) for n, g in ref_items]
        qn, qsteps, qfeat = (q_item[0], *_process_ref_or_query(q_item[1], cal["pipeline"]))
    except Exception as exc:
        st.error(f"Processing failed: {exc}")
        return

    names, scaler = cal["names"], cal["scaler"]
    R = scaler.transform({b: np.vstack([r[2][b] for r in refs]) for b in names}, names)
    Q = scaler.transform({b: qfeat[b][None] for b in names}, names)
    D = sim.vector_distance_matrix(Q, R, "euclidean")[0]
    spread = reference_spread(sim.vector_distance_matrix(R, R, "euclidean"))
    dec = decide(D, spread, cal["threshold"])
    cos = sim.vector_distance_matrix(Q, R, "cosine")[0]
    qs = sim.prepare_for_ssim(qsteps["normalized_mask"])
    ssims = [sim.ssim_similarity(qs, sim.prepare_for_ssim(r[1]["normalized_mask"])) for r in refs]

    margin = (dec.aggregated - dec.threshold) / dec.threshold * 100
    st.markdown(f'<div class="{"sg-ok" if dec.genuine else "sg-bad"}">{"&#10004; " if dec.genuine else "&#10006; "}{dec.label}</div>',
                unsafe_allow_html=True)
    st.markdown(gauge_html(dec.aggregated, dec.threshold, dec.genuine), unsafe_allow_html=True)
    if abs(margin) < 5:   # display hint only, not part of the decision rule
        st.warning(f"Close call: the score is only {abs(margin):.1f}% {'below' if dec.genuine else 'above'} the threshold, "
                   "so this single result is not very reliable.")
    m = st.columns(3)
    m[0].metric("Score (mean distance / reference spread)", f"{dec.aggregated:.3f}")
    m[1].metric("Threshold (chosen on validation signers)", f"{dec.threshold:.3f}")
    m[2].metric("Best matching reference", refs[dec.best_ref][0])
    if truth:
        st.caption(f"Ground truth of the dataset file: {truth}. (Single results can be wrong, see FAR/FRR on the Experiment page.)")

    tab_a, tab_b = st.tabs(["Signatures compared", "Distance details"])
    with tab_a:
        cols = st.columns(len(refs) + 1)
        with cols[0]:
            show(mask_img(qsteps["normalized_mask"]), f"QUERY: {qn}")
        for i, (col, r) in enumerate(zip(cols[1:], refs)):
            with col:
                show(mask_img(r[1]["normalized_mask"]), f"Ref {i + 1}: {r[0]}" + ("  ★" if i == dec.best_ref else ""))
    with tab_b:
        tab = pd.DataFrame({"Reference": [r[0] for r in refs], "Euclidean distance (used)": np.round(D, 4),
                            "Cosine distance (info)": np.round(cos, 4), "SSIM similarity (info)": np.round(ssims, 4),
                            "Best match": ["★ best" if i == dec.best_ref else "" for i in range(len(refs))]})
        st.dataframe(tab, use_container_width=True, hide_index=True)
    st.info("This is a similarity-based prediction. It is NOT legal proof of identity or forgery.")
    st.caption(f"Decision rule: score <= threshold means 'Likely Genuine Match'. Features: {', '.join(names)}; "
               f"pipeline: {cal['pipeline']}; the cosine and SSIM columns are shown for comparison only.")


def _read_csv(name):
    p = config.TABLES_DIR / name
    return pd.read_csv(p) if p.exists() else None


def _fig(name, caption):
    p = config.FIGURES_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)


def page_results():
    st.title("Experiment Results")
    ft = _read_csv("feature_comparison.csv")
    if ft is None:
        st.warning("No experiment results yet. In the terminal run:\n\n"
                   "`python -m experiments.compare_enhancement` then `python -m experiments.compare_features`")
        return
    t_prot, t_feat, t_dist, t_enh, t_stroke = st.tabs(
        ["Protocol", "Features", "Distances", "Enhancement", "Stroke preservation"])
    with t_prot:
        rep = config.TABLES_DIR / "protocol_report.json"
        if rep.exists():
            d = json.loads(rep.read_text())
            st.write(f"Pipeline **{d.get('pipeline')}**, {d.get('n_references_per_signer')} genuine references per signer, "
                     f"validation and test use **different signers** (seed {d.get('seed')}). Thresholds come from validation only.")
            c = st.columns(4)
            c[0].metric("Validation signers", d["validation"]["signers"])
            c[1].metric("Test signers", d["test"]["signers"])
            c[2].metric("Test genuine queries", d["test"]["genuine_queries"])
            c[3].metric("Test forged queries", d["test"]["forged_queries"])
            st.dataframe(pd.DataFrame({"validation": d["validation"], "test": d["test"]}), use_container_width=True)
        else:
            st.info("protocol_report.json not found.")
        with st.expander("How are the metrics calculated?"):
            st.markdown("""
- **Accuracy** = (genuine accepted + forged rejected) / all test signatures.
- **FAR** (False Acceptance Rate) = forged accepted / all forged.
- **FRR** (False Rejection Rate) = genuine rejected / all genuine.
- **EER** = error rate where FAR = FRR (lower is better). Validation EER is used to pick the threshold; test numbers are reported separately.
- **ROC / AUC**: ROC plots true-positive vs false-positive rate for every threshold; AUC is the area under it (1.0 = perfect, 0.5 = random).
""")
    with t_feat:
        st.subheader("Feature comparison (test signers)")
        st.dataframe(ft, use_container_width=True, hide_index=True)
        _fig("feature_comparison_eer.png", "Test EER by feature set (lower is better)")
        _fig("roc_feature_sets.png", "FAR-FRR curves of the feature sets")
    with t_dist:
        st.subheader("Distance comparison")
        dc = _read_csv("distance_comparison.csv")
        if dc is not None:
            st.dataframe(dc, use_container_width=True, hide_index=True)
        _fig("roc_distance_comparison.png", "ROC curve: Euclidean vs Cosine vs SSIM")
        _fig("score_distribution.png", "Genuine vs forged score distribution")
    with t_enh:
        st.subheader("Enhancement comparison")
        ec = _read_csv("enhancement_comparison.csv")
        if ec is not None:
            st.dataframe(ec, use_container_width=True, hide_index=True)
        _fig("enhancement_comparison.png", "Original vs enhanced (Otsu) vs enhanced (adaptive)")
    with t_stroke:
        sp = _read_csv("stroke_preservation_summary.csv")
        if sp is not None:
            st.subheader("Stroke preservation (mean over sample images)")
            st.dataframe(sp, use_container_width=True, hide_index=True)
        else:
            st.info("stroke_preservation_summary.csv not found.")


def page_about():
    st.title("About SignGuard")
    st.markdown("""
**Objectives:** enhance poor signature scans, preserve strokes, extract features, compare a query with genuine references
and report a similarity-based decision, all with classical Digital Image Processing.

**DIP techniques:** grayscale conversion, resizing, noise estimation, median and Gaussian filtering, CLAHE contrast enhancement,
background removal (morphological closing + division), global Otsu and adaptive thresholding, morphological opening/closing,
connected-component clean-up, bounding-box cropping, centroid alignment, skeletonization, contour/Hu moments, HOG, LBP, GLCM,
SSIM, Euclidean and cosine distance.

**Technologies:** Python 3, OpenCV, NumPy, Pillow, scikit-image, SciPy, scikit-learn (metrics), Pandas, Matplotlib, Streamlit.

**Limitations:** results depend on the dataset and threshold; skilled forgeries are hard. This tool gives a similarity score, not legal proof.

**Future improvements:** SVM / KNN on the existing feature blocks, writer-dependent models, better alignment (elastic matching),
more datasets, and an API for batch verification.
""")


PAGES = {"Home": page_home, "Signature Enhancement": page_enhancement, "Signature Verification": page_verification,
         "Experiment Results": page_results, "About": page_about}

st.sidebar.markdown(f"<h2 style='color:{NAVY};margin-bottom:0'>✍️ SignGuard</h2>", unsafe_allow_html=True)
st.sidebar.caption("Signature enhancement & verification")
choice = st.sidebar.radio("Navigate", list(PAGES), label_visibility="collapsed")
PAGES[choice]()