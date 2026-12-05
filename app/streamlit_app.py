"""Visual inspection app - local prototype.

    streamlit run app/streamlit_app.py

Three parts:
  Inspect               photos / a folder / a webcam snapshot -> OK or DEFECT + heatmap + report
  Compare methods       PaDiM vs PatchCore vs STFPM on the same product (the research question)
  Set up a new product  train a detector from a folder of GOOD images only (no labelling)

The app uses the saved runs in results/ and the SAME preprocessing and inference code as the
evaluation pipeline (fyp_ad.inference.Detector), so what you see here is what was evaluated.
"""
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib import cm
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fyp_ad.config import load_config  # noqa: E402
from fyp_ad.inference import Detector  # noqa: E402
from fyp_ad.product import IMAGE_EXT, list_images, safe_name, train_product  # noqa: E402

METHODS = {"padim": "PaDiM", "patchcore": "PatchCore", "stfpm": "STFPM"}
METHOD_NOTES = {
    "padim": "Fastest to set up (a few minutes on a laptop). Models each image position statistically.",
    "patchcore": "Usually the most accurate in published results. Compares patches to a memory of normal patches.",
    "stfpm": "Teacher-student network. Slowest to train on a CPU (can take an hour or more).",
}

st.set_page_config(page_title="Visual Defect Inspection", page_icon="🔍", layout="wide")

RESULTS = Path(os.environ.get("FYP_RESULTS_DIR", ROOT / "results"))
if not RESULTS.is_absolute():
    RESULTS = ROOT / RESULTS


# ------------------------------------------------------------------ helpers
def find_runs() -> pd.DataFrame:
    rows = []
    for mp in RESULTS.glob("*/*/*/model.pt"):
        product, method, run = mp.parts[-4], mp.parts[-3], mp.parts[-2]
        met = {}
        if (mp.parent / "metrics.json").exists():
            met = json.loads((mp.parent / "metrics.json").read_text(encoding="utf-8"))
        rows.append({"product": product, "method": method, "run": run, "path": str(mp), **{
            k: v for k, v in met.items() if not isinstance(v, (dict, list))}})
    df = pd.DataFrame(rows)
    return df.sort_values("run") if len(df) else df


def latest_per_method(runs: pd.DataFrame, product: str) -> pd.DataFrame:
    sub = runs[runs["product"] == product]
    return sub.groupby("method", as_index=False).tail(1).set_index("method")


def best_method(latest: pd.DataFrame) -> str:
    if "image_auroc" in latest and latest["image_auroc"].notna().any():
        return latest["image_auroc"].astype(float).idxmax()
    return "padim" if "padim" in latest.index else latest.index[0]


@st.cache_resource(show_spinner="Loading model...")
def get_detector(path: str) -> Detector:
    return Detector(path)


def overlay(img: Image.Image, disp: np.ndarray, size: int, alpha: float) -> np.ndarray:
    base = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.float32) / 255
    heat = cm.jet(disp)[..., :3]
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def fmt(v, d=3):
    try:
        return "-" if v is None or np.isnan(float(v)) else f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "-"


def resolve_data_root(det: Detector) -> Path:
    r = Path(det.cfg["data"]["root"])
    return r if r.is_absolute() else ROOT / r


# ------------------------------------------------------------------ sidebar
runs = find_runs()

with st.sidebar:
    st.title("🔍 Visual Defect Inspection")
    st.caption("Trained on good images only - no defect labelling needed.")
    det = None
    if len(runs):
        products = sorted(runs["product"].unique(), key=lambda p: (not p.startswith("pcb"), p))
        product = st.selectbox("Product", products,
                               help="Each product has its own detector, trained on its good images.")
        latest = latest_per_method(runs, product)
        best = best_method(latest)
        options = list(latest.index)
        method = st.selectbox("Method", options, index=options.index(best),
                              format_func=lambda m: METHODS.get(m, m) + ("  (best)" if m == best else ""))
        row = latest.loc[method]
        det = get_detector(row["path"])
        st.caption(METHOD_NOTES.get(method, ""))
        st.divider()
        st.markdown(f"**Decision threshold:** `{det.threshold:.4f}`")
        st.caption("Set so that about 95% of known-good validation images pass.")
        if pd.notna(row.get("image_auroc", np.nan)):
            c1, c2 = st.columns(2)
            c1.metric("Defects caught", f"{100 * float(row['recall']):.0f}%",
                      help="Recall on the held-out test images at this threshold.")
            c2.metric("False alarms", f"{100 * float(row['false_alarm_rate']):.0f}%",
                      help="Share of good test images wrongly flagged.")
        alpha = st.slider("Heatmap strength", 0.0, 1.0, 0.45)
    else:
        st.info("No trained detectors yet. Use **Set up a new product**, or run "
                "`python scripts/run_experiment.py --model padim --category pcb1`.")
    st.divider()
    st.caption("Research prototype (NCI Final Year Project). Flags are suggestions for a human "
               "inspector, not final decisions. Scores are anomaly scores, not probabilities.")

tab_inspect, tab_compare, tab_setup = st.tabs(["🔍 Inspect", "📊 Compare methods", "➕ Set up a new product"])

# ------------------------------------------------------------------ INSPECT
with tab_inspect:
    if det is None:
        st.info("Set up a product first (third tab).")
    else:
        st.subheader(f"Inspect: {det.category} · {METHODS.get(det.model_name, det.model_name)}")
        source = st.radio("Image source", ["Upload photos", "Folder on this computer", "Webcam snapshot",
                                           "Example from the test set"], horizontal=True)
        items: list[tuple[str, Image.Image]] = []

        if source == "Upload photos":
            ups = st.file_uploader("Photos of the product", type=[e[1:] for e in IMAGE_EXT],
                                   accept_multiple_files=True)
            items = [(u.name, Image.open(u).convert("RGB")) for u in ups or []]
        elif source == "Folder on this computer":
            folder = st.text_input("Folder path", placeholder="e.g. /Users/you/Desktop/todays_boards")
            if folder:
                try:
                    paths = list_images(folder)
                    st.caption(f"{len(paths)} images found" + (" - showing the first 200" if len(paths) > 200 else ""))
                    if st.button("Inspect folder", type="primary"):
                        st.session_state["folder_items"] = (folder, [str(p) for p in paths[:200]])
                except FileNotFoundError as e:
                    st.error(str(e))
            saved_folder, saved = st.session_state.get("folder_items", (None, []))
            if folder and saved_folder == folder:
                items = [(Path(p).name, Image.open(p).convert("RGB")) for p in saved]
        elif source == "Webcam snapshot":
            shot = st.camera_input("Point the camera at the product and take a photo")
            if shot:
                items = [("webcam.jpg", Image.open(shot).convert("RGB"))]
        else:
            scores_file = Path(row["path"]).parent / "scores.csv"
            if not scores_file.exists():
                st.warning("This run has no saved test set.")
            else:
                sc = pd.read_csv(scores_file)
                test = sc[sc["split"] == "test"]
                if test.empty:
                    st.warning("This run has no test images (no defect folder was given at set-up).")
                else:
                    kind = st.radio("Show", ["Defective", "Good"], horizontal=True)
                    pool = test[test["label"] == (1 if kind == "Defective" else 0)]
                    pick = st.selectbox("Test image", pool["image"].tolist(), format_func=lambda p: Path(p).name)
                    p = Path(pick) if Path(pick).is_absolute() else resolve_data_root(det) / pick
                    if p.exists():
                        items = [(f"{p.name} (truth: {kind.lower()})", Image.open(p).convert("RGB"))]
                    else:
                        st.error(f"Image not found: {p}. Is the dataset in data/VisA?")

        compare_all = False
        if len(latest) > 1:
            compare_all = st.toggle("Compare all methods on this image",
                                    help="Research view: every trained method's heatmap side by side.")

        if items and compare_all:
            dets = {m: get_detector(latest.loc[m, "path"]) for m in latest.index}
            if len(items) > 6:
                st.caption("Comparison view shows the first 6 images.")
            for name, img in items[:6]:
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    cols = st.columns(len(dets) + 1)
                    cols[0].image(np.asarray(img.resize((det.image_size, det.image_size))), caption="Input",
                                  width="stretch")
                    for col, (m, d) in zip(cols[1:], dets.items()):
                        p = d.predict_pil(img)
                        col.image(overlay(img, p.display_map, d.image_size, alpha), width="stretch",
                                  caption=f"{METHODS.get(m, m)}{' (best)' if m == best else ''}")
                        verdict = "DEFECT" if p.flagged else "OK"
                        (col.error if p.flagged else col.success)(
                            f"**{verdict}** · score {p.score:.3f} / threshold {d.threshold:.3f}")
            st.caption("Each method has its own score scale and threshold, so compare verdicts and heatmap "
                       "location, not raw scores.")

        if items and not compare_all:
            preds = []
            bar = st.progress(0.0, text="Inspecting...") if len(items) > 1 else None
            for i, (name, img) in enumerate(items):
                preds.append((name, img, det.predict_pil(img)))
                if bar:
                    bar.progress((i + 1) / len(items), text=f"Inspecting {i + 1}/{len(items)}")
            if bar:
                bar.empty()

            n_flag = sum(p.flagged for _, _, p in preds)
            c1, c2, c3 = st.columns(3)
            c1.metric("Inspected", len(preds))
            c2.metric("Flagged for inspection", n_flag)
            c3.metric("Passed", len(preds) - n_flag)

            report = pd.DataFrame([{"image": n, "verdict": "DEFECT - inspect" if p.flagged else "OK",
                                    "anomaly_score": round(p.score, 4), "threshold": round(det.threshold, 4),
                                    "score_vs_threshold": round(p.score / det.threshold, 2) if det.threshold else None,
                                    "product": det.category, "method": det.model_name}
                                   for n, _, p in preds])
            show = preds if len(preds) <= 12 else sorted(preds, key=lambda t: -t[2].score)[:12]
            if len(preds) > 12:
                st.caption("Showing the 12 highest-scoring images; the full list is in the report below.")
            for name, img, p in show:
                with st.container(border=True):
                    a, b, c = st.columns([2, 2, 1.3])
                    a.image(np.asarray(img.resize((det.image_size, det.image_size))), caption=name,
                            width="stretch")
                    b.image(overlay(img, p.display_map, det.image_size, alpha),
                            caption="Heatmap (red = at or above the threshold)", width="stretch")
                    if p.flagged:
                        c.error("**DEFECT**  \nflag for inspection")
                    else:
                        c.success("**OK**  \nwithin normal range")
                    c.metric("Anomaly score", f"{p.score:.3f}", f"{p.score - det.threshold:+.3f} vs threshold",
                             delta_color="inverse")

            st.dataframe(report, hide_index=True, width="stretch")
            st.download_button("Download inspection report (CSV)", report.to_csv(index=False).encode(),
                               file_name=f"inspection_{det.category}_{det.model_name}.csv", mime="text/csv")

# ------------------------------------------------------------------ COMPARE
with tab_compare:
    if not len(runs):
        st.info("No results yet.")
    else:
        st.subheader(f"How do the three methods compare on {product}?")
        lat = latest.copy()
        cols = {"image_auroc": "Image AUROC", "image_ap": "Avg precision", "recall": "Defects caught",
                "false_alarm_rate": "False alarms", "missed_defect_rate": "Missed defects",
                "pixel_auroc": "Pixel AUROC", "pixel_aupro_30": "AUPRO@30%", "fit_seconds": "Training time (s)",
                "ms_per_image_single": "ms per image", "peak_rss_mb_fit": "Peak memory (MB)"}
        table = pd.DataFrame({"Method": [METHODS.get(m, m) for m in lat.index]})
        for k, label in cols.items():
            if k in lat:
                table[label] = [fmt(v, 0 if k in ("fit_seconds", "peak_rss_mb_fit") else
                                    1 if k == "ms_per_image_single" else 3) for v in lat[k]]
        st.dataframe(table, hide_index=True, width="stretch")

        missing = [METHODS[m] for m in METHODS if m not in lat.index]
        if missing:
            st.caption("Not run yet on this product: " + ", ".join(missing))

        if "image_auroc" in lat and lat["image_auroc"].notna().any():
            st.success(f"**Best on {product} so far: {METHODS.get(best, best)}** "
                       f"(highest image AUROC, {fmt(lat.loc[best, 'image_auroc'])}).")
            chart = pd.DataFrame({
                "Image AUROC (higher is better)": lat["image_auroc"].astype(float),
                "False alarms (lower is better)": lat.get("false_alarm_rate", pd.Series(dtype=float)).astype(float),
                "Defects caught (higher is better)": lat.get("recall", pd.Series(dtype=float)).astype(float),
            }, index=[METHODS.get(m, m) for m in lat.index])
            st.bar_chart(chart, stack=False, height=320)

        with st.expander("What these numbers mean"):
            st.markdown(
                "- **Image AUROC**: how well scores separate good from defective images, regardless of threshold "
                "(1.0 = perfect, 0.5 = guessing).\n"
                "- **Defects caught / false alarms**: what happens at the chosen threshold, which is set on good "
                "validation images only so that about 5% of good images are flagged.\n"
                "- **Pixel AUROC / AUPRO**: how well the heatmap points at the actual defect (needs defect masks, "
                "so only for the VisA PCB runs).\n"
                "- Published averages over all 12 VisA categories (Wang et al., 2024): PatchCore 95.1 image AUROC, "
                "PaDiM 85.1. Use them as a sanity check, not a target.")

        fig_method = st.selectbox("Example results for", list(lat.index), index=list(lat.index).index(best),
                                  format_func=lambda m: METHODS.get(m, m), key="figm")
        fdir = Path(lat.loc[fig_method, "path"]).parent / "figures"
        figs = [("Score distribution", "score_hist.png"), ("ROC and precision-recall", "roc_pr.png"),
                ("Defects it caught", "detected_defects.png"), ("Defects it missed", "missed_defects.png"),
                ("False alarms", "false_alarms.png")]
        shown = [(t, fdir / f) for t, f in figs if (fdir / f).exists()]
        if not shown:
            st.caption("No figures for this run (runs set up in the app save scores only).")
        for t, f in shown:
            with st.expander(t, expanded=t == "Score distribution"):
                st.image(str(f), width="stretch")

        with st.expander("All runs (for the record)"):
            keep = [c for c in ["product", "method", "run", "image_auroc", "recall", "false_alarm_rate",
                                "pixel_aupro_30", "fit_seconds"] if c in runs]
            st.dataframe(runs[keep].iloc[::-1], hide_index=True, width="stretch")

# ------------------------------------------------------------------ SET UP
with tab_setup:
    st.subheader("Set up a detector for a new product")
    st.markdown("Point the app at a folder of photos of **good** products only. It learns what normal looks "
                "like, picks its own decision threshold, and saves the detector. No labelling needed. "
                "Photos should be taken the same way each time (same camera position and lighting).")
    with st.form("setup"):
        name = st.text_input("Product name", placeholder="e.g. controller_board_v2")
        normal_dir = st.text_input("Folder of GOOD images (at least 20; 100+ is better)",
                                   placeholder="/Users/you/Pictures/good_boards")
        defect_dir = st.text_input("Optional: folder of DEFECTIVE images, to measure how well it works",
                                   placeholder="leave empty if you have none")
        m = st.selectbox("Method", list(METHODS), format_func=lambda k: METHODS[k])
        st.caption(METHOD_NOTES[m])
        go = st.form_submit_button("Train detector", type="primary")

    if go:
        try:
            pname = safe_name(name)
            n_good = len(list_images(normal_dir))
            st.write(f"Found **{n_good}** good images" +
                     (f" and **{len(list_images(defect_dir))}** defect images." if defect_dir else "."))
            cfg = load_config(ROOT / "configs" / "default.yaml")
            cfg["output"]["results_dir"] = str(RESULTS)
            with st.status("Training... keep this tab open.", expanded=True) as status:
                run_dir = train_product(cfg, pname, normal_dir, m, defect_dir or None, progress=st.write)
                status.update(label="Detector saved", state="complete")
            met = json.loads((run_dir / "metrics.json").read_text())
            c1, c2, c3 = st.columns(3)
            c1.metric("Trained on", f"{met['n_train']} images")
            c2.metric("Training time", f"{met['fit_seconds']:.0f} s")
            c3.metric("Threshold", f"{met['threshold']:.4f}")
            if "image_auroc" in met:
                d1, d2, d3 = st.columns(3)
                d1.metric("Image AUROC", fmt(met["image_auroc"]))
                d2.metric("Defects caught", f"{100 * met['recall']:.0f}%")
                d3.metric("False alarms", f"{100 * met['false_alarm_rate']:.0f}%")
            st.success(f"Done. Choose **{pname}** under Product in the sidebar to start inspecting.")
            st.button("Refresh product list")
        except Exception as e:  # show the problem to the user instead of a stack trace
            st.error(f"Could not train: {e}")
