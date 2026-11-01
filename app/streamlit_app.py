"""Local inspection demo.

    streamlit run app/streamlit_app.py

Uses the saved model artefacts in results/ and the SAME preprocessing and
inference code as the evaluation pipeline (fyp_ad.inference.Detector).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from matplotlib import cm
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fyp_ad.inference import Detector  # noqa: E402

st.set_page_config(page_title="PCB Visual Inspection", layout="wide")
st.title("PCB visual anomaly inspection")
st.caption("Research prototype. Scores are anomaly scores, not probabilities of a fault. "
           "Flagged boards are suggestions for human inspection, not final decisions.")

results = Path(os.environ.get("FYP_RESULTS_DIR", ROOT / "results"))
if not results.is_absolute():
    results = ROOT / results
runs = sorted(results.glob("*/*/*/model.pt"))
if not runs:
    st.warning("No trained models found in results/. Run scripts/run_experiment.py first.")
    st.stop()


def label(p: Path) -> str:
    cat, model, run = p.parts[-4], p.parts[-3], p.parts[-2]
    return f"{cat} | {model} | {run}"


with st.sidebar:
    choice = st.selectbox("Model run", runs[::-1], format_func=label)
    opacity = st.slider("Heatmap opacity", 0.0, 1.0, 0.45)
    metrics_file = choice.parent / "metrics.json"
    if metrics_file.exists():
        m = json.loads(metrics_file.read_text())
        st.subheader("Test-set performance of this run")
        st.metric("Image AUROC", f"{m['image_auroc']:.3f}")
        st.metric("Recall at threshold", f"{m['recall']:.3f}")
        st.metric("False alarm rate", f"{m['false_alarm_rate']:.3f}")
        st.metric("Pixel AUPRO@30%", f"{m.get('pixel_aupro_30', float('nan')):.3f}")


@st.cache_resource
def get_detector(path: str) -> Detector:
    return Detector(path)


det = get_detector(str(choice))
st.write(f"**Category:** {det.category} · **Model:** {det.model_name} · "
         f"**Threshold:** {det.threshold:.4f} (95th percentile of normal validation scores)")

source = st.radio("Image source", ["Upload", "Pick from test set"], horizontal=True)
img = None
if source == "Upload":
    up = st.file_uploader("PCB image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        img = Image.open(up).convert("RGB")
else:
    import pandas as pd
    scores = pd.read_csv(choice.parent / "scores.csv")
    test = scores[scores.split == "test"]
    pick = st.selectbox("Test image", test["image"].tolist(),
                        format_func=lambda p: f"{p}  ({'defective' if test.set_index('image').loc[p, 'label'] else 'normal'})")
    data_root = Path(det.cfg["data"]["root"])
    data_root = data_root if data_root.is_absolute() else ROOT / data_root
    if not (data_root / pick).exists():
        st.error(f"Image not found under {data_root}. Check data.root in the run's config.")
        st.stop()
    img = Image.open(data_root / pick).convert("RGB")

if img is not None:
    pred = det.predict_pil(img)
    s = det.image_size
    base = np.asarray(img.resize((s, s)), dtype=np.float32) / 255
    heat = cm.jet(pred.display_map)[..., :3]
    overlay = (1 - opacity) * base + opacity * heat
    c1, c2 = st.columns(2)
    c1.image(base, caption="Input (as seen by the model)", width="stretch")
    c2.image(np.clip(overlay, 0, 1), caption="Anomaly heatmap (red = reaches board threshold)",
             width="stretch")
    if pred.flagged:
        st.error(f"FLAG FOR INSPECTION - anomaly score {pred.score:.4f} > threshold {det.threshold:.4f}")
    else:
        st.success(f"Within normal range - anomaly score {pred.score:.4f} <= threshold {det.threshold:.4f}")
