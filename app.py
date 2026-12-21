from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline import (
    LARGE_IMAGE_PIXELS, MODEL_PATH, convert_to_png, cv2, load_restoration_model,
    make_comparison_image, predict_full_resolution, repair_cracks,
)

st.set_page_config(page_title="Photo Restoration Studio", page_icon="🖼️", layout="wide")

@st.cache_resource
def get_model():
    return load_restoration_model()

st.markdown("""
<style>
.block-container {max-width: 1450px; padding-top: 2rem; padding-bottom: 3rem;}
.studio-hero {padding: 1.7rem 2rem; border-radius: 18px;
 background: linear-gradient(115deg,#172b44,#235b69); color: #fff; margin-bottom: 1.4rem;}
.studio-kicker {font-size: .75rem; letter-spacing: .16em; font-weight: 700; color: #a5e6dc;}
.studio-hero h1 {font-size: clamp(1.8rem, 3.2vw, 3rem); line-height: 1.15;
 margin: .45rem 0; color: #fff;}
.studio-hero p {margin: .5rem 0 0; color: #e2edf1; max-width: 48rem;}
.studio-label {font-size: .75rem; font-weight: 700; letter-spacing: .1em;
 color: #168477; text-transform: uppercase;}
[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25);
 border-radius: 12px; padding: .8rem 1rem;}
</style>
<div class="studio-hero"><div class="studio-kicker">PHOTO RESTORATION STUDIO</div>
<h1>Restore an old photograph</h1>
<p>Improve damaged images and inspect the scratch map with a multi-task U-Net.</p></div>
""", unsafe_allow_html=True)

st.sidebar.header("Configuration")
threshold = st.sidebar.slider("Scratch threshold", 0.1, 0.9, 0.5, 0.05)
st.sidebar.caption("Higher values usually show fewer scratch pixels. This changes the map only.")
levels = ["Off", "Light", "Strong"] if cv2 is not None else ["Off"]
crack_level = st.sidebar.radio("Pre-restoration crack repair", levels)
st.sidebar.caption("Optional bright-crack filling. Changing this setting requires restoring again.")
if cv2 is None:
    st.sidebar.info("Install OpenCV to enable crack repair.")
st.sidebar.divider()
st.sidebar.caption("The model was trained on synthetic damage. Results on real photographs may vary.")
if not MODEL_PATH.is_file():
    st.sidebar.warning("Model file missing. See the README for its location.")

st.markdown('<div class="studio-label">01 / Input</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("Choose a JPG or PNG photograph", type=["jpg", "jpeg", "png"])
result_keys = ("restored_image", "scratch_probability", "patch_count", "crack_mask", "result_level")
if uploaded is None:
    for key in (*result_keys, "file_hash"):
        st.session_state.pop(key, None)
    st.info("Upload a photograph to begin.")
    st.stop()

data = uploaded.getvalue()
file_hash = sha256(data).hexdigest()
if st.session_state.get("file_hash") != file_hash:
    for key in result_keys:
        st.session_state.pop(key, None)
    st.session_state["file_hash"] = file_hash
try:
    original = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    original.load()
except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
    st.error("This photograph could not be read. Please choose another image.")
    st.stop()

array = np.asarray(original, dtype=np.float32) / 255.0
height, width = array.shape[:2]
st.caption(f"{uploaded.name} · {width} × {height} pixels")
if width * height > LARGE_IMAGE_PIXELS:
    st.warning("This large photograph may take time and substantial memory to process.")
with st.expander("Preview input photograph", expanded="restored_image" not in st.session_state):
    st.image(original, use_column_width=True)

if st.button("Restore photograph", type="primary", use_container_width=True):
    for key in result_keys:
        st.session_state.pop(key, None)
    progress = st.progress(0.0, text="Preparing restoration")
    try:
        model = get_model()
        model_input, crack_mask = (array, None) if crack_level == "Off" else repair_cracks(array, crack_level)
        restored, probabilities, patches = predict_full_resolution(
            model_input, model,
            progress_callback=lambda fraction: progress.progress(fraction, text="Restoring photograph"),
        )
        st.session_state["restored_image"] = np.clip(restored, 0, 1)
        st.session_state["scratch_probability"] = probabilities
        st.session_state["patch_count"] = patches
        st.session_state["crack_mask"] = crack_mask
        st.session_state["result_level"] = crack_level
    except Exception as error:
        st.error(f"Restoration failed: {error}")
    finally:
        progress.empty()

if "restored_image" in st.session_state:
    restored = st.session_state["restored_image"]
    mask = st.session_state["scratch_probability"] >= threshold
    if st.session_state["result_level"] != crack_level:
        st.info("Crack repair settings have changed. Restore again to apply them.")
    st.divider()
    st.markdown('<div class="studio-label">02 / Results</div>', unsafe_allow_html=True)
    st.header("Restoration results")
    a, b, c = st.columns(3)
    a.metric("Resolution", f"{width} × {height}")
    b.metric("Patches processed", f'{st.session_state["patch_count"]:,}')
    c.metric("Marked pixels", f"{mask.mean():.2%}")
    comparison, detection, downloads = st.tabs(["Comparison", "Scratch map", "Downloads"])
    with comparison:
        split = st.slider("Comparison divider", 0, 100, 50, format="%d%%")
        st.image(make_comparison_image(array, restored, split), use_column_width=True,
                 caption="Original on the left · Restored on the right")
        left, right = st.columns(2)
        left.image(original, caption="Original", use_column_width=True)
        right.image(convert_to_png(restored), caption="Restored", use_column_width=True)
    with detection:
        overlay = array.copy()
        overlay[mask] = 0.45 * overlay[mask] + 0.55 * np.array([1.0, 0.15, 0.12])
        left, right = st.columns(2)
        left.image((mask * 255).astype(np.uint8), caption="Binary scratch map", use_column_width=True)
        right.image(convert_to_png(overlay), caption="Scratch overlay", use_column_width=True)
        crack_mask = st.session_state.get("crack_mask")
        if crack_mask is not None:
            st.image((crack_mask * 255).astype(np.uint8), caption="Preprocessing crack mask")
    with downloads:
        st.download_button("Download restored photograph", convert_to_png(restored),
                           "restored_photo.png", "image/png", use_container_width=True)
        st.download_button("Download scratch mask", convert_to_png(mask.astype(np.float32)),
                           "scratch_mask.png", "image/png", use_container_width=True)
