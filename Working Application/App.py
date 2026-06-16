import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import pandas as pd
import io
import base64
import zipfile
import os
from pathlib import Path
import cv2
import traceback
import textwrap

st.set_page_config(
    page_title="LuminaLung",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Import fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&family=Playfair+Display:wght@700&display=swap');

/* ── Reset & base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* ── Background ── */
.stApp {
    background: #0A0E1A;
    color: #E8EDF5;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0F1525;
    border-right: 1px solid #1E2A42;
}
section[data-testid="stSidebar"] * {
    color: #C5CFDE !important;
}

/* ── Main header ── */
.app-header {
    background: linear-gradient(135deg, #0F1525 0%, #162040 50%, #0F1525 100%);
    border: 1px solid #1E2A42;
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.app-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(56,189,248,0.10) 0%, transparent 70%);
    border-radius: 50%;
}
.app-header h1 {
    font-family: 'Playfair Display', serif;
    font-size: 2.6rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
}
.app-header p {
    color: #7A8FAD;
    font-size: 0.97rem;
    margin: 0;
    font-weight: 400;
    letter-spacing: 0.2px;
}
.header-badge {
    display: inline-block;
    background: rgba(56,189,248,0.12);
    border: 1px solid rgba(56,189,248,0.3);
    color: #38BDF8;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 20px;
    margin-bottom: 14px;
    font-family: 'DM Mono', monospace;
}

/* ── Cards ── */
.card {
    background: #0F1525;
    border: 1px solid #1E2A42;
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 20px;
}
.card-title {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #38BDF8;
    font-family: 'DM Mono', monospace;
    margin-bottom: 16px;
}

/* ── Prediction result card ── */
.result-card {
    border-radius: 16px;
    padding: 28px 32px;
    margin: 20px 0;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.result-card.green {
    background: linear-gradient(135deg, #052E1C 0%, #0A3D26 100%);
    border: 1px solid #16A34A;
}
.result-card.yellow {
    background: linear-gradient(135deg, #2D2000 0%, #3D2E00 100%);
    border: 1px solid #D97706;
}
.result-card.red {
    background: linear-gradient(135deg, #2D0A0A 0%, #3D1212 100%);
    border: 1px solid #DC2626;
}
.result-card .result-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-family: 'DM Mono', monospace;
    margin-bottom: 10px;
}
.result-card.green .result-label { color: #4ADE80; }
.result-card.yellow .result-label { color: #FCD34D; }
.result-card.red .result-label { color: #F87171; }
.result-card .result-class {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 8px 0;
}
.result-card .result-conf {
    font-size: 3.2rem;
    font-weight: 700;
    font-family: 'DM Mono', monospace;
    line-height: 1;
    margin: 8px 0;
}
.result-card.green .result-conf { color: #4ADE80; }
.result-card.yellow .result-conf { color: #FCD34D; }
.result-card.red .result-conf { color: #F87171; }
.result-card .result-sub {
    color: #7A8FAD;
    font-size: 0.84rem;
    margin-top: 8px;
}

/* ── Upload zone ── */
.stFileUploader > div {
    border: 2px dashed #1E2A42 !important;
    border-radius: 14px !important;
    background: #0F1525 !important;
    transition: border-color 0.2s;
}
.stFileUploader > div:hover {
    border-color: #38BDF8 !important;
}

/* ── Tooltip ── */
.tooltip-wrapper {
    position: relative;
    display: inline-block;
    cursor: help;
}
.tooltip-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #1E2A42;
    color: #38BDF8;
    font-size: 0.65rem;
    font-weight: 700;
    font-family: 'DM Mono', monospace;
    border: 1px solid #38BDF8;
    cursor: help;
    vertical-align: middle;
    margin-left: 6px;
}
.tooltip-text {
    visibility: hidden;
    width: 260px;
    background: #162040;
    color: #C5CFDE;
    text-align: left;
    border-radius: 10px;
    padding: 12px 14px;
    position: absolute;
    z-index: 999;
    bottom: 130%;
    left: 50%;
    transform: translateX(-50%);
    font-size: 0.78rem;
    line-height: 1.5;
    border: 1px solid #1E2A42;
    box-shadow: 0 8px 24px rgba(0,0,0,0.4);
    opacity: 0;
    transition: opacity 0.2s;
}
.tooltip-wrapper:hover .tooltip-text {
    visibility: visible;
    opacity: 1;
}

/* ── Section divider ── */
.section-divider {
    border: none;
    border-top: 1px solid #1E2A42;
    margin: 28px 0;
}

/* ── Toggle buttons ── */
div[data-baseweb="tab-list"] {
    background: #0F1525 !important;
    border: 1px solid #1E2A42 !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 4px !important;
}
div[data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #7A8FAD !important;
}
div[aria-selected="true"] {
    background: #162040 !important;
    color: #38BDF8 !important;
    border: 1px solid #1E2A42 !important;
}

/* ── Metric chips ── */
.metric-chip {
    display: inline-block;
    background: #162040;
    border: 1px solid #1E2A42;
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 0.8rem;
    color: #C5CFDE;
    margin: 4px;
    font-family: 'DM Mono', monospace;
}

/* ── Error box ── */
.error-box {
    background: #2D0A0A;
    border: 1px solid #DC2626;
    border-radius: 12px;
    padding: 16px 20px;
    color: #F87171;
    font-size: 0.88rem;
}

/* ── Warning box ── */
.warn-box {
    background: #2D2000;
    border: 1px solid #D97706;
    border-radius: 12px;
    padding: 16px 20px;
    color: #FCD34D;
    font-size: 0.88rem;
}

/* ── Info box ── */
.info-box {
    background: #0A1E33;
    border: 1px solid #1E3A5F;
    border-radius: 12px;
    padding: 16px 20px;
    color: #7DD3FC;
    font-size: 0.88rem;
}

/* ── Progress bar ── */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #0EA5E9, #38BDF8) !important;
    border-radius: 4px !important;
}

/* ── Table ── */
.stDataFrame {
    border-radius: 12px !important;
    border: 1px solid #1E2A42 !important;
    overflow: hidden !important;
}

/* ── Buttons ── */
.stDownloadButton button {
    background: linear-gradient(135deg, #0EA5E9, #0284C7) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 10px 24px !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stButton button {
    background: #162040 !important;
    color: #38BDF8 !important;
    border: 1px solid #1E3A5F !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: 'DM Sans', sans-serif !important;
    transition: all 0.2s !important;
}
.stButton button:hover {
    background: #1E3A5F !important;
    border-color: #38BDF8 !important;
}

/* ── Spinner ── */
.stSpinner > div {
    border-top-color: #38BDF8 !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0A0E1A; }
::-webkit-scrollbar-thumb { background: #1E2A42; border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: #38BDF8; }

/* ── Image caption ── */
.img-caption {
    font-size: 0.75rem;
    color: #7A8FAD;
    text-align: center;
    margin-top: 6px;
    font-family: 'DM Mono', monospace;
    letter-spacing: 0.5px;
}
</style>
""", unsafe_allow_html=True)

CLASSES = [
    "Bacterial Pneumonia",
    "Viral Pneumonia",
    "Tuberculosis",
    "COVID-19",
    "Normal",
]

CLASS_COLORS = {
    "Normal":              ("#4ADE80", "green"),
    "Viral Pneumonia":     ("#FCD34D", "yellow"),
    "Bacterial Pneumonia": ("#F87171", "red"),
    "Tuberculosis":        ("#F87171", "red"),
    "COVID-19":            ("#F87171", "red"),
}

CLASS_ICONS = {
    "Normal":              "✅",
    "Viral Pneumonia":     "⚠️",
    "Bacterial Pneumonia": "🚨",
    "Tuberculosis":        "🚨",
    "COVID-19":            "🚨",
}

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
MODEL_PATH = "Weight Model/Model.pt"
IMG_SIZE   = 224
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _build_model_from_state(state_dict, num_classes):
    """
    Try to infer the backbone from state_dict keys and build a matching model.
    Falls back to ConvNeXt-Tiny (the detected architecture) if inference fails.
    """
    keys = list(state_dict.keys())
    first_key = keys[0] if keys else ""

    if any("features.0" in k for k in keys) and any("dwconv" in k or "grn" in k or "gamma" in k for k in keys):
        first_conv_key = next((k for k in keys if "features.0.0.weight" in k), None)
        if first_conv_key:
            out_ch = state_dict[first_conv_key].shape[0]
            if out_ch == 96:
                backbone = models.convnext_tiny(weights=None)
            elif out_ch == 128:
                backbone = models.convnext_small(weights=None)
            elif out_ch == 192:
                backbone = models.convnext_large(weights=None)
            else:
                backbone = models.convnext_base(weights=None)
        else:
            backbone = models.convnext_tiny(weights=None)
        in_features = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Linear(in_features, num_classes)
        return backbone

    if any("layer4" in k for k in keys):
        if any("layer4.2" in k for k in keys):
            backbone = models.resnet50(weights=None)
        elif any("layer4.0.conv1" in k for k in keys):
            backbone = models.resnet18(weights=None)
        else:
            backbone = models.resnet50(weights=None)
        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        return backbone

    if any("features.8" in k for k in keys) and any("depthwise" in k or "_blocks" in k for k in keys):
        backbone = models.efficientnet_b0(weights=None)
        backbone.classifier[-1] = nn.Linear(backbone.classifier[-1].in_features, num_classes)
        return backbone

    if any("denseblock" in k for k in keys):
        backbone = models.densenet121(weights=None)
        backbone.classifier = nn.Linear(backbone.classifier.in_features, num_classes)
        return backbone

    backbone = models.convnext_tiny(weights=None)
    backbone.classifier[-1] = nn.Linear(backbone.classifier[-1].in_features, num_classes)
    return backbone


@st.cache_resource(show_spinner=False)
def load_model():
    """Load model; returns (model, error_message)."""
    if not os.path.exists(MODEL_PATH):
        return None, f"Model file not found at `{MODEL_PATH}`. Please ensure the weight file is placed correctly."
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

        if isinstance(checkpoint, nn.Module):
            model = checkpoint
            model.to(DEVICE)
            model.eval()
            return model, None

        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                state = checkpoint["model_state_dict"]
            elif "state_dict" in checkpoint:
                state = checkpoint["state_dict"]
            elif "model" in checkpoint:
                obj = checkpoint["model"]
                if isinstance(obj, nn.Module):
                    obj.to(DEVICE); obj.eval()
                    return obj, None
                state = obj
            else:
                state = checkpoint 
        else:
            return None, "Unrecognised checkpoint format."

        if all(k.startswith("module.") for k in list(state.keys())[:5]):
            state = {k[len("module."):]: v for k, v in state.items()}

        model = _build_model_from_state(state, num_classes=len(CLASSES))
        model.load_state_dict(state, strict=False) 
        model.to(DEVICE)
        model.eval()
        return model, None

    except Exception as e:
        return None, f"Failed to load model: {str(e)}\n\n{traceback.format_exc()}"

def validate_image(uploaded_file):
    """Returns (PIL.Image or None, error_msg or None)."""
    if uploaded_file is None:
        return None, "No file provided."
    ext = Path(uploaded_file.name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return None, f"Unsupported file type `{ext}`. Accepted formats: {', '.join(ALLOWED_EXTENSIONS)}."
    if uploaded_file.size == 0:
        return None, "The uploaded file is empty (0 bytes). Please upload a valid X-ray image."
    if uploaded_file.size > 20 * 1024 * 1024:
        size_mb = uploaded_file.size / (1024 * 1024)
        return None, f"File is too large ({size_mb:.1f} MB). Maximum allowed size is 20 MB."
    try:
        raw = uploaded_file.read()
        uploaded_file.seek(0)
        img = Image.open(io.BytesIO(raw))
        img.verify()  
        uploaded_file.seek(0)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if img.width < 32 or img.height < 32:
            return None, f"Image is too small ({img.width}×{img.height}px). Minimum size is 32×32 pixels."
        return img, None
    except Exception as e:
        return None, f"Corrupted or unreadable image: {str(e)}"

TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

def predict(model, img: Image.Image):
    """Returns (predicted_class, confidence, all_probs_dict)."""
    tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]
    idx     = int(np.argmax(probs))
    cls     = CLASSES[idx]
    conf    = float(probs[idx])
    all_p   = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    return cls, conf, all_p

class GradCAM:
    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._hooks       = []
        self._register()

    def _register(self):
        def fwd_hook(_, __, out):
            self.activations = out.detach()
        def bwd_hook(_, __, grad_out):
            self.gradients = grad_out[0].detach()
        self._hooks.append(self.target_layer.register_forward_hook(fwd_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(bwd_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    def __call__(self, img: Image.Image, class_idx=None):
        tensor = TRANSFORM(img).unsqueeze(0).to(DEVICE)
        tensor.requires_grad_(True)
        self.model.eval()
        logits = self.model(tensor)
        if class_idx is None:
            class_idx = int(torch.argmax(logits))
        score = logits[0, class_idx]
        self.model.zero_grad()
        score.backward()
        grads = self.gradients[0]       
        acts  = self.activations[0]    
        weights = grads.mean(dim=(1, 2))
        cam = (weights[:, None, None] * acts).sum(0)
        cam = torch.relu(cam).cpu().numpy()
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_resized = cv2.resize(cam, (img.width, img.height))
        return cam_resized


def apply_gradcam_overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45):
    """Returns a PIL image with the GradCAM heatmap blended on top."""
    img_np = np.array(img.resize((img.width, img.height))).astype(np.float32)
    heatmap = cm.jet(cam)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.float32)
    overlay = (1 - alpha) * img_np + alpha * heatmap
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)


def find_target_layer(model):
    """
    Auto-detect the best convolutional target layer for Grad-CAM.
    Supports ConvNeXt, EfficientNet, ResNet, DenseNet, VGG, MobileNet, etc.
    Returns the last Conv2d-containing module found in a forward pass order.
    """
    cls_name = type(model).__name__

    if hasattr(model, "features") and hasattr(model.features, "__getitem__"):
        for i in range(len(model.features) - 1, -1, -1):
            stage = model.features[i]
            if isinstance(stage, nn.Sequential) and len(stage) > 0:
                last_block = stage[-1]
                return last_block
            if isinstance(stage, (nn.Conv2d, nn.Sequential)):
                return stage

    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is not None:
        return last_conv

    raise ValueError(
        f"Could not find a suitable Grad-CAM target layer in "
        f"{cls_name}. Please specify one manually."
    )


def get_gradcam(model, img: Image.Image, class_idx=None):
    """Convenience wrapper; returns (cam_array, overlay_PIL)."""
    target_layer = find_target_layer(model)
    gc = GradCAM(model, target_layer)
    try:
        cam     = gc(img, class_idx)
        overlay = apply_gradcam_overlay(img, cam)
        return cam, overlay
    finally:
        gc.remove_hooks()

def probability_chart(probs: dict, predicted_class: str):
    """Returns a matplotlib figure of the probability bar chart."""
    sorted_items = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    labels = [c for c, _ in sorted_items]
    values = [v for _, v in sorted_items]

    bar_colors = []
    for lbl in labels:
        _, card = CLASS_COLORS[lbl]
        if lbl == predicted_class:
            bar_colors.append("#38BDF8")
        elif card == "green":
            bar_colors.append("#166534")
        elif card == "yellow":
            bar_colors.append("#92400E")
        else:
            bar_colors.append("#991B1B")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    fig.patch.set_facecolor("#0F1525")
    ax.set_facecolor("#0F1525")

    bars = ax.barh(labels[::-1], [v * 100 for v in values[::-1]],
                   color=bar_colors[::-1], height=0.55,
                   edgecolor="none", zorder=3)

    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.7, bar.get_y() + bar.get_height() / 2,
                f"{val*100:.1f}%", va="center", ha="left",
                color="#C5CFDE", fontsize=9, fontfamily="monospace")

    ax.set_xlim(0, 115)
    ax.set_xlabel("Confidence (%)", color="#7A8FAD", fontsize=9)
    ax.tick_params(colors="#C5CFDE", labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.grid(True, color="#1E2A42", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors="#7A8FAD")
    ax.tick_params(axis="y", colors="#C5CFDE")
    fig.tight_layout(pad=1.2)
    return fig

def pil_to_b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()

with st.sidebar:
    st.markdown("### 🫁 LuminaLung")
    st.markdown("<hr style='border-color:#1E2A42;margin:12px 0'>", unsafe_allow_html=True)

    st.markdown("**Detectable Conditions**")
    conditions = {
        "Bacterial Pneumonia": ("🔴", "#F87171"),
        "Viral Pneumonia":     ("🟡", "#FCD34D"),
        "Tuberculosis":        ("🔴", "#F87171"),
        "COVID-19":            ("🔴", "#F87171"),
        "Normal":              ("🟢", "#4ADE80"),
    }
    for name, (dot, col) in conditions.items():
        st.markdown(
            f"<div style='padding:6px 0;font-size:0.86rem;'>"
            f"{dot} <span style='color:{col};font-weight:500'>{name}</span></div>",
            unsafe_allow_html=True,
        )

    st.markdown("<hr style='border-color:#1E2A42;margin:16px 0'>", unsafe_allow_html=True)
    st.markdown("**Device**")
    st.markdown(
        f"<span class='metric-chip'>{'GPU ⚡' if DEVICE.type == 'cuda' else 'CPU 🖥️'}</span>",
        unsafe_allow_html=True,
    )

st.markdown("""
<div class="app-header">
    <div class="header-badge">AI · Respiratory Disease · Radiology</div>
    <h1>🫁 LuminaLung</h1>
    <p>AI-powered respiratory disease classifier from chest X-ray images with visualized heatmap 
            for explainability and transparency</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Loading model weights…"):
    model, model_error = load_model()

if model_error:
    st.markdown(
        f"<div class='error-box'>⛔ <b>Model Error</b><br>{model_error}</div>",
        unsafe_allow_html=True,
    )
    st.stop()
else:
    st.markdown(
        "<div class='info-box'>✅ Model loaded successfully and ready for inference.</div>",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
tab_single, tab_batch = st.tabs(["🔬  Single Process", "📂  Batch Process"])

with tab_single:
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    col_up, col_preview = st.columns([1, 1], gap="large")

    with col_up:
        st.markdown("<div class='card-title'>Upload X-Ray Image</div>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drag & drop or browse",
            type=["jpg", "jpeg", "png", "bmp", "tiff", "tif", "webp"],
            key="single_upload",
            label_visibility="collapsed",
        )
        st.markdown(
            "<div style='color:#3D5066;font-size:0.78rem;margin-top:8px'>"
            "Accepted: JPG · PNG · BMP · TIFF · WEBP · Max 20 MB</div>",
            unsafe_allow_html=True,
        )

    with col_preview:
        st.markdown("<div class='card-title'>Image Preview</div>", unsafe_allow_html=True)
        if uploaded:
            img, err = validate_image(uploaded)
            if err:
                st.markdown(f"<div class='error-box'>⛔ {err}</div>", unsafe_allow_html=True)
                img = None
            else:
                st.image(img, use_container_width=True, caption="")
                st.markdown(
                    f"<div class='img-caption'>{uploaded.name} &nbsp;·&nbsp; "
                    f"{img.width}×{img.height}px</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div style='border:1px dashed #1E2A42;border-radius:12px;padding:60px 20px;"
                "text-align:center;color:#3D5066;font-size:0.9rem;'>"
                "📋 Upload an image to preview it here</div>",
                unsafe_allow_html=True,
            )

    if uploaded and img is not None:
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        run_btn = st.button("⚡  Run Prediction", use_container_width=True)

        if run_btn:
            with st.spinner("Analyzing X-ray image…"):
                try:
                    pred_class, conf, all_probs = predict(model, img)
                    _, color_card = CLASS_COLORS[pred_class]
                    icon = CLASS_ICONS[pred_class]

                    st.markdown(f"""
                    <div class="result-card {color_card}">
                        <div class="result-label">Primary Diagnosis</div>
                        <div class="result-class">{icon} {pred_class}</div>
                        <div class="result-conf">{conf*100:.1f}%</div>
                        <div class="result-sub">Confidence Score</div>
                    </div>
                    """, unsafe_allow_html=True)

                    col_chart, col_cam = st.columns([1.1, 1], gap="large")

                    with col_chart:
                        st.markdown("<div class='card-title'>Probability Distribution</div>",
                                    unsafe_allow_html=True)
                        fig = probability_chart(all_probs, pred_class)
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)

                    with col_cam:
                        gradcam_title_html = """
                        <div style='display:flex;align-items:center;margin-bottom:16px;'>
                            <span class='card-title' style='margin:0'>Grad-CAM Heatmap</span>
                            <span class='tooltip-wrapper'>
                                <span class='tooltip-icon'>?</span>
                                <span class='tooltip-text'>
                                    <b>What is Grad-CAM?</b><br>
                                    Gradient-weighted Class Activation Mapping highlights the
                                    regions of the X-ray that most influenced the model's prediction.
                                    Warmer colors (red/yellow) indicate higher importance.
                                    This helps clinicians understand <i>how</i> the AI reached its
                                    conclusion, supporting transparent and trustworthy decision-making.
                                </span>
                            </span>
                        </div>
                        """
                        st.markdown(gradcam_title_html, unsafe_allow_html=True)

                        try:
                            class_idx = CLASSES.index(pred_class)
                            _, overlay = get_gradcam(model, img, class_idx=class_idx)
                            st.image(overlay, use_container_width=True, caption="")
                            st.markdown(
                                "<div class='img-caption'>Highlighted activation regions</div>",
                                unsafe_allow_html=True,
                            )
                        except Exception as gc_err:
                            st.markdown(
                                f"<div class='warn-box'>⚠️ Grad-CAM could not be generated: {gc_err}</div>",
                                unsafe_allow_html=True,
                            )

                    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                    st.markdown("<div class='card-title'>All Class Scores</div>",
                                unsafe_allow_html=True)
                    sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
                    chips = "".join(
                        f"<span class='metric-chip'>{CLASS_ICONS[cls]} {cls}: <b>{p*100:.2f}%</b></span>"
                        for cls, p in sorted_probs
                    )
                    st.markdown(f"<div>{chips}</div>", unsafe_allow_html=True)

                except Exception as e:
                    st.markdown(
                        f"<div class='error-box'>⛔ <b>Prediction failed</b><br>{str(e)}"
                        f"<br><details><summary>Traceback</summary><pre style='font-size:0.7rem'>"
                        f"{traceback.format_exc()}</pre></details></div>",
                        unsafe_allow_html=True,
                    )

with tab_batch:
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='info-box'>📂 Upload multiple X-ray images at once. "
        "The system will process each file and generate a downloadable report.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    batch_files = st.file_uploader(
        "Upload X-Ray images (multiple allowed)",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "tif", "webp"],
        accept_multiple_files=True,
        key="batch_upload",
        label_visibility="collapsed",
    )

    if batch_files:
        st.markdown(
            f"<div style='color:#7A8FAD;font-size:0.85rem;margin:8px 0'>"
            f"📎 {len(batch_files)} file(s) queued for processing</div>",
            unsafe_allow_html=True,
        )

        run_batch_btn = st.button("⚡  Process All Images", use_container_width=True, key="run_batch")

        if run_batch_btn:
            progress_bar = st.progress(0, text="Initialising…")
            results      = []
            errors       = []

            for idx, bf in enumerate(batch_files):
                pct = int((idx / len(batch_files)) * 100)
                progress_bar.progress(pct, text=f"Processing {bf.name} ({idx+1}/{len(batch_files)})…")

                img_b, err_b = validate_image(bf)
                if err_b:
                    errors.append({"File": bf.name, "Error": err_b})
                    continue

                try:
                    pred_class, conf, all_probs = predict(model, img_b)

                    thumb = img_b.copy()
                    thumb.thumbnail((120, 120))

                    try:
                        class_idx_b = CLASSES.index(pred_class)
                        _, gc_overlay = get_gradcam(model, img_b, class_idx=class_idx_b)
                        gc_thumb = gc_overlay.copy()
                        gc_thumb.thumbnail((120, 120))
                        gc_b64 = pil_to_b64(gc_thumb)
                    except Exception:
                        gc_b64 = None

                    img_b64 = pil_to_b64(thumb)

                    results.append({
                        "_img_b64":    img_b64,
                        "_gc_b64":     gc_b64,
                        "Image":       bf.name,
                        "Prediction":  pred_class, 
                        "Confidence":  conf,      
                        **{f"P({cls})": p for cls, p in all_probs.items()},
                    })

                except Exception as e:
                    errors.append({"File": bf.name, "Error": str(e)})

            progress_bar.progress(100, text="✅ Processing complete!")

            if errors:
                st.markdown(
                    f"<div class='warn-box'>⚠️ {len(errors)} file(s) could not be processed:</div>",
                    unsafe_allow_html=True,
                )
                st.dataframe(pd.DataFrame(errors), use_container_width=True, hide_index=True)

            if results:
                st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
                st.markdown(f"<div class='card-title'>Results — {len(results)} image(s)</div>", unsafe_allow_html=True)

                def img_tag(b64, alt=""):
                    if b64:
                        return f"<img src='data:image/png;base64,{b64}' width='80' style='border-radius:6px;'>"
                    return "<span style='color:#3D5066'>N/A</span>"

                rows_html = ""
                for r in results:
                    pred_ui = f"{CLASS_ICONS[r['Prediction']]} {r['Prediction']}"
                    conf_ui = f"{r['Confidence']*100:.2f}%"
                    
                    badge_col = "#4ADE80" if "Normal" in r["Prediction"] else (
                        "#FCD34D" if "Viral" in r["Prediction"] else "#F87171")

                    rows_html += textwrap.dedent(f"""
                    <tr style='border-bottom:1px solid #1E2A42;'>
                        <td style='padding:10px 14px;text-align:center'>{img_tag(r['_img_b64'])}</td>
                        <td style='padding:10px 14px;font-family:DM Mono,monospace;font-size:0.8rem;color:#C5CFDE'>{r['Image']}</td>
                        <td style='padding:10px 14px;'>
                            <span style='background:rgba(0,0,0,0.3);border:1px solid {badge_col};color:{badge_col};border-radius:6px;padding:3px 10px;font-size:0.82rem;font-weight:600;white-space:nowrap'>
                                {pred_ui}
                            </span>
                        </td>
                        <td style='padding:10px 14px;font-family:DM Mono,monospace;color:{badge_col};font-weight:700;font-size:0.95rem'>{conf_ui}</td>
                        <td style='padding:10px 14px;text-align:center'>{img_tag(r['_gc_b64'], 'GradCAM')}</td>
                    </tr>
                    """)

                table_html = textwrap.dedent(f"""
                <div style='overflow-x:auto;border:1px solid #1E2A42;border-radius:14px;background:#0F1525;'>
                    <table style='width:100%;border-collapse:collapse;'>
                        <thead>
                            <tr style='border-bottom:2px solid #1E2A42;'>
                                <th style='padding:12px 14px;color:#38BDF8;font-size:0.72rem;letter-spacing:1.2px;text-transform:uppercase;text-align:center;font-family:DM Mono,monospace'>Thumbnail</th>
                                <th style='padding:12px 14px;color:#38BDF8;font-size:0.72rem;letter-spacing:1.2px;text-transform:uppercase;font-family:DM Mono,monospace'>Image Name</th>
                                <th style='padding:12px 14px;color:#38BDF8;font-size:0.72rem;letter-spacing:1.2px;text-transform:uppercase;font-family:DM Mono,monospace'>Prediction</th>
                                <th style='padding:12px 14px;color:#38BDF8;font-size:0.72rem;letter-spacing:1.2px;text-transform:uppercase;font-family:DM Mono,monospace'>Confidence</th>
                                <th style='padding:12px 14px;color:#38BDF8;font-size:0.72rem;letter-spacing:1.2px;text-transform:uppercase;text-align:center;font-family:DM Mono,monospace'>Grad-CAM</th>
                            </tr>
                        </thead>
                        <tbody>
                            {rows_html}
                        </tbody>
                    </table>
                </div>
                """)
                st.markdown(table_html, unsafe_allow_html=True)

                csv_data = []
                for r in results:
                    row = {k: v for k, v in r.items() if not k.startswith("_")}
                    csv_data.append(row)
                csv_df  = pd.DataFrame(csv_data)
                csv_buf = io.BytesIO()
                csv_df.to_csv(csv_buf, index=False)
                csv_buf.seek(0)

                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                st.download_button(
                    label="⬇️  Download Results as CSV",
                    data=csv_buf,
                    file_name="pneumovision_batch_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

                st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
                st.markdown("<div class='card-title'>Batch Summary</div>", unsafe_allow_html=True)
                from collections import Counter
                pred_counts = Counter(r["Prediction"] for r in results)
                chips_b = "".join(
                    f"<span class='metric-chip'>{cls}: <b>{cnt}</b></span>"
                    for cls, cnt in pred_counts.most_common()
                )
                st.markdown(f"<div>{chips_b}</div>", unsafe_allow_html=True)

    else:
        st.markdown(
            "<div style='border:1px dashed #1E2A42;border-radius:12px;padding:60px 20px;"
            "text-align:center;color:#3D5066;font-size:0.9rem;'>"
            "📂 Upload multiple X-ray images using the uploader above</div>",
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
st.markdown(
    "<div style='text-align:center;color:#3D5066;font-size:0.75rem;"
    "border-top:1px solid #1E2A42;padding-top:20px;'>"
    "LuminaLung &nbsp;·&nbsp; For research use only &nbsp;·&nbsp; "
    "Not intended for clinical diagnosis"
    "</div>",
    unsafe_allow_html=True,
)