import os
import sys
import time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from pathlib import Path
from typing import Tuple, Dict, Any, List

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import existing modules
from preprocessing.preprocess import preprocess_intraoral_image
from measurement import (
    compute_baseline_box_distance,
    compute_min_boundary_distance,
    compute_perpendicular_distance,
    compute_robust_median_distance,
    compute_adaptive_diastema_measurement,
)
from visualization.annotate_results import draw_annotated_results

# Checkpoints paths
CKPT_EXP7 = PROJECT_ROOT / "models" / "checkpoints" / "experiment_7"
YOLO_CKPT = PROJECT_ROOT / "models" / "checkpoints" / "yolo11" / "best.pt"

# Raw images directories
BENCHMARK_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "benchmarking_dataset" / "frontal"
USER_DIR = PROJECT_ROOT / "data" / "raw" / "unlabelled" / "user_collected" / "frontal"
CLINICAL_DIR = PROJECT_ROOT / "data" / "raw" / "labelled"

# Configs
IMG_SIZE = (256, 256)
APPLY_CLAHE = True
APPLY_DENOISE = True
M2F_THRESHOLD = 0.3
UNET_THRESHOLD = 0.5
SF_THRESHOLD = 0.5
W_SEMANTIC_UNET = 0.5
W_SEMANTIC_SF = 0.5

# Page styling
st.set_page_config(
    page_title="Intraoral Diastema Analysis Dashboard",
    page_icon="🦷",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; }
    .hero-banner {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.14) 0%, rgba(20, 184, 166, 0.10) 100%);
        border: 1px solid rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
    }
    .hero-badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        background: rgba(14, 165, 233, 0.18);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.35);
        margin-bottom: 0.55rem;
    }
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: var(--text-color);
        line-height: 1.2;
        margin-bottom: 0.25rem;
    }
    .sub-title {
        font-size: 1.02rem;
        color: var(--text-color);
        opacity: 0.78;
        margin-bottom: 0;
    }
    .section-title {
        font-size: 1.32rem;
        font-weight: 700;
        color: #38bdf8;
        margin-top: 1.2rem;
        margin-bottom: 0.75rem;
        padding-bottom: 0.3rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.22);
    }
    .kpi-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-top: 3px solid #0ea5e9;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.8rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-color);
        opacity: 0.68;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #38bdf8;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: var(--text-color);
        opacity: 0.72;
    }
    .card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.25);
        padding: 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .card-header {
        font-weight: 700;
        letter-spacing: 0.04em;
        border-bottom: 1px solid rgba(148, 163, 184, 0.25);
        padding-bottom: 0.55rem;
        margin-bottom: 0.85rem;
        text-align: center;
        color: var(--text-color);
    }
    .card-row-label { font-weight: 600; color: var(--text-color); opacity: 0.88; padding: 5px 0; }
    .metric-val { font-size: 1.75rem; font-weight: 800; color: #38bdf8; }
    .metric-lbl { font-size: 0.9rem; color: var(--text-color); opacity: 0.75; font-weight: 600; }
    .status-badge { display: inline-block; padding: 0.24rem 0.65rem; border-radius: 9999px; font-size: 0.78rem; font-weight: 700; }
    .badge-success { background-color: rgba(34, 197, 94, 0.18); color: #4ade80; border: 1px solid rgba(74, 222, 128, 0.35); }
    .badge-warning { background-color: rgba(234, 179, 8, 0.18); color: #facc15; border: 1px solid rgba(250, 204, 21, 0.35); }
    .badge-error { background-color: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.35); }
    .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 0.95rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# -------------------------------------------------------------------------
# CACHED MODEL LOADING
# -------------------------------------------------------------------------
@st.cache_resource
def load_all_models_cached():
    import segmentation_models_pytorch as smp
    from transformers import (
        Mask2FormerForUniversalSegmentation,
        AutoImageProcessor,
        SegformerForSemanticSegmentation,
    )
    from ultralytics import YOLO

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)

    unet_path = CKPT_EXP7 / "unetplusplus" / "best_model.pth"
    sf_path   = CKPT_EXP7 / "segformer"    / "best_model.pth"
    m2f_path  = CKPT_EXP7 / "mask2former"  / "best_model.pth"

    # U-Net++
    unet = smp.UnetPlusPlus(
        encoder_name="resnet18", encoder_weights=None,
        in_channels=3, classes=1, activation=None
    )
    unet.load_state_dict(torch.load(unet_path, map_location=device))
    unet.to(device).eval()

    # SegFormer
    segformer = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b0-finetuned-ade-512-512",
        num_labels=1, ignore_mismatched_sizes=True
    )
    segformer.load_state_dict(torch.load(sf_path, map_location=device))
    segformer.to(device).eval()

    # Mask2Former
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-tiny-coco-instance"
    )
    m2f.load_state_dict(torch.load(m2f_path, map_location=device))
    m2f.to(device).eval()
    processor = AutoImageProcessor.from_pretrained(
        "facebook/mask2former-swin-tiny-coco-instance"
    )

    # YOLO11
    yolo = YOLO(str(YOLO_CKPT))

    return unet, segformer, m2f, processor, yolo, device


# -------------------------------------------------------------------------
# INFERENCE PIPELINE FUNCTIONS
# -------------------------------------------------------------------------
def run_yolo(yolo, img_bgr, conf=0.25):
    results = yolo(img_bgr, conf=conf, verbose=False)
    H, W = img_bgr.shape[:2]
    boxes_xyxy = []
    confs = []
    classes = []

    if len(results) > 0 and results[0].boxes is not None:
        b = results[0].boxes
        for i in range(len(b)):
            xyxy = b.xyxy[i].cpu().numpy().tolist()
            c = float(b.conf[i].cpu().numpy())
            cls = int(b.cls[i].cpu().numpy())
            boxes_xyxy.append(xyxy)
            confs.append(c)
            classes.append(cls)

    if boxes_xyxy:
        best_idx = int(np.argmax(confs))
        best_box = boxes_xyxy[best_idx]
        best_conf = confs[best_idx]
        status = "detected"
        max_raw_conf = best_conf
    else:
        best_box = [0.0, 0.0, float(W), float(H)]
        best_conf = None
        status = "fallback_whole_image"
        raw_res = yolo(img_bgr, conf=0.01, verbose=False)
        max_raw_conf = (
            float(raw_res[0].boxes.conf.max().cpu().numpy())
            if len(raw_res) > 0 and raw_res[0].boxes is not None and len(raw_res[0].boxes) > 0
            else 0.0
        )

    return {
        "status": status,
        "num_detections": len(boxes_xyxy),
        "all_boxes_xyxy": boxes_xyxy,
        "all_confs": confs,
        "all_classes": classes,
        "best_box_xyxy": best_box,
        "best_conf": best_conf,
        "max_raw_conf": max_raw_conf,
        "conf_threshold": conf,
    }


def crop_roi(img_bgr, box_xyxy, pad_frac=0.05):
    H, W = img_bgr.shape[:2]
    x1, y1, x2, y2 = box_xyxy
    pw = (x2 - x1) * pad_frac
    ph = (y2 - y1) * pad_frac
    cx1 = max(0, int(x1 - pw))
    cy1 = max(0, int(y1 - ph))
    cx2 = min(W, int(x2 + pw))
    cy2 = min(H, int(y2 + ph))
    roi = img_bgr[cy1:cy2, cx1:cx2]
    return roi, {"cx1": cx1, "cy1": cy1, "cx2": cx2, "cy2": cy2}


def run_unetpp(unet, x_tensor, device):
    with torch.no_grad():
        out = unet(x_tensor)
        prob = torch.sigmoid(out).squeeze().cpu().numpy()
    mask = (prob >= UNET_THRESHOLD).astype(np.uint8) * 255
    return prob, mask


def run_segformer(segformer, x_tensor, img_size_hw, device):
    with torch.no_grad():
        out = segformer(x_tensor)
        logits = nn.functional.interpolate(
            out.logits, size=img_size_hw, mode="bilinear", align_corners=False
        )
        prob = torch.sigmoid(logits).squeeze().cpu().numpy()
    mask = (prob >= SF_THRESHOLD).astype(np.uint8) * 255
    return prob, mask


def split_mask_to_left_right(combined_mask):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(combined_mask)
    valid_indices = [i for i in range(1, num_labels) if stats[i, cv2.CC_STAT_AREA] > 50]

    H, W = combined_mask.shape
    mask_left  = np.zeros_like(combined_mask)
    mask_right = np.zeros_like(combined_mask)
    box_left   = (0.0, 0.0, 0.0, 0.0)
    box_right  = (0.0, 0.0, 0.0, 0.0)

    if len(valid_indices) >= 2:
        valid_indices = sorted(valid_indices, key=lambda i: centroids[i][0])
        il = valid_indices[0];  ir = valid_indices[1]
        mask_left[labels == il] = 255
        mask_right[labels == ir] = 255
        sl = stats[il];  sr = stats[ir]
        box_left  = (float(sl[0]), float(sl[1]), float(sl[0]+sl[2]), float(sl[1]+sl[3]))
        box_right = (float(sr[0]), float(sr[1]), float(sr[0]+sr[2]), float(sr[1]+sr[3]))
    elif len(valid_indices) == 1:
        i = valid_indices[0]
        s = stats[i]
        mid_x = s[0] + s[2] // 2
        mask_left[labels == i] = 255;  mask_left[:, mid_x:] = 0
        mask_right[labels == i] = 255; mask_right[:, :mid_x] = 0
        box_left  = (float(s[0]),   float(s[1]), float(mid_x),      float(s[1]+s[3]))
        box_right = (float(mid_x),  float(s[1]), float(s[0]+s[2]),  float(s[1]+s[3]))
    else:
        mid_x = W // 2
        mask_left[:,  :mid_x] = combined_mask[:, :mid_x]
        mask_right[:, mid_x:] = combined_mask[:, mid_x:]
        box_left  = (0.0, 0.0, float(mid_x), float(H))
        box_right = (float(mid_x), 0.0, float(W), float(H))

    return mask_left, mask_right, box_left, box_right


def run_mask2former(m2f, processor, x_tensor, img_size_hw):
    with torch.no_grad():
        out = m2f(pixel_values=x_tensor)
    result = processor.post_process_instance_segmentation(
        out, threshold=M2F_THRESHOLD, target_sizes=[img_size_hw]
    )[0]

    pred_masks = []
    for seg in result["segments_info"]:
        mid = seg["id"]
        bmask = (result["segmentation"] == mid).cpu().numpy().astype(np.uint8) * 255
        pred_masks.append(bmask)

    inst1 = np.zeros(img_size_hw, dtype=np.uint8)
    inst2 = np.zeros(img_size_hw, dtype=np.uint8)

    if len(pred_masks) >= 2:
        centroids_x = []
        for pm in pred_masks:
            _, _, _, c = cv2.connectedComponentsWithStats(pm)
            centroids_x.append(float(c[1][0]) if len(c) > 1 else float(img_size_hw[1] // 2))
        order = np.argsort(centroids_x)
        inst1 = pred_masks[order[0]]
        inst2 = pred_masks[order[1]]
    elif len(pred_masks) == 1:
        inst1, inst2, _, _ = split_mask_to_left_right(pred_masks[0])

    return pred_masks, inst1, inst2


def boundary_aware_instance_fusion(unet_prob, sf_prob, m2f_inst_L, m2f_inst_R, img_size_hw):
    dist_L = cv2.distanceTransform((m2f_inst_L == 0).astype(np.uint8), cv2.DIST_L2, 3)
    dist_R = cv2.distanceTransform((m2f_inst_R == 0).astype(np.uint8), cv2.DIST_L2, 3)

    P_semantic = W_SEMANTIC_UNET * unet_prob + W_SEMANTIC_SF * sf_prob
    mask_semantic = (P_semantic >= 0.5).astype(np.uint8) * 255

    foreground = mask_semantic > 0
    fused_L = np.zeros(img_size_hw, dtype=np.uint8)
    fused_R = np.zeros(img_size_hw, dtype=np.uint8)
    fused_L[foreground & (dist_L < dist_R)]  = 255
    fused_R[foreground & (dist_L >= dist_R)] = 255

    return fused_L, fused_R


def get_bbox_from_binary_mask(mask: np.ndarray) -> Tuple[float, float, float, float]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        idx = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        s = stats[idx]
        return (float(s[cv2.CC_STAT_LEFT]),
                float(s[cv2.CC_STAT_TOP]),
                float(s[cv2.CC_STAT_LEFT] + s[cv2.CC_STAT_WIDTH]),
                float(s[cv2.CC_STAT_TOP]  + s[cv2.CC_STAT_HEIGHT]))
    return (0.0, 0.0, 0.0, 0.0)


def run_all_measurements(fused_L, fused_R, box_L, box_R):
    d_box     = compute_baseline_box_distance(box_L, box_R)["distance_px"]
    d_min     = compute_min_boundary_distance(fused_L, fused_R)["distance_px"]
    d_perp    = compute_perpendicular_distance(fused_L, fused_R)["distance_px"]
    d_median  = compute_robust_median_distance(fused_L, fused_R)["distance_px"]
    d_adapt   = compute_adaptive_diastema_measurement(fused_L, fused_R, box_L, box_R)["distance_px"]
    return {"d_box": d_box, "d_min": d_min, "d_perp": d_perp, "d_median": d_median, "d_adaptive": d_adapt}


# -------------------------------------------------------------------------
# PRESENTATION INTERFACE
# -------------------------------------------------------------------------
def main():
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-badge">Research Prototype • Not Clinically Validated</div>
        <div class="main-title">🦷 Automated Diastema Quantification & Research Dashboard</div>
        <div class="sub-title">RGB Intraoral Dental Vision Prototype — Multi-Model Segmentation &amp; Boundary-Aware Instance Fusion</div>
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🏛️ Overview",
        "🔬 Live Analysis",
        "📊 Model Comparison",
        "🧩 Fusion Analysis",
        "📏 Gap Measurement",
        "🏥 Final Evaluation",
        "📚 Research & Limitations"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: OVERVIEW
    # -------------------------------------------------------------------------
    with tab1:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown('<div class="kpi-card"><div class="kpi-label">Fusion Val Dice</div><div class="kpi-value">0.7568</div><div class="kpi-sub">Boundary-Aware (Exp 8)</div></div>', unsafe_allow_html=True)
        with k2:
            st.markdown('<div class="kpi-card"><div class="kpi-label">Tooth Separation</div><div class="kpi-value">75% / 100%</div><div class="kpi-sub">3/4 Fusion • 4/4 M2F</div></div>', unsafe_allow_html=True)
        with k3:
            st.markdown('<div class="kpi-card"><div class="kpi-label">D_adaptive MAE</div><div class="kpi-value">19.55 px</div><div class="kpi-sub">Verified Val Subset</div></div>', unsafe_allow_html=True)
        with k4:
            st.markdown('<div class="kpi-card"><div class="kpi-label">Protected Clinical</div><div class="kpi-value">4 / 4</div><div class="kpi-sub">Separated in Exp 9</div></div>', unsafe_allow_html=True)

        st.markdown('<div class="section-title">Project Overview & Architecture</div>', unsafe_allow_html=True)
        col_ov1, col_ov2 = st.columns([3, 2])
        with col_ov1:
            st.write("""
            ### Problem Statement
            Accurate measurement of interdental gaps (diastemas) is a critical component of orthodontic treatment planning. 
            While traditional manual assessments using caliper probes are common, they are subject to observer variability. 
            Developing an automated computer-vision-based measurement system is highly desirable. However, segmenting adjacent 
            teeth that are in close proximity represents a significant challenge: standard **semantic segmentation models tend to merge 
            adjacent teeth**, bridging the interdental gap and making measurement impossible.
            
            ### Proposed Objective
            To resolve this boundary ambiguity under severe clinical data scarcity, this project investigates a **Boundary-Aware 
            Instance Fusion** pipeline. The system combines:
            1. **YOLO11** to propose the region of interest containing the central incisors.
            2. **U-Net++ and SegFormer** to produce detailed per-pixel semantic boundaries.
            3. **Mask2Former** to resolve object-level identity (instance separation) and guide the pixel assignment.
            4. An **Adaptive Geometric Gap Engine** to robustly quantify the gap using five distance metrics.
            """)
        with col_ov2:
            st.markdown("### Proposed Architecture Flowchart")
            st.markdown("""
            ```
            Intraoral Image
                  ↓
            Preprocessing (CLAHE + Bilateral)
                  ↓
            YOLO11 Region Proposal
                  ↓
            ┌────────────┬────────────┬──────────────┐
            │  U-Net++   │ SegFormer  │ Mask2Former  │
            │  Semantic  │  Semantic  │   Instance   │
            └────────────┴────────────┴──────────────┘
                         ↓
            Boundary-Aware Instance Fusion
                         ↓
              Left / Right Tooth Masks
                         ↓
             Geometric Gap Engine (5 Methods)
                         ↓
                Diastema Assessment
            ```
            """)

        st.markdown('<div class="section-title">Research Contributions</div>', unsafe_allow_html=True)
        st.markdown("""
        - **Controlled CNN vs. Transformer Study:** Comparison of U-Net++ (CNN) and SegFormer (Transformer) under identical training constraints.
        - **Semantic vs. Instance Tooth Separation:** Systematic evaluation proving semantic models merge teeth (0/4 separation) while instance models (Mask2Former) resolve tooth identities.
        - **User-Domain Augmentation Ablation:** Demonstrating that adding only 6 verified user-domain images boosts Mask2Former Dice by +115% and resolves U-Net++ separation.
        - **Boundary-Aware Instance Fusion:** A spatial assignment algorithm using L2 distance transforms from instance anchors to resolve semantic boundary blending without bridging the gap.
        - **Downstream Gap Measurement Analysis:** Comparison of five distance formulations (D_box, D_min, D_perp, D_median, D_adaptive) to evaluate sensitivity.
        - **Protected Test Evaluation:** Isolation of 4 protected clinical cases to identify YOLO11 domain-shift and pixel-calibration constraints.
        """)

    # -------------------------------------------------------------------------
    # TAB 3: MODEL COMPARISON
    # -------------------------------------------------------------------------
    with tab3:
        st.markdown('<div class="section-title">Model Benchmarking Performance</div>', unsafe_allow_html=True)
        st.write("Below are the quantitative results of the models evaluated on the manually verified validation set (benchmarking_012–015).")

        st.markdown("### 1. Segmentation Models")
        st.write("Evaluating pixel-level alignment (Dice, IoU, Precision, Recall) and downstream separation success.")
        seg_data = {
            "Model": ["U-Net++ (ResNet-18)", "U-Net++ (ResNet-18)", "SegFormer-b0", "SegFormer-b0", "Mask2Former (Swin-T)", "Mask2Former (Swin-T)"],
            "Dataset Configuration": ["Base [Exp 1]", "Augmented [Exp 8]", "Base [Exp 2]", "Augmented [Exp 8]", "Base [Exp 3]", "Augmented [Exp 8]"],
            "Dice": [0.7553, 0.7535, 0.7412, 0.7371, 0.3563, 0.7669],
            "IoU": [0.6081, 0.6050, 0.5919, 0.5890, 0.2487, 0.6293],
            "Precision": [0.6395, 0.6715, 0.6385, 0.6382, 0.5551, 0.7579],
            "Recall": [0.9278, 0.8681, 0.8954, 0.8874, 0.2709, 0.7991],
            "Latency (CPU)": ["305 ms", "368 ms", "139 ms", "118 ms", "1001 ms", "1001 ms"],
            "Teeth Separated": ["0 / 4", "4 / 4", "0 / 4", "0 / 4", "3 / 4", "4 / 4"]
        }
        st.dataframe(pd.DataFrame(seg_data), width="stretch", hide_index=True)

        st.markdown("### 2. Bounding-Box Detection Models")
        st.write("Evaluating tooth bounding box localization metrics.")
        det_data = {
            "Model": ["YOLO11n (Baseline)", "YOLO11n (Dataset v2)", "RT-DETR-L (Dataset v2)", "YOLO11n (Frozen)"],
            "Training Set": ["v1: 2 positive / 38 bg [Exp 5]", "v2: 38 positive / 18 bg", "v2: 38 positive / 18 bg", "Protected Clinical [Exp 9]"],
            "Precision": ["0.0002", "0.0067", "0.0000", "N/A"],
            "Recall": ["0.3333", "0.7143", "0.0000", "N/A"],
            "mAP50": ["0.0002", "0.0101", "0.0000", "N/A"],
            "mAP50-95": ["0.0000", "0.0029", "0.0000", "N/A"],
            "Latency (CPU)": ["756 ms", "5.98 ms", "57.84 ms", "~200 ms"],
            "Incisors Localised": ["0.0%", "71.4%", "0.0%", "0 / 4 cases"]
        }
        st.dataframe(pd.DataFrame(det_data), width="stretch", hide_index=True)
        st.caption("Note: RT-DETR-L collapsed (0.00) due to severe parameter-capacity mismatch under data scarcity (32.8M params on 42 training samples).")

    # -------------------------------------------------------------------------
    # TAB 4: FUSION ANALYSIS
    # -------------------------------------------------------------------------
    with tab4:
        st.markdown('<div class="section-title">Multi-Model Fusion Strategy Analysis</div>', unsafe_allow_html=True)
        st.write("Comparing the performance of different model ensembles on the manually verified validation cases.")

        col_fu1, col_fu2 = st.columns([1.5, 1])
        with col_fu1:
            st.markdown("### Fusion Strategies Comparison Table")
            fusion_table = [
                {"Strategy": "U-Net++ alone (Augmented)", "Dice": 0.7535, "IoU": 0.6050, "Teeth Separated": "4 / 4", "MAE (D_adaptive)": "10.35 px"},
                {"Strategy": "SegFormer alone (Augmented)", "Dice": 0.7371, "IoU": 0.5890, "Teeth Separated": "0 / 4", "MAE (D_adaptive)": "18.93 px"},
                {"Strategy": "Mask2Former alone (Augmented)", "Dice": 0.7669, "IoU": 0.6293, "Teeth Separated": "4 / 4", "MAE (D_adaptive)": "12.82 px"},
                {"Strategy": "Equal-weight fusion", "Dice": 0.7992, "IoU": 0.6679, "Teeth Separated": "3 / 4", "MAE (D_adaptive)": "20.96 px"},
                {"Strategy": "Confidence-weighted fusion", "Dice": 0.7789, "IoU": 0.6418, "Teeth Separated": "0 / 4", "MAE (D_adaptive)": "20.77 px"},
                {"Strategy": "⭐ Boundary-Aware Instance Fusion", "Dice": 0.7568, "IoU": 0.6123, "Teeth Separated": "3 / 4", "MAE (D_adaptive)": "19.55 px"}
            ]
            st.table(fusion_table)
        
        with col_fu2:
            st.markdown("### Complementary Behaviours and Rationale")
            st.write("""
            - **Boundary Blending in Semantic Models:** U-Net++ and SegFormer have excellent spatial coverage but tend to blend adjacent boundaries because they classify pixels individually without reasoning about instances. This bridges the interdental gap, yielding 0/4 separation.
            - **Soft Borders in Instance Models:** Mask2Former resolves individual tooth instances explicitly through object query mechanisms (achieving successful separation) but produces softer, less-precise boundaries.
            - **Probability Averaging Limitation:** Simply averaging probabilities (Confidence-weighted) bridges the gap because the high-probability predictions of semantic models overwhelm the separation signal.
            - **Boundary-Aware Solution:** The proposed Boundary-Aware Instance Fusion uses Mask2Former as a **separation anchor** to propagate high-resolution semantic predictions without bridging the gap.
            """)

    # -------------------------------------------------------------------------
    # TAB 5: GAP MEASUREMENT
    # -------------------------------------------------------------------------
    with tab5:
        st.markdown('<div class="section-title">Geometric Gap Measurement Engine</div>', unsafe_allow_html=True)
        st.write("Detailed breakdown of the five geometric distance formulation strategies implemented in the quantification engine.")

        meas_methods = [
            {"Algorithm": "1. Bounding-Box Gap (D_box)", "Formula": "max(0, x1_Right - x2_Left)", "Primary Advantage": "Extremely fast, simple", "Limitations": "Vulnerable to tooth tilt, rotation, and vertical overlap (often yields 0 px)"},
            {"Algorithm": "2. Minimum Distance (D_min)", "Formula": "min ||p_L - p_R||₂", "Primary Advantage": "Accurate for contact-point diastemas", "Limitations": "Highly sensitive to boundary pixel noise and outline spikes"},
            {"Algorithm": "3. Perpendicular Distance (D_perp)", "Formula": "Distance along interproximal normal", "Primary Advantage": "Orthodontically sound midline gap width", "Limitations": "Requires smooth, noise-free local tangent estimations"},
            {"Algorithm": "4. Robust Median (D_median)", "Formula": "median of multi-row gaps with IQR outlier rejection", "Primary Advantage": "Resilient to localized contour spikes & noise", "Limitations": "Underestimates micro-local point variations"},
            {"Algorithm": "5. Proposed Adaptive (D_adaptive)", "Formula": "Weighted combination of D_min, D_perp, D_median", "Primary Advantage": "Adapts to rotated, tipped, or irregularly shaped teeth", "Limitations": "Higher computational complexity"}
        ]
        st.table(meas_methods)

        st.markdown("### Visual Demonstration of Distance Calculations")
        # Visual diagram
        st.markdown("""
        ```
        Left Tooth Mask [fused_L]              Right Tooth Mask [fused_R]
              x_max_L                               x_min_R
                 |                                     |
                 |----------> D_box (horizontal) ------|
                 |                                     |
                 |                                     |
              (p_L) <====== D_min (Euclidean) ========> (p_R)
                 |                                     |
                 |------ D_perp (perpendicular) ------>|
                 |                                     |
        ```
        """)

    # -------------------------------------------------------------------------
    # TAB 6: FINAL EVALUATION (EXPERIMENT 9 SUMMARY)
    # -------------------------------------------------------------------------
    with tab6:
        st.markdown('<div class="section-title">Frozen Protected Clinical Evaluation (Experiment 9)</div>', unsafe_allow_html=True)
        st.info("⚠️ **Protected Test Isolation:** These 4 clinical cases were strictly isolated from development and were never used in training, validation, or selection. The pipeline was frozen prior to evaluation.")

        col_e1, col_e2 = st.columns([1.5, 1])
        with col_e1:
            st.markdown("### Consolidated Protected Test Results Table")
            eval_table = [
                {"Case ID": "case_01_3mm", "GT (mm)": 3.0, "YOLO Status": "FAILED (0 det / fallback)", "Separation": "Successful (natural)", "D_adaptive (px)": "41.77 px", "Predicted mm": "N/A*"},
                {"Case ID": "case_02_1mm", "GT (mm)": 1.0, "YOLO Status": "FAILED (0 det / fallback)", "Separation": "Successful (natural)", "D_adaptive (px)": "0.85 px", "Predicted mm": "N/A*"},
                {"Case ID": "case_03_2mm", "GT (mm)": 2.0, "YOLO Status": "FAILED (0 det / fallback)", "Separation": "Successful (natural)", "D_adaptive (px)": "13.98 px", "Predicted mm": "N/A*"},
                {"Case ID": "case_04_2_5mm", "GT (mm)": 2.5, "YOLO Status": "FAILED (0 det / fallback)", "Separation": "Successful (natural)", "D_adaptive (px)": "2.40 px", "Predicted mm": "N/A*"}
            ]
            st.table(eval_table)
            st.caption("*N/A: No independent physical pixel-to-mm calibration was available. mm errors are omitted to avoid scientific fraud.")

        with col_e2:
            st.markdown("### Critical Evaluation & Observed Limitations")
            st.write("""
            - **YOLO11 Domain Shift Failure:** YOLO11 detected 0 bounding boxes on all 4 clinical cases due to domain shift (zoom, focal length, lighting) from the benchmarking training images. The whole-image fallback was activated.
            - **Segmentation Robustness:** Despite the YOLO11 crop failure, the segmentation, fusion, and connected-component separation succeeded on all 4 cases.
            - **Pixel Measurement Inconsistency:** The predicted D_adaptive gaps (0.85 px to 41.77 px) are inconsistent with the ground-truth mm rankings (3.0, 1.0, 2.0, 2.5 mm). This is a direct consequence of the YOLO crop failure, which forced the models to process differently-composed full images rather than cropped incisor views.
            - **Calibration Constraint:** Camera DPI metadata represents nominal file resolution, not physical imaging scale. Ground truth millimetre error cannot be computed.
            """)

    # -------------------------------------------------------------------------
    # TAB 7: RESEARCH & LIMITATIONS
    # -------------------------------------------------------------------------
    with tab7:
        st.markdown('<div class="section-title">Core Research Limitations</div>', unsafe_allow_html=True)
        st.markdown("""
        The final frozen evaluation highlighted several core research challenges that must be addressed before clinical feasibility can be considered:
        
        1. **YOLO11 Generalization (Domain Shift):** A lightweight detector trained on only 38 positive benchmarking images cannot generalize to diverse clinical setups. Future work must retrain YOLO11 on clinical photograph splits.
        2. **Calibration Absence:** Physical mm measurement requires a physical reference (such as a diagnostic probe, calibration sticker, or ruler) placed within the photographic frame. DPI metadata is nominal and invalid for scaling.
        3. **Annotation Quality (Pseudo-Label Dependency):** Pretraining segmenters on auto-generated GrabCut pseudo-labels introduces boundary noise, which limits the contour precision of the models.
        4. **Sample Size Constraints:** Evaluating on N=4 validation cases and N=4 protected cases is statistically underpowered. It describes prototype behavior rather than generalized diagnostic accuracy.
        """)

        st.markdown('<div class="section-title">Research Contributions</div>', unsafe_allow_html=True)
        st.write("""
        - **Complementary Multi-Model Integration:** Proving that CNN boundary sharpness, Transformer global context, and instance object queries can be fused.
        - **Controlled Augmentation Ablation:** Quantifying the effect of small-data (N=6) domain alignment on transformer instance decoders.
        - **Task-Aligned Evaluation Framework:** Demonstrating why segmentation overlap (Dice) is insufficient for orthodontic measurement, and establishing tooth separation and gap MAE as joint evaluation criteria.
        """)

        st.markdown("""
        ---
        *This dashboard is a **research prototype** for presentation purposes only. It is not a medical device.*
        """)

    # -------------------------------------------------------------------------
    # TAB 2: LIVE ANALYSIS (MAIN DEMO)
    # -------------------------------------------------------------------------
    with tab2:
        st.markdown('<div class="section-title">Live Analysis Pipeline Demo</div>', unsafe_allow_html=True)
        
        # Load models once
        with st.spinner("Loading frozen model checkpoints on CPU/GPU..."):
            try:
                unet, segformer, m2f, processor, yolo, device = load_all_models_cached()
                st.success("🤖 Frozen models loaded successfully!")
            except Exception as e:
                st.error(f"Failed to load checkpoints: {e}")
                st.info("Please make sure checkpoints exist in `models/checkpoints/` as specified in the README.")
                return

        # Interactive controls in bordered cards
        col_c1, col_c2 = st.columns([1, 1])
        with col_c1:
            with st.container(border=True):
                st.markdown("#### Input Source Selection")
                img_source = st.radio("Choose Input Image Source:", ["Select from Demo Images", "Upload Custom Image"])

                selected_img_path = None
                if img_source == "Select from Demo Images":
                    demo_options = {}
                    for f in sorted(USER_DIR.glob("*.jpg")):
                        demo_options[f"[User Collected] {f.name}"] = f
                    for f in sorted(BENCHMARK_DIR.glob("*.jpg")):
                        demo_options[f"[Benchmarking Val] {f.name}"] = f
                    for f in sorted(CLINICAL_DIR.glob("case_*.jpg")):
                        demo_options[f"[Protected Clinical] {f.name}"] = f

                    selected_opt = st.selectbox("Select Image:", list(demo_options.keys()))
                    selected_img_path = demo_options[selected_opt]
                else:
                    uploaded_file = st.file_uploader("Upload an intraoral image (JPG/PNG)", type=["jpg", "jpeg", "png"])
                    if uploaded_file is not None:
                        temp_dir = PROJECT_ROOT / "data" / "raw" / "temp"
                        temp_dir.mkdir(parents=True, exist_ok=True)
                        selected_img_path = temp_dir / uploaded_file.name
                        with open(selected_img_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())

                c_btn1, c_btn2 = st.columns(2)
                with c_btn1:
                    run_btn = st.button("🚀 RUN ANALYSIS", type="primary", width="stretch")
                with c_btn2:
                    reset_btn = st.button("🔄 Reset View", width="stretch")

                if reset_btn:
                    st.rerun()

        with col_c2:
            with st.container(border=True):
                st.markdown("#### Physical Calibration & Severity Settings")
                calib_mode = st.radio("Calibration Mode:", ["Pixel-space (No physical calibration)", "Reference-object Calibration"])

                mm_per_px = None
                if calib_mode == "Reference-object Calibration":
                    c_cal1, c_cal2 = st.columns(2)
                    with c_cal1:
                        known_mm = st.number_input("Known Ref Length (mm)", value=8.5, min_value=0.1, step=0.1)
                    with c_cal2:
                        meas_px = st.number_input("Measured Ref Length (pixels)", value=170.0, min_value=1.0, step=1.0)
                    mm_per_px = known_mm / meas_px
                    st.caption(f"Calculated scale factor: **{mm_per_px:.5f} mm/pixel**")

                st.write("**Severity Thresholds (mm):**")
                c_th1, c_th2, c_th3 = st.columns(3)
                with c_th1:
                    th_mild = st.number_input("Mild Gap (mm)", value=1.0, step=0.1)
                with c_th2:
                    th_mod = st.number_input("Mod Gap (mm)", value=2.0, step=0.1)
                with c_th3:
                    th_sev = st.number_input("Severe Gap (mm)", value=3.0, step=0.1)
                yolo_conf = st.slider(
                    "YOLO11 Confidence Threshold",
                    min_value=0.01, max_value=0.90, value=0.25, step=0.01,
                    help="If no YOLO11 box clears this threshold, the pipeline falls back to the whole image."
                )

        # Run pipeline
        if run_btn and selected_img_path is not None:
            # 1. Load image
            img_bgr = cv2.imread(str(selected_img_path))
            if img_bgr is None:
                st.error("Error: Cannot load selected image.")
                return

            st.info(f"Loaded image `{selected_img_path.name}` ({img_bgr.shape[1]}x{img_bgr.shape[0]} px). Processing...")

            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()

            # 2. Run YOLO11 Region Proposal
            status_text.text("Stage 1/6: YOLO11 region proposal...")
            progress_bar.progress(15)
            yolo_res = run_yolo(yolo, img_bgr, conf=yolo_conf)
            
            yolo_status_box = st.empty()
            if yolo_res["status"] == "fallback_whole_image":
                yolo_status_box.warning(
                    f"⚠️ **No YOLO11 box cleared confidence `{yolo_conf:.2f}`** "
                    f"(highest score: `{yolo_res['max_raw_conf']:.3f}`). "
                    "Fallback to whole-image ROI activated."
                )
            else:
                yolo_status_box.success(
                    f"✅ YOLO11 detected {yolo_res['num_detections']} box(es) — "
                    f"top confidence: `{yolo_res['best_conf']:.2f}`"
                )

            # Crop
            roi_bgr, crop_meta = crop_roi(img_bgr, yolo_res["best_box_xyxy"], pad_frac=0.05)

            # 3. Preprocess image
            status_text.text("Stage 2/6: Preprocessing ROI...")
            progress_bar.progress(30)
            prep_img, prep_meta = preprocess_intraoral_image(
                roi_bgr, target_size=IMG_SIZE,
                apply_clahe=APPLY_CLAHE, apply_denoise=APPLY_DENOISE
            )

            # Convert to tensor
            x_tensor = torch.from_numpy(prep_img.transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0
            img_size_hw = (IMG_SIZE[1], IMG_SIZE[0])

            # 4. Run Semantic models
            status_text.text("Stage 3/6: Running semantic models (U-Net++ and SegFormer)...")
            progress_bar.progress(50)
            unet_prob, unet_mask = run_unetpp(unet, x_tensor, device)
            sf_prob, sf_mask = run_segformer(segformer, x_tensor, img_size_hw, device)

            # 5. Run Instance model (Mask2Former)
            status_text.text("Stage 4/6: Running instance segmentation (Mask2Former)...")
            progress_bar.progress(70)
            m2f_all_masks, m2f_inst1, m2f_inst2 = run_mask2former(m2f, processor, x_tensor, img_size_hw)
            
            m2f_status_box = st.empty()
            if len(m2f_all_masks) == 0:
                m2f_status_box.error("❌ **Instance separation unavailable.** Mask2Former failed to find instance anchors. Do not fabricate a result.")
                progress_bar.progress(100)
                status_text.text("Pipeline stopped due to Mask2Former failure.")
                return
            else:
                m2f_status_box.success(f"✅ Mask2Former resolved {len(m2f_all_masks)} tooth instances.")

            # 6. Apply Boundary-Aware Instance Fusion
            status_text.text("Stage 5/6: Applying Boundary-Aware Instance Fusion...")
            progress_bar.progress(85)
            fused_L, fused_R = boundary_aware_instance_fusion(
                unet_prob, sf_prob, m2f_inst1, m2f_inst2, img_size_hw
            )

            # Check separation
            combined_fused = np.logical_or(fused_L > 0, fused_R > 0).astype(np.uint8) * 255
            n_comps, _, _, _ = cv2.connectedComponentsWithStats(combined_fused)
            separated = (n_comps - 1) >= 2

            # Extract bounding boxes
            box_L = get_bbox_from_binary_mask(fused_L)
            box_R = get_bbox_from_binary_mask(fused_R)

            # 7. Run measurement engine
            status_text.text("Stage 6/6: Calculating geometric gap measurements...")
            progress_bar.progress(95)
            measurements = run_all_measurements(fused_L, fused_R, box_L, box_R)

            # Finish progress
            progress_bar.progress(100)
            status_text.text("Analysis complete!")

            # --------------------
            # RENDER OUTPUTS
            # --------------------
            col_v1, col_v2 = st.columns([1.5, 1])
            with col_v1:
                st.markdown("### Fused Output Visualisation")
                # Generate final annotated visualization
                calibration_res = {"is_calibrated": calib_mode == "Reference-object Calibration", "distance_mm": measurements["d_adaptive"] * mm_per_px if mm_per_px else None}
                
                # Rescaling measurements for print label
                annotated_img = draw_annotated_results(
                    prep_img,
                    fused_L,
                    fused_R,
                    box_left=box_L,
                    box_right=box_R,
                    measurement_res={
                        "point_left": compute_adaptive_diastema_measurement(fused_L, fused_R, box_L, box_R)["point_left"],
                        "point_right": compute_adaptive_diastema_measurement(fused_L, fused_R, box_L, box_R)["point_right"],
                        "distance_px": measurements["d_adaptive"]
                    },
                    calibration_res=calibration_res
                )
                st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), caption="Proposed Boundary-Aware Instance Fusion + Adaptive Gap Measurement", width="stretch")

            with col_v2:
                st.markdown("### Diastema Gap Assessment Card")
                
                # Severity check
                severity_str = "N/A"
                if calib_mode == "Reference-object Calibration" and mm_per_px:
                    gap_mm = measurements["d_adaptive"] * mm_per_px
                    if gap_mm < th_mild:
                        severity_str = "Minimal / No Diastema"
                        badge_cls = "badge-success"
                    elif gap_mm < th_mod:
                        severity_str = "Mild Diastema"
                        badge_cls = "badge-warning"
                    elif gap_mm < th_sev:
                        severity_str = "Moderate Diastema"
                        badge_cls = "badge-warning"
                    else:
                        severity_str = "Severe Diastema"
                        badge_cls = "badge-error"
                else:
                    severity_str = "Severity unavailable without physical calibration"
                    badge_cls = "badge-warning"

                st.markdown(f"""
                <div class="card">
                    <div class="card-header">DIASTEMA GAP ASSESSMENT</div>
                    <table style="width:100%; border-collapse:collapse;">
                        <tr>
                            <td class="card-row-label">Left Tooth:</td>
                            <td style="text-align:right;"><span class="status-badge badge-success">Detected</span></td>
                        </tr>
                        <tr>
                            <td class="card-row-label">Right Tooth:</td>
                            <td style="text-align:right;"><span class="status-badge badge-success">Detected</span></td>
                        </tr>
                        <tr>
                            <td class="card-row-label">Tooth Separation:</td>
                            <td style="text-align:right;">
                                <span class="status-badge {'badge-success' if separated else 'badge-warning'}">
                                    {'Successful' if separated else 'Fallback (Bisection)'}
                                </span>
                            </td>
                        </tr>
                    </table>
                    <hr style="margin: 0.85rem 0; border: 0; border-top: 1px solid rgba(148, 163, 184, 0.25);">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                        <span class="card-row-label">Primary Gap (D_adaptive):</span>
                        <span class="metric-val">{f"{measurements['d_adaptive'] * mm_per_px:.2f} mm" if mm_per_px else f"{measurements['d_adaptive']:.1f} px"}</span>
                    </div>
                    <div style="text-align:right; font-size:0.84rem; opacity:0.72; margin-top:-0.25rem; margin-bottom:0.6rem;">
                        Raw pixel distance: {measurements['d_adaptive']:.1f} px
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span class="card-row-label">Prototype Severity:</span>
                        <span class="status-badge {badge_cls}">{severity_str}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("**Comparison of Gap Measurement Algorithms (Pixels & Calibration):**")
                m_table = [
                    {"Algorithm": "D_box (bounding-box subtraction)", "Pixels": f"{measurements['d_box']:.2f} px", "Calibrated Length": f"{measurements['d_box']*mm_per_px:.2f} mm" if mm_per_px else "N/A"},
                    {"Algorithm": "D_min (minimum contour distance)", "Pixels": f"{measurements['d_min']:.2f} px", "Calibrated Length": f"{measurements['d_min']*mm_per_px:.2f} mm" if mm_per_px else "N/A"},
                    {"Algorithm": "D_perp (perpendicular midline distance)", "Pixels": f"{measurements['d_perp']:.2f} px", "Calibrated Length": f"{measurements['d_perp']*mm_per_px:.2f} mm" if mm_per_px else "N/A"},
                    {"Algorithm": "D_median (robust multi-row median)", "Pixels": f"{measurements['d_median']:.2f} px", "Calibrated Length": f"{measurements['d_median']*mm_per_px:.2f} mm" if mm_per_px else "N/A"},
                    {"Algorithm": "⭐ D_adaptive (proposed method)", "Pixels": f"{measurements['d_adaptive']:.2f} px", "Calibrated Length": f"{measurements['d_adaptive']*mm_per_px:.2f} mm" if mm_per_px else "Calibrated Prototype Estimate Pending"}
                ]
                st.table(m_table)

            # --------------------
            # STEP-BY-STEP GRID
            # --------------------
            st.markdown("### Step-by-Step Visualization Grid")
            
            # Row 1: Original, Preprocessed, YOLO11, U-Net++
            c_g1, c_g2, c_g3, c_g4 = st.columns(4)
            with c_g1:
                st.image(cv2.cvtColor(cv2.resize(img_bgr, (256, 256)), cv2.COLOR_BGR2RGB), caption="1. Original Image", width="stretch")
            with c_g2:
                st.image(cv2.cvtColor(prep_img, cv2.COLOR_BGR2RGB), caption="2. Preprocessed Image", width="stretch")
            with c_g3:
                # YOLO Vis
                yolo_vis = prep_img.copy()
                if yolo_res["status"] != "fallback_whole_image":
                    h_roi, w_roi = roi_bgr.shape[:2]
                    sx, sy = 256 / w_roi, 256 / h_roi
                    for box in yolo_res["all_boxes_xyxy"]:
                        # Convert box from original image space to resized prep space
                        cx1 = max(0, int(box[0] - crop_meta["cx1"]) * sx)
                        cy1 = max(0, int(box[1] - crop_meta["cy1"]) * sy)
                        cx2 = min(256, int(box[2] - crop_meta["cx1"]) * sx)
                        cy2 = min(256, int(box[3] - crop_meta["cy1"]) * sy)
                        cv2.rectangle(yolo_vis, (int(cx1), int(cy1)), (int(cx2), int(cy2)), (0, 255, 0), 2)
                st.image(cv2.cvtColor(yolo_vis, cv2.COLOR_BGR2RGB), caption="3. YOLO11 BBox ROI", width="stretch")
            with c_g4:
                st.image(unet_mask, caption="4. U-Net++ Mask", width="stretch")

            # Row 2: SegFormer, Mask2Former, Boundary-Aware Fusion, Final measurement
            c_g5, c_g6, c_g7, c_g8 = st.columns(4)
            with c_g5:
                st.image(sf_mask, caption="5. SegFormer Mask", width="stretch")
            with c_g6:
                m2f_vis = prep_img.copy()
                c4a, _ = cv2.findContours(m2f_inst1, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                c4b, _ = cv2.findContours(m2f_inst2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(m2f_vis, c4a, -1, (0, 255, 255), 2)
                cv2.drawContours(m2f_vis, c4b, -1, (255, 0, 255), 2)
                st.image(cv2.cvtColor(m2f_vis, cv2.COLOR_BGR2RGB), caption="6. Mask2Former Instances", width="stretch")
            with c_g7:
                # Fused overlay
                fused_vis = prep_img.copy()
                overlay = prep_img.copy()
                overlay[fused_L > 0] = [0, 230, 80]     # Left = Green
                overlay[fused_R > 0] = [255, 140, 0]    # Right = Orange
                cv2.addWeighted(overlay, 0.45, fused_vis, 0.55, 0, fused_vis)
                st.image(cv2.cvtColor(fused_vis, cv2.COLOR_BGR2RGB), caption="7. Boundary-Aware Fusion", width="stretch")
            with c_g8:
                # Zoomed gap measurement viz
                st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), caption="8. Final Gap Measurement", width="stretch")


if __name__ == "__main__":
    main()
