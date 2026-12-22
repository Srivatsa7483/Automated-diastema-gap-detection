import os
import sys
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.preprocess import preprocess_intraoral_image
from preprocessing.augmentation import apply_safe_dental_augmentation
from measurement import (
    compute_baseline_box_distance,
    compute_min_boundary_distance,
    compute_perpendicular_distance,
    compute_robust_median_distance,
    compute_adaptive_diastema_measurement
)
from calibration import PixelToMMCalibrator
from visualization.annotate_results import draw_annotated_results
from annotation import SAM2AnnotationAssistant

# Streamlit Page Config
st.set_page_config(
    page_title="Automated Diastema Quantification & Annotation System",
    page_icon="🦷",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #0284C7; margin-bottom: 0.2rem; }
    .sub-title { font-size: 1.05rem; color: #64748B; margin-bottom: 1.2rem; }
    .status-box { background-color: #0F172A; border-left: 4px solid #0EA5E9; padding: 12px; border-radius: 6px; color: #F8FAFC; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_ground_truth_csv():
    csv_path = PROJECT_ROOT / "data" / "raw" / "labelled" / "measurements.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def get_available_images():
    labelled_dir = PROJECT_ROOT / "data" / "raw" / "labelled"
    unlabelled_dir = PROJECT_ROOT / "data" / "raw" / "unlabelled"
    
    images = []
    if labelled_dir.exists():
        for f in labelled_dir.iterdir():
            if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                images.append(("Labelled (Ground-Truth Case)", f))
    if unlabelled_dir.exists():
        # Search recursively for images
        for f in unlabelled_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                # Exclude processed, temp or checkpoints if any
                if "checkpoint" not in str(f).lower():
                    images.append(("Unlabelled Image", f))

    return images



def main():
    st.markdown('<div class="main-title">Automated Diastema Measurement & Annotation System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">RGB Intraoral Dental Vision Prototype — Preprocessing, SAM2 Mask Annotation & Diastema Quantification</div>', unsafe_allow_html=True)

    sam2_assistant = SAM2AnnotationAssistant(use_sam2_model=False)
    gt_df = load_ground_truth_csv()

    tab_annot, tab_dashboard, tab_report = st.tabs([
        "✏️ Step 2: SAM2 Prompt-Assisted Mask Annotation",
        "📊 Step 1 & Pipeline: Diastema Measurement Dashboard",
        "📜 Dataset & Mask Quality Audit"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: SAM2 PROMPT-ASSISTED ANNOTATION WORKFLOW
    # -------------------------------------------------------------------------
    with tab_annot:
        st.subheader("Interactive SAM2 Prompt Mask Generator & Verifier")
        st.info("💡 Draw/adjust bounding box prompts for Left & Right teeth to generate prompt-based masks. Verify and edit before saving to repository annotations.")

        avail_imgs = get_available_images()
        if not avail_imgs:
            st.warning("No images found in `data/raw/labelled/` or `data/raw/unlabelled/`.")
            return

        img_options = {f"[{tag}] {path.name}": path for tag, path in avail_imgs}
        selected_key = st.selectbox("Select Intraoral Image for Annotation:", list(img_options.keys()))
        image_path = img_options[selected_key]

        raw_bgr = cv2.imread(str(image_path))
        raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
        h, w = raw_bgr.shape[:2]

        st.write(f"**Image Dimensions:** {w} × {h} pixels | **File:** `{image_path.name}`")

        # Check if verified or pseudo-label exists to initialize boxes
        init_box_L = [int(w * 0.15), int(h * 0.15), int(w * 0.45), int(h * 0.85)]
        init_box_R = [int(w * 0.55), int(h * 0.15), int(w * 0.85), int(h * 0.85)]
        
        ann_json_path = PROJECT_ROOT / "data" / "annotations" / "detection" / f"{image_path.stem}_annotation.json"
        pseudo_json_path = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels" / f"{image_path.stem}_annotation.json"
        
        if ann_json_path.exists():
            try:
                with open(ann_json_path, "r") as f:
                    ann_data = json.load(f)
                init_box_L = list(map(int, ann_data["box_left"]))
                init_box_R = list(map(int, ann_data["box_right"]))
            except Exception:
                pass
        elif pseudo_json_path.exists():
            try:
                with open(pseudo_json_path, "r") as f:
                    ann_data = json.load(f)
                init_box_L = list(map(int, ann_data["box_left"]))
                init_box_R = list(map(int, ann_data["box_right"]))
            except Exception:
                pass

        # Interactive Bounding Box Prompting Controls
        c_prompt1, c_prompt2 = st.columns(2)
        with c_prompt1:
            st.markdown("#### Left Tooth Box Prompt")
            lx1 = st.slider("Left Box X1", 0, w - 10, int(init_box_L[0]), key="lx1")
            ly1 = st.slider("Left Box Y1", 0, h - 10, int(init_box_L[1]), key="ly1")
            lx2 = st.slider("Left Box X2", lx1 + 10, w, int(init_box_L[2]), key="lx2")
            ly2 = st.slider("Left Box Y2", ly1 + 10, h, int(init_box_L[3]), key="ly2")
            box_left = (float(lx1), float(ly1), float(lx2), float(ly2))

        with c_prompt2:
            st.markdown("#### Right Tooth Box Prompt")
            rx1 = st.slider("Right Box X1", 0, w - 10, int(init_box_R[0]), key="rx1")
            ry1 = st.slider("Right Box Y1", 0, h - 10, int(init_box_R[1]), key="ry1")
            rx2 = st.slider("Right Box X2", rx1 + 10, w, int(init_box_R[2]), key="rx2")
            ry2 = st.slider("Right Box Y2", ry1 + 10, h, int(init_box_R[3]), key="ry2")
            box_right = (float(rx1), float(ry1), float(rx2), float(ry2))

        # Generate SAM2 Prompt Masks
        mask_L = sam2_assistant.generate_mask_from_box(raw_bgr, box_left)
        mask_R = sam2_assistant.generate_mask_from_box(raw_bgr, box_right)

        # Manual Mask Editing / Threshold Refinement Controls
        st.markdown("#### Manual Mask Refinement Controls")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            erode_k = st.slider("Morphological Erosion (Edge Shrink)", 0, 10, 0)
        with col_m2:
            dilate_k = st.slider("Morphological Dilation (Edge Expand)", 0, 10, 0)

        if erode_k > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k * 2 + 1, erode_k * 2 + 1))
            mask_L = cv2.erode(mask_L, kernel)
            mask_R = cv2.erode(mask_R, kernel)

        if dilate_k > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k * 2 + 1, dilate_k * 2 + 1))
            mask_L = cv2.dilate(mask_L, kernel)
            mask_R = cv2.dilate(mask_R, kernel)

        # Render Annotated Visualization
        preview_img = draw_annotated_results(
            raw_bgr,
            mask_L,
            mask_R,
            box_left,
            box_right,
            measurement_res=compute_adaptive_diastema_measurement(mask_L, mask_R, box_left, box_right)
        )

        st.image(cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB), caption="Interactive Tooth Mask Annotation Preview", use_container_width=True)

        # Save Verified Annotation Button
        if st.button("💾 Verify & Save Annotation To Repository", type="primary"):
            saved_paths = SAM2AnnotationAssistant.save_verified_annotation(
                PROJECT_ROOT / "data",
                image_path.name,
                mask_L,
                mask_R,
                box_left,
                box_right,
                metadata={"orig_size": (w, h), "source": "SAM2 Assistant"}
            )
            st.success(f"✅ Verified annotation saved successfully!")
            st.json(saved_paths)

    # -------------------------------------------------------------------------
    # TAB 2: DIASTEMA MEASUREMENT DASHBOARD & PREPROCESSING
    # -------------------------------------------------------------------------
    with tab_dashboard:
        st.subheader("Step 1 Preprocessing & Measurement Engine Pipeline")

        c_top1, c_top2 = st.columns([1, 1])
        with c_top1:
            sel_dash_img = st.selectbox("Select Test Image:", list(img_options.keys()), key="dash_select")
            dash_img_path = img_options[sel_dash_img]

            # Check if ground truth measurement exists for this file
            gt_row = None
            if not gt_df.empty:
                match = gt_df[gt_df["image_id"] == dash_img_path.stem]
                if not match.empty:
                    gt_row = match.iloc[0]

            if gt_row is not None:
                st.success(f"🎯 **Ground-Truth Measurement:** {gt_row['ground_truth_gap_mm']:.2f} mm")
            else:
                st.info("Unlabelled image (no ground-truth mm label)")

        with c_top2:
            st.write("**Preprocessing Settings (Step 1):**")
            p_clahe = st.checkbox("Apply LAB CLAHE Contrast Enhancement", value=True, key="p_clahe")
            p_denoise = st.checkbox("Apply Bilateral Noise Reduction", value=True, key="p_denoise")
            p_scale = st.number_input("Pixel-to-mm Calibration Scale (mm/px)", value=0.05, format="%.4f", key="p_scale")

        raw_dash_bgr = cv2.imread(str(dash_img_path))
        dh_raw, dw_raw = raw_dash_bgr.shape[:2]
        processed_bgr, meta = preprocess_intraoral_image(
            raw_dash_bgr,
            target_size=(dw_raw, dh_raw),
            apply_clahe=p_clahe,
            apply_denoise=p_denoise
        )

        # Load existing verified annotation if present, else check pseudo-labels folder, else use default prompt boxes
        ann_json_path = PROJECT_ROOT / "data" / "annotations" / "detection" / f"{dash_img_path.stem}_annotation.json"
        pseudo_json_path = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels" / f"{dash_img_path.stem}_annotation.json"
        
        if ann_json_path.exists():
            with open(ann_json_path, "r") as f:
                ann_data = json.load(f)
            b_left = tuple(ann_data["box_left"])
            b_right = tuple(ann_data["box_right"])
            mask_l_path = PROJECT_ROOT / "data" / "annotations" / "segmentation" / ann_data["mask_left_file"]
            mask_r_path = PROJECT_ROOT / "data" / "annotations" / "segmentation" / ann_data["mask_right_file"]
            m_left = cv2.imread(str(mask_l_path), cv2.IMREAD_GRAYSCALE) if mask_l_path.exists() else None
            m_right = cv2.imread(str(mask_r_path), cv2.IMREAD_GRAYSCALE) if mask_r_path.exists() else None
        elif pseudo_json_path.exists():
            with open(pseudo_json_path, "r") as f:
                ann_data = json.load(f)
            b_left = tuple(ann_data["box_left"])
            b_right = tuple(ann_data["box_right"])
            mask_l_path = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels" / ann_data["mask_left_file"]
            mask_r_path = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels" / ann_data["mask_right_file"]
            m_left = cv2.imread(str(mask_l_path), cv2.IMREAD_GRAYSCALE) if mask_l_path.exists() else None
            m_right = cv2.imread(str(mask_r_path), cv2.IMREAD_GRAYSCALE) if mask_r_path.exists() else None
        else:
            dh, dw = raw_dash_bgr.shape[:2]
            b_left = (dw * 0.15, dh * 0.15, dw * 0.45, dh * 0.85)
            b_right = (dw * 0.55, dh * 0.15, dw * 0.85, dh * 0.85)
            m_left = sam2_assistant.generate_mask_from_box(raw_dash_bgr, b_left)
            m_right = sam2_assistant.generate_mask_from_box(raw_dash_bgr, b_right)

        # Calculate Measurements
        meas_res = compute_adaptive_diastema_measurement(m_left, m_right, b_left, b_right)
        calibrator = PixelToMMCalibrator(scale_mm_per_px=p_scale)
        calib_res = calibrator.convert_px_to_mm(meas_res["distance_px"])

        annotated_dash_bgr = draw_annotated_results(
            processed_bgr,
            m_left,
            m_right,
            b_left,
            b_right,
            measurement_res=meas_res,
            calibration_res=calib_res
        )

        c_vis1, c_vis2 = st.columns([1.2, 1])
        with c_vis1:
            st.image(cv2.cvtColor(annotated_dash_bgr, cv2.COLOR_BGR2RGB), caption="Preprocessed Image + Fused Diastema Measurement", use_container_width=True)

        with c_vis2:
            st.markdown("### Measurement Results & Error Evaluation")
            st.metric("Proposed Gap (mm)", f"{calib_res['distance_mm']:.2f} mm" if calib_res['is_calibrated'] else f"{meas_res['distance_px']:.1f} px")

            if gt_row is not None:
                gt_val = gt_row["ground_truth_gap_mm"]
                pred_val = calib_res["distance_mm"]
                abs_err = abs(pred_val - gt_val)
                rel_err = (abs_err / gt_val) * 100.0 if gt_val > 0 else 0.0

                st.markdown(f"""
                <div class="status-box">
                    <b>Ground-Truth Case Evaluation:</b><br>
                    • Ground Truth: <b>{gt_val:.2f} mm</b><br>
                    • Model Prediction: <b>{pred_val:.2f} mm</b><br>
                    • Absolute Error: <b>{abs_err:.2f} mm</b><br>
                    • Relative Error: <b>{rel_err:.1f}%</b>
                </div>
                """, unsafe_allow_html=True)

            st.write("**Comparison of Gap Measurement Algorithms:**")
            all_m = meas_res["all_metrics"]
            m_table = [
                {"Algorithm": "Baseline Box Subtraction (x2 - x1)", "Pixels": f"{all_m['baseline_px']:.1f} px", "Millimeters": f"{all_m['baseline_px']*p_scale:.2f} mm"},
                {"Algorithm": "Minimum Boundary Distance (D_min)", "Pixels": f"{all_m['d_min_px']:.1f} px", "Millimeters": f"{all_m['d_min_px']*p_scale:.2f} mm"},
                {"Algorithm": "Perpendicular Distance (D_perp)", "Pixels": f"{all_m['d_perp_px']:.1f} px", "Millimeters": f"{all_m['d_perp_px']*p_scale:.2f} mm"},
                {"Algorithm": "Robust Multi-Point Median (D_median)", "Pixels": f"{all_m['d_median_px']:.1f} px", "Millimeters": f"{all_m['d_median_px']*p_scale:.2f} mm"},
                {"Algorithm": "⭐ Proposed Adaptive Distance (D_adaptive)", "Pixels": f"{all_m['d_adaptive_px']:.1f} px", "Millimeters": f"{all_m['d_adaptive_px']*p_scale:.2f} mm"}
            ]
            st.table(m_table)

    # -------------------------------------------------------------------------
    # TAB 3: ANNOTATION AUDIT REPORT
    # -------------------------------------------------------------------------
    with tab_report:
        st.subheader("Repository Tooth Mask Annotation Audit & Summary")

        det_ann_dir = PROJECT_ROOT / "data" / "annotations" / "detection"
        seg_ann_dir = PROJECT_ROOT / "data" / "annotations" / "segmentation"
        pseudo_ann_dir = PROJECT_ROOT / "data" / "annotations" / "pseudo_labels"

        json_files = list(det_ann_dir.glob("*.json")) if det_ann_dir.exists() else []
        mask_files = list(seg_ann_dir.glob("*.png")) if seg_ann_dir.exists() else []
        pseudo_json_files = list(pseudo_ann_dir.glob("*.json")) if pseudo_ann_dir.exists() else []
        pseudo_mask_files = list(pseudo_ann_dir.glob("*.png")) if pseudo_ann_dir.exists() else []

        st.write(f"• **Verified Manually Annotations (JSON Metadata):** {len(json_files)}")
        st.write(f"• **Verified Manually Tooth Masks (PNG):** {len(mask_files)}")
        st.write(f"• **Auto-Generated Pseudo-Labels (JSON Metadata):** {len(pseudo_json_files)}")
        st.write(f"• **Auto-Generated Pseudo-Label Masks (PNG):** {len(pseudo_mask_files)}")

        st.markdown("### Manually Verified Annotations")
        if json_files:
            ann_records = []
            for jf in json_files:
                with open(jf, "r") as f:
                    d = json.load(f)
                ann_records.append({
                    "Image Name": d.get("image_name"),
                    "Left Box": d.get("box_left"),
                    "Right Box": d.get("box_right"),
                    "Status": d.get("status")
                })
            st.table(ann_records)
        else:
            st.info("No manually verified annotations yet. Use Tab 1 to verify and save annotations.")

        st.markdown("### Auto-Generated Pseudo-Labels")
        if pseudo_json_files:
            pseudo_records = []
            for pjf in pseudo_json_files:
                with open(pjf, "r") as f:
                    pd_data = json.load(f)
                pseudo_records.append({
                    "Image Name": pd_data.get("image_name"),
                    "Left Box": pd_data.get("box_left"),
                    "Right Box": pd_data.get("box_right"),
                    "Status": pd_data.get("status", "pseudo_labelled")
                })
            st.table(pseudo_records)


if __name__ == "__main__":
    main()
