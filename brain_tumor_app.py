"""
Brain Tumor Detection and Segmentation Web Application
=======================================================
"""

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import SimpleITK as sitk
from radiomics import featureextractor
import pandas as pd
import io
import sys
import os
from datetime import datetime
import json

# Relative import for unified report generator
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from report_generator import generate_report

# ============================================================================
# Configuration and Constants
# ============================================================================

BASE_DIR = r"D:\New start"
DETECTION_MODEL_PATH = os.path.join(BASE_DIR, "MRI 3", "MYModel.h5")
SEGMENTATION_MODEL_PATH = os.path.join(BASE_DIR, "MRI 3", "segment .h5")

DETECTION_IMAGE_SIZE = (150, 150)
SEGMENTATION_IMAGE_SIZE = (256, 256)
TEMP_IMAGE_PATH = "temp_analysis.png"

TUMOR_CLASS_LABELS = ["glioma_tumor", "no_tumor", "meningioma_tumor", "pituitary_tumor"]
TUMOR_DISPLAY_NAMES = {
    "glioma_tumor": "Glioma Tumor",
    "meningioma_tumor": "Meningioma Tumor",
    "pituitary_tumor": "Pituitary Tumor",
    "no_tumor": "No Tumor",
}

TREATMENT_RECOMMENDATIONS = {
    "Glioma Tumor": "Gliomas require multimodal treatment including surgery, radiation therapy, and chemotherapy. Immediate consultation with a neuro-oncologist is recommended.",
    "Meningioma Tumor": "Meningiomas are often benign and may require surgical removal. Regular monitoring with MRI is essential. Consult with a neurosurgeon.",
    "Pituitary Tumor": "Pituitary tumors may require surgery or medication depending on size and hormone effects. Consultation with an endocrinologist and neurosurgeon is recommended.",
    "No Tumor": "No tumor detected. Continue regular screening as recommended by your physician.",
}

# ============================================================================
# Model Loading Functions
# ============================================================================

@st.cache_resource
def load_models():
    try:
        det = keras.models.load_model(DETECTION_MODEL_PATH, compile=False)
        seg = keras.models.load_model(SEGMENTATION_MODEL_PATH, compile=False)
        return det, seg
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None

# ============================================================================
# Image Processing Functions
# ============================================================================

def preprocess_for_models(image):
    if image.mode != "RGB":
        image = image.convert("RGB")
    img_array = np.array(image, dtype=np.float32)

    # Detection: 150x150x3 — NO /255 (model rescales internally)
    det_resized = cv2.resize(img_array, (150, 150),
                             interpolation=cv2.INTER_AREA)
    det_img = det_resized  # raw 0-255 values

    # Segmentation: 256x256x1 grayscale
    gray = cv2.cvtColor(img_array.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    seg_resized = cv2.resize(gray, (256, 256),
                             interpolation=cv2.INTER_AREA)
    seg_img = np.expand_dims(
        seg_resized.astype(np.float32) / 255.0, axis=-1)

    # Visualization: 256x256x3
    vis_resized = cv2.resize(img_array, (256, 256),
                             interpolation=cv2.INTER_AREA)
    vis_img = vis_resized.astype(np.float32) / 255.0

    return det_img, seg_img, vis_img

def segment_tumor(image, model):
    img_batch = np.expand_dims(image, axis=0)
    mask_pred = model.predict(img_batch, verbose=0)
    mask = mask_pred[0]
    mask_binary = (mask > 0.5).astype(np.uint8)
    if len(mask_binary.shape) > 2:
        mask_binary = mask_binary[:, :, 0]
    return mask_binary

def overlay_mask(image, mask):
    img_uint8 = (image * 255).astype(np.uint8)
    colored_mask = np.zeros_like(img_uint8)
    colored_mask[mask > 0] = (255, 0, 0) # Red
    overlayed = cv2.addWeighted(img_uint8, 1, colored_mask, 0.6, 0)
    
    if np.any(mask > 0):
        ys, xs = np.where(mask > 0)
        cv2.rectangle(overlayed, (xs.min(), ys.min()), (xs.max(), ys.max()), (0, 255, 0), 2)
    
    return overlayed.astype(np.float32) / 255.0

def extract_radiomics_features(image_array, mask_array):
    try:
        image_gray = (image_array[:,:,0] * 255).astype(np.uint8) if len(image_array.shape) == 3 else (image_array * 255).astype(np.uint8)
        sitk_image = sitk.GetImageFromArray(image_gray.astype(np.float32))
        sitk_mask = sitk.GetImageFromArray(mask_array.astype(np.uint8))
        extractor = featureextractor.RadiomicsFeatureExtractor()
        extractor.settings['resampledPixelSpacing'] = None
        extractor.settings['correctMask'] = True
        features = extractor.execute(sitk_image, sitk_mask)
        return {k: v for k, v in features.items() if not k.startswith('diagnostics_')}
    except:
        return {}

def calculate_tumor_size(mask_array):
    tumor_pixels = np.sum(mask_array > 0)
    area_mm2 = tumor_pixels * 1.0 # Simple 1:1 ratio for mock
    max_diameter_mm = 0
    perimeter_mm = 0
    contours, _ = cv2.findContours(mask_array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        perimeter_mm = cv2.arcLength(cnt, True)
        (x, y), radius = cv2.minEnclosingCircle(cnt)
        max_diameter_mm = 2 * radius
    return {'area_mm2': area_mm2, 'perimeter_mm': perimeter_mm, 'max_diameter_mm': max_diameter_mm, 'pixel_count': tumor_pixels}

# ============================================================================
# Main App
# ============================================================================

def main():
    st.set_page_config(page_title="Brain Tumor Analysis", page_icon="🧠", layout="wide")
    st.title("🧠 Brain Tumor Detection & Analysis")
    
    det_model, seg_model = load_models()
    if det_model is None or seg_model is None:
        st.stop()
    
    uploaded_file = st.file_uploader("Upload Brain MRI", type=["jpg", "png", "dcm"])
    
    if uploaded_file:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Patient Info")
            p_name = st.text_input("Name", "Aymen")
            p_age = st.number_input("Age", 30)
            p_gender = st.selectbox("Gender", ["Male", "Female"])
            p_id = st.text_input("Study ID", f"MRI-{datetime.now().strftime('%Y%m%d%H%M')}")
            
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)
            
        if st.button("🔍 Run Analysis", type="primary"):
            with st.spinner("Analyzing..."):
                det_img, seg_img, vis_img = preprocess_for_models(image)
                
                # Classification
                preds = det_model.predict(np.expand_dims(det_img, axis=0), verbose=0)
                class_probs = preds[0][0] if isinstance(preds, list) else preds[0]
                tumor_idx = int(np.argmax(class_probs))
                confidence = float(class_probs[tumor_idx])
                tumor_label = TUMOR_CLASS_LABELS[tumor_idx]
                tumor_type = TUMOR_DISPLAY_NAMES.get(tumor_label, "Tumor present")
                
                if tumor_label == "no_tumor":
                    mask = np.zeros(SEGMENTATION_IMAGE_SIZE, dtype=np.uint8)
                    tumor_size = calculate_tumor_size(mask)
                    radiomics_features = {}
                    final_vis = vis_img
                else:
                    mask = segment_tumor(seg_img, seg_model)
                    tumor_size = calculate_tumor_size(mask)
                    radiomics_features = extract_radiomics_features(vis_img, mask)
                    final_vis = overlay_mask(vis_img, mask)
                
                with col2:
                    st.subheader("Analysis Results")
                    st.image(final_vis, use_container_width=True)
                    st.metric("Tumor Type", tumor_type)
                    st.metric("Max Diameter", f"{tumor_size['max_diameter_mm']:.1f} mm")
                
                # Report Generation
                cv2.imwrite(TEMP_IMAGE_PATH, cv2.cvtColor((final_vis*255).astype(np.uint8), cv2.COLOR_RGB2BGR))
                generate_report(
                    report_type="brain_tumor",
                    output_path="medical_report.pdf",
                    image_with_results_path=TEMP_IMAGE_PATH,
                    tumor_type=tumor_type,
                    tumor_size=tumor_size,
                    radiomics_features=radiomics_features,
                    confidence=confidence,
                    patient_info={'name': p_name, 'age': p_age, 'gender': p_gender, 'study_id': p_id, 'study_date': datetime.now().strftime('%d %b %Y')}
                )
                
                # --- BRIDGE LOGIC (Auto-save for Chat) ---
                try:
                    bridge_data = {
                        "report_type": "brain_tumor",
                        "generated_at": datetime.now().isoformat(),
                        "patient_info": {"name": p_name, "age": p_age, "gender": p_gender, "study_id": p_id},
                        "findings": {
                            "tumor_type": tumor_type,
                            "max_diameter_mm": round(tumor_size['max_diameter_mm'], 2),
                            "area_mm2": round(tumor_size['area_mm2'], 2),
                            "confidence": round(confidence * 100, 2)
                        },
                        "radiomics": {k.replace('original_', ''): v for k, v in radiomics_features.items() if isinstance(v, (int, float))}
                    }
                    results_dir = os.path.join(BASE_DIR, "results")
                    os.makedirs(results_dir, exist_ok=True)
                    with open(os.path.join(results_dir, "latest_brain.json"), "w") as jf:
                        json.dump(bridge_data, jf, indent=4)
                    st.success("✅ Analysis synchronized with AI Assistant.")
                except Exception as e:
                    st.warning(f"⚠️ Sync failed: {e}")

                with open("medical_report.pdf", "rb") as f:
                    st.download_button("📥 Download Report", f, "report.pdf", "application/pdf")

                # Chat Link
                st.markdown("---")
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.write("### 💬 Need to discuss these findings?")
                with c2:
                    st.link_button("Discuss with MediAssist AI", "http://localhost:8503", type="primary")

if __name__ == "__main__":
    main()
