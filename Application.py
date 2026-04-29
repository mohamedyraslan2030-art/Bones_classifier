import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np


# --- 1. إعداد الصفحة ---
st.set_page_config(page_title="Bone Fracture Detection", page_icon="🦴", layout="wide")

# --- 2. تحميل الموديلات والبيانات ---
@st.cache_resource
def load_data():
    try:
        # تحميل الموديلات (VGG16 و Custom CNN)
        vgg = tf.keras.models.load_model("Bones_VGG16.keras", compile=False)
        cnn = tf.keras.models.load_model("Bones_CNN.keras", compile=False)
        
        # تحميل التصنيفات
        labels = np.load("labels.npy", allow_pickle=True)
        return vgg, cnn, labels
    except Exception as e:
        st.error(f"⚠️ Error loading project files: {e}")
        return None, None, None

vgg_model, cnn_model, labels = load_data()

# --- 3. واجهة المستخدم ---
st.markdown("<h1 style='text-align: center;'>🦴 Bone Fracture Detection System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>An AI-powered system for detecting bone fractures from X-ray images.</p>", unsafe_allow_html=True)

# تقسيم الشاشة
col_ctrl, col_view = st.columns([1, 2])

with col_ctrl:
    st.subheader("🛠️ Settings")
    model_option = st.radio("Choose Model:", ["VGG16", "Custom CNN"])
    uploaded_file = st.file_uploader("Upload X-Ray Image", type=["jpg", "png", "jpeg"])

if uploaded_file and labels is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    with col_view:
        if st.button("Start Diagnosis 🔍"):
            # معالجة الصورة
            img_prep = image.resize((224, 224))
            img_arr = np.array(img_prep) / 255.0
            img_arr = np.expand_dims(img_arr, axis=0)

            # اختيار الموديل
            active_model = vgg_model if model_option == "VGG16" else cnn_model
            
            with st.spinner("Analyzing image..."):
                preds = active_model.predict(img_arr, verbose=0)
                idx = np.argmax(preds[0])
                conf = np.max(preds[0]) * 100

            st.markdown("---")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                status_color = "red" if "Fractured" in labels[idx] else "green"
                st.markdown(f"### Diagnosis: \n <h2 style='color:{status_color}'>{labels[idx]}</h2>", unsafe_allow_html=True)
                st.metric("Confidence Score", f"{conf:.2f}%")
            
            with res_col2:
                st.image(image, caption="Analyzed X-Ray", use_container_width=True)

# --- 4. التوقيع الإضافي (Footer) ---
st.markdown("<br><br><hr>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align: center; color: #888; font-style: italic;'>"
    "Prepared by Engineer <span style='color: red; font-weight: bold;'>Mohamed Youssef Raslan</span>"
    "</p>", 
    unsafe_allow_html=True
)

# الشريط الجانبي
st.sidebar.markdown("### 📊 Model Info")
st.sidebar.info(f"""
- **VGG16 Accuracy:** 99.62%
- **Custom CNN Accuracy:** 99.17%
""")