import os
import sys
import cv2
import torch
import numpy as np
import streamlit as st
from PIL import Image
from torchvision import transforms

# Đảm bảo import được thư mục src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.architecture import MedicalXRayClassifier
from src.utils.gradcam import generate_gradcam

st.set_page_config(page_title="AI Phân Tích Ảnh Y Khoa", page_icon="🩺", layout="wide")

st.title("🩺 Hệ Thống Hỗ Trợ Sàng Lọc Ảnh X-Quang Ngực (Grad-CAM)")
st.warning("⚠️ **Lưu ý y khoa:** Ứng dụng chỉ phục vụ mục đích nghiên cứu học thuật, không thay thế chẩn đoán của bác sĩ chuyên khoa.")

# 1. Tiền xử lý CLAHE làm rõ vùng tổn thương phổi
def apply_clahe(pil_image):
    img_np = np.array(pil_image.convert("L"))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(img_np)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

# 2. Load mô hình (Cache để chạy mượt trên Web)
@st.cache_resource
def load_trained_model(weights_path="weights/best_model.pth"):
    device = torch.device("cpu") # Streamlit Cloud dùng CPU
    model = MedicalXRayClassifier(num_classes=2, pretrained=False)
    
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        status = "loaded"
    else:
        # Chạy chế độ demo nếu chưa upload file best_model.pth
        model = MedicalXRayClassifier(num_classes=2, pretrained=True)
        status = "demo"
        
    model.eval()
    return model, status

model, model_status = load_trained_model()

if model_status == "demo":
    st.info("ℹ️ Hệ thống đang chạy ở **Chế độ Demo giao diện** (chưa tìm thấy file `weights/best_model.pth`).")

# 3. Giao diện tải ảnh và suy luận
uploaded_file = st.file_uploader("Tải lên phim chụp X-quang ngực (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    raw_image = Image.open(uploaded_file).convert("RGB")
    
    # Tiền xử lý ảnh
    clahe_rgb = apply_clahe(raw_image)
    resized_rgb = cv2.resize(clahe_rgb, (224, 224))
    rgb_float = np.float32(resized_rgb) / 255.0

    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = preprocess(resized_rgb).unsqueeze(0)

    if st.button("🔍 Phân tích hình ảnh", type="primary"):
        with st.spinner("Đang trích xuất đặc trưng và tạo bản đồ nhiệt Grad-CAM..."):
            # Dự đoán xác suất
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)[0].numpy()

            pred_idx = int(np.argmax(probs))
            labels = ["Bình thường (Normal)", "Phát hiện bất thường (Pathology)"]
            
            # Tạo ảnh Grad-CAM
            cam_image = generate_gradcam(model, input_tensor, rgb_float, target_class=pred_idx)

        # Hiển thị kết quả trực quan 3 cột
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("1. Ảnh X-quang gốc")
            st.image(raw_image, use_container_width=True)
        with col2:
            st.subheader("2. Tăng tương phản (CLAHE)")
            st.image(clahe_rgb, use_container_width=True)
        with col3:
            st.subheader("3. Vùng AI chú ý (Grad-CAM)")
            st.image(cam_image, use_container_width=True)

        # Bảng hiển thị xác suất
        st.divider()
        st.subheader("📊 Kết quả phân tích định lượng")
        if pred_idx == 1:
            st.error(f"**Kết luận sơ bộ:** {labels[1]} — Độ tin cậy: **{probs[1]*100:.2f}%**")
        else:
            st.success(f"**Kết luận sơ bộ:** {labels[0]} — Độ tin cậy: **{probs[0]*100:.2f}%**")
        
        st.progress(float(probs[1]), text=f"Xác suất có dấu hiệu bệnh lý: {probs[1]*100:.2f}%")
