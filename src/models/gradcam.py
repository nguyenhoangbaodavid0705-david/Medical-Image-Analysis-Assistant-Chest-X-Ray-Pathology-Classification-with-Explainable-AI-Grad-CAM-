import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

def generate_gradcam(model, input_tensor, original_rgb_img, target_class=None):
    """
    model: Mô hình MedicalXRayClassifier đã load weights
    input_tensor: Tensor kích thước (1, 3, 224, 224) đã chuẩn hóa
    original_rgb_img: Ảnh gốc numpy array (224, 224, 3) giá trị chuẩn hóa về [0, 1]
    """
    target_layers = model.get_target_layer()
    cam = GradCAM(model=model, target_layers=target_layers)

    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None
    
    # Sinh mặt nạ Grad-CAM
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
    
    # Chồng bản đồ nhiệt lên ảnh X-quang gốc
    visualization = show_cam_on_image(original_rgb_img, grayscale_cam, use_rgb=True)
    return visualization
