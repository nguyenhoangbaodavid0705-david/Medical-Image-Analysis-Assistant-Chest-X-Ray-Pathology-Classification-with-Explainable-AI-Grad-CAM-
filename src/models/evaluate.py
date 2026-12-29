import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    roc_auc_score, f1_score, recall_score
)

@torch.no_grad()
def evaluate_model(model, test_loader, device, class_names=["Normal", "Pathology"], save_cm_path="confusion_matrix.png"):
    model.eval()
    all_preds, all_probs, all_labels = [], [], []

    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_probs.extend(probs[:, 1].cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    # Tính các chỉ số y khoa
    cm = confusion_matrix(all_labels, all_preds)
    tn, fp, fn, tp = cm.ravel()
    
    sensitivity = tp / (tp + fn + 1e-8) # Độ nhạy (khả năng phát hiện đúng người bệnh)
    specificity = tn / (tn + fp + 1e-8) # Độ đặc hiệu (khả năng nhận diện đúng người khỏe)
    f1 = f1_score(all_labels, all_preds)
    auc = roc_auc_score(all_labels, all_probs)

    print("=== KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST ===")
    print(f"AUC-ROC     : {auc:.4f}")
    print(f"Sensitivity : {sensitivity:.4f} (Recall)")
    print(f"Specificity : {specificity:.4f}")
    print(f"F1-Score    : {f1:.4f}")
    print("\nChi tiết từng lớp:\n", classification_report(all_labels, all_preds, target_names=class_names))

    # Vẽ và lưu biểu đồ Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Dự đoán (Predicted)")
    plt.ylabel("Thực tế (Actual)")
    plt.title("Confusion Matrix - Chest X-Ray")
    plt.tight_layout()
    plt.savefig(save_cm_path, dpi=300)
    print(f"Đã lưu biểu đồ Confusion Matrix tại: {save_cm_path}")
