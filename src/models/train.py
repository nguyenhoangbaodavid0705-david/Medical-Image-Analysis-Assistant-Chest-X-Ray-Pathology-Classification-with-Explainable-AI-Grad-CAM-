import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import numpy as np

from src.models.architecture import MedicalXRayClassifier

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    
    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        # Mixed Precision giúp tiết kiệm VRAM và tăng tốc trên Colab GPU
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        
    return running_loss / len(dataloader.dataset)

@torch.no_grad()
def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in tqdm(dataloader, desc="Validation", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        probs = torch.softmax(outputs, dim=1)[:, 1] # Lấy xác suất lớp bệnh (class 1)
        running_loss += loss.item() * images.size(0)
        
        all_preds.extend(probs.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    val_loss = running_loss / len(dataloader.dataset)
    val_auc = roc_auc_score(all_labels, all_preds)
    return val_loss, val_auc

def run_training(train_loader, val_loader, num_classes=2, epochs=15, lr=1e-4, save_path="weights/best_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    model = MedicalXRayClassifier(num_classes=num_classes, pretrained=True).to(device)
    
    # Trọng số xử lý mất cân bằng dữ liệu (tăng phạt nếu đoán sai ca bệnh)
    class_weights = torch.tensor([1.0, 2.0]).to(device) 
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    best_auc = 0.0
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_auc = validate(model, val_loader, criterion, device)
        scheduler.step()

        print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), save_path)
            print(f"--> Đã lưu mô hình tốt nhất mới (AUC: {best_auc:.4f})")
