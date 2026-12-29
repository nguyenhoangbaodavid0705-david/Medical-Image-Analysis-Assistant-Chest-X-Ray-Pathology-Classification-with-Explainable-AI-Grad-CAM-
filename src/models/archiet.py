import torch
import torch.nn as nn
import timm

class MedicalXRayClassifier(nn.Module):
    def __init__(self, model_name="densenet121", num_classes=2, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained, 
            num_classes=num_classes
        )

    def forward(self, x):
        return self.backbone(x)

    def get_target_layer(self):
        # Trả về lớp tích chập cuối cùng của DenseNet-121 phục vụ Grad-CAM
        return [self.backbone.features[-1]]
