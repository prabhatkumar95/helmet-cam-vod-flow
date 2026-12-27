import torch
import torch.nn as nn
from ultralytics import YOLO

class FlowEncoder(nn.Module):
    """
    Simple encoder for 2-channel optical flow.
    """
    def __init__(self, in_channels=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        return x

class VODFusionModel(nn.Module):
    """
    Experimental model fusing spatial (RGB) and temporal (Flow) features.
    """
    def __init__(self, yolo_model_name='yolov8n.pt'):
        super().__init__()
        # Load pre-trained YOLOv8 as the spatial backbone
        # Note: We might need to extract specific layers from the backbone
        self.spatial_backbone = YOLO(yolo_model_name).model.backbone
        
        # Motion backbone for flow
        self.motion_backbone = FlowEncoder(in_channels=2)
        
        # Fusion layer (placeholder logic)
        # Assuming we fuse at a specific feature map resolution
        self.fusion_conv = nn.Conv2d(128 + 256, 256, kernel_size=1) 
        
        # Final detection head (This would ideally be the YOLO head)
        # For now, this is a simplified structure
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 2) # Example: Binary classification (Vulnerable vs Non-vulnerable)
        )

    def forward(self, rgb, flow):
        # 1. Spatial features
        # YOLOv8 backbone returns a list of feature maps
        spatial_feats = self.spatial_backbone(rgb)
        # Let's assume we take a middle layer (e.g., index 4)
        s_feat = spatial_feats[4] if isinstance(spatial_feats, list) else spatial_feats
        
        # 2. Motion features
        m_feat = self.motion_backbone(flow)
        
        # 3. Resize motion feature to match spatial if necessary
        if m_feat.shape[-2:] != s_feat.shape[-2:]:
            m_feat = nn.functional.interpolate(m_feat, size=s_feat.shape[-2:], mode='bilinear', align_corners=False)
            
        # 4. Fusion
        fused = torch.cat([s_feat, m_feat], dim=1)
        fused = self.fusion_conv(fused)
        
        # 5. Output
        out = self.classifier(fused)
        return out

if __name__ == "__main__":
    # Test with dummy data
    model = VODFusionModel()
    dummy_rgb = torch.randn(1, 3, 640, 640)
    dummy_flow = torch.randn(1, 2, 640, 640)
    
    try:
        output = model(dummy_rgb, dummy_flow)
        print(f"Output shape: {output.shape}")
    except Exception as e:
        print(f"Error during forward pass: {e}")
        # Note: YOLOv8 backbone returns a complex list/dict, 
        # actual extraction needs more surgical precision.
