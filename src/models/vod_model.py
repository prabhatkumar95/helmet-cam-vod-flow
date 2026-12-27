from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO


class FlowEncoder(nn.Module):
    """Lightweight CNN encoder for 2-channel dense optical flow (u, v)."""

    def __init__(self, in_channels: int = 2, out_channels: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VODFusionModel(nn.Module):
    """
    Two-stream baseline fusing YOLOv8 spatial backbone features (P5/SPPF)
    with a CNN optical flow encoder for binary frame-level VOD classification.
    """

    def __init__(
        self,
        yolo_model_name: Optional[str] = None,
        num_classes: int = 2,
        freeze_backbone: bool = True,
        dropout: float = 0.2,
        use_optical_flow: bool = True,
        flow_channels: int = 128,
    ):
        super().__init__()
        self.use_optical_flow = use_optical_flow

        if yolo_model_name is None:
            default_weights = Path(__file__).resolve().parents[2] / "data" / "yolov8n.pt"
            yolo_model_name = str(default_weights) if default_weights.exists() else "yolov8n.pt"

        # YOLOv8 DetectionModel stores backbone layers in .model[:10] (ends at SPPF, P5)
        full_yolo = YOLO(yolo_model_name).model
        self.spatial_backbone = nn.Sequential(*list(full_yolo.model[:10]))

        if freeze_backbone:
            for p in self.spatial_backbone.parameters():
                p.requires_grad = False

        # Infer backbone output channel count dynamically (256 for yolov8n)
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            spatial_out_ch = self.spatial_backbone(dummy).shape[1]

        if self.use_optical_flow:
            self.motion_backbone = FlowEncoder(in_channels=2, out_channels=flow_channels)
            fusion_in_ch = spatial_out_ch + flow_channels
        else:
            self.motion_backbone = None
            fusion_in_ch = spatial_out_ch

        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in_ch, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, rgb: torch.Tensor, flow: Optional[torch.Tensor] = None) -> torch.Tensor:
        s_feat = self.spatial_backbone(rgb)

        if self.use_optical_flow:
            if flow is None:
                raise ValueError("flow tensor is required when use_optical_flow=True")
            m_feat = self.motion_backbone(flow)
            if m_feat.shape[-2:] != s_feat.shape[-2:]:
                m_feat = F.interpolate(
                    m_feat, size=s_feat.shape[-2:], mode="bilinear", align_corners=False
                )
            fused = torch.cat([s_feat, m_feat], dim=1)
        else:
            fused = s_feat

        fused = self.fusion(fused)
        return self.classifier(fused)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = VODFusionModel().to(device)
    dummy_rgb = torch.randn(2, 3, 640, 640, device=device)
    dummy_flow = torch.randn(2, 2, 640, 640, device=device)
    out = model(dummy_rgb, dummy_flow)
    print(f"Device: {device} | Output shape: {out.shape}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Params: {trainable:,} trainable / {total:,} total")
