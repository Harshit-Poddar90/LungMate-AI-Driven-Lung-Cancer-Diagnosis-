"""LungMate hybrid backbone (paper Sec. II-C, Fig. 2).

Two pretrained encoders look at the same CT slice:

* EfficientNet-B3 (CNN) extracts local texture and edge features.
* Swin Transformer (Swin-T) adds global context through shifted-window self-attention.

CBAM re-weights the CNN features channel-wise, then spatially. The CNN and Swin features are then
concatenated and fused by a fully connected layer applied at every pixel (a 1x1 convolution),
followed by Dropout(0.2). This happens at three scales (strides 8/16/32), so the module is a
drop-in replacement for the YOLOv11s backbone outputs P3/P4/P5. The YOLOv11s neck and detection
head consume them unchanged (see configs/yolo11s-hybrid.yaml).
"""

import timm
import torch
from torch import nn
from ultralytics.nn.modules import CBAM, Conv


class HybridBackbone(nn.Module):
    """EfficientNet-B3 + Swin-T + CBAM backbone that returns fused [P3, P4, P5] feature maps."""

    def __init__(self, out_channels=(256, 256, 512), dropout=0.2, pretrained=True):
        super().__init__()
        # out_indices pick the stride-8/16/32 stages of each network: CNN channels 48/136/384,
        # Swin channels 192/384/768. ImageNet weights are loaded here, inside the module, so they
        # survive Ultralytics rebuilding the model from its YAML when training starts.
        self.cnn = timm.create_model("efficientnet_b3", pretrained=pretrained, features_only=True, out_indices=(2, 3, 4))
        self.swin = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3),
            img_size=640,
            strict_img_size=False,  # pads to the window size, so any input divisible by 32 works
        )
        # On GPUs under 32 GB, recompute the encoders' activations during the backward pass instead of
        # storing them. Same gradients, about 10% slower, and batch 8 fits in 6 GB (11+ GB without it).
        # Larger GPUs, like the cluster's, train at the paper's batch 16 without it.
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 32 * 2**30:
            for net in (self.cnn, self.swin):
                net.set_grad_checkpointing(True)
        c_cnn, c_swin = self.cnn.feature_info.channels(), self.swin.feature_info.channels()
        self.cbam = nn.ModuleList(CBAM(c) for c in c_cnn)
        self.fuse = nn.ModuleList(Conv(a + b, c, k=1) for a, b, c in zip(c_cnn, c_swin, out_channels))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        local = self.cnn(x)
        context = [f.permute(0, 3, 1, 2) for f in self.swin(x)]  # timm returns Swin features as NHWC
        return [
            self.drop(fuse(torch.cat([cbam(a), b], dim=1)))
            for a, b, cbam, fuse in zip(local, context, self.cbam, self.fuse)
        ]
