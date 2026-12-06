"""Three monocular metric-depth models behind one interface.

    model = build(name, device)
    depth_m = model.predict(rgb_uint8_HxWx3, K_3x3)   # float32 HxW, meters, original resolution

Each wrapper handles its own resizing / focal-length conversion, so the rest
of the pipeline never needs to know model details.
"""
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class DA3Metric:
    """Depth Anything 3 - DA3METRIC-LARGE (the original proposal's model).
    Output is canonical depth for a 300-px focal camera:
        metric = output * focal_px / 300   (focal at the *processed* resolution)
    """
    def __init__(self, device):
        from depth_anything_3.api import DepthAnything3
        self.m = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE").to(device).eval()

    @torch.inference_mode()
    def predict(self, rgb, K):
        H, W = rgb.shape[:2]
        pred = self.m.inference([Image.fromarray(rgb)])
        d = np.asarray(pred.depth[0], dtype=np.float32)        # processed resolution
        ph, pw = d.shape
        fx_proc = K[0, 0] * pw / W
        d = d * fx_proc / 300.0
        return cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR)


class DAV2MetricOutdoor:
    """Depth Anything V2 Metric (Outdoor, Large) - fine-tuned on Virtual KITTI 2,
    outputs meters directly; does not take intrinsics."""
    NAME = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"

    def __init__(self, device):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.device = device
        self.proc = AutoImageProcessor.from_pretrained(self.NAME)
        self.m = AutoModelForDepthEstimation.from_pretrained(self.NAME).to(device).eval()

    @torch.inference_mode()
    def predict(self, rgb, K):
        H, W = rgb.shape[:2]
        inputs = self.proc(images=Image.fromarray(rgb), return_tensors="pt").to(self.device)
        d = self.m(**inputs).predicted_depth                    # 1 x h x w
        d = F.interpolate(d[:, None], size=(H, W), mode="bilinear", align_corners=False)
        return d[0, 0].float().cpu().numpy()


class Metric3DV2:
    """Metric3D v2 (ViT-Large) via torch.hub. Canonical focal = 1000 px.
    Pre-processing follows the official hubconf example."""
    INPUT = (616, 1064)
    MEAN = torch.tensor([123.675, 116.28, 103.53]).float()[:, None, None]
    STD = torch.tensor([58.395, 57.12, 57.375]).float()[:, None, None]

    def __init__(self, device):
        self.device = device
        self.m = torch.hub.load("yvanyin/metric3d", "metric3d_vit_large", pretrain=True).to(device).eval()
        # The repo's xformers detection is wrong when xformers is only partly usable
        # (NameError: unbind). Use its built-in plain attention, which is equivalent.
        sys.modules["mono.model.backbones.ViT_DINO_reg"].XFORMERS_AVAILABLE = False

    @torch.inference_mode()
    def predict(self, rgb, K):
        H, W = rgb.shape[:2]
        s = min(self.INPUT[0] / H, self.INPUT[1] / W)
        x = cv2.resize(rgb, (int(W * s), int(H * s)), interpolation=cv2.INTER_LINEAR)
        fx = K[0, 0] * s
        h, w = x.shape[:2]
        ph, pw = self.INPUT[0] - h, self.INPUT[1] - w
        pad = [ph // 2, ph - ph // 2, pw // 2, pw - pw // 2]
        x = cv2.copyMakeBorder(x, pad[0], pad[1], pad[2], pad[3], cv2.BORDER_CONSTANT,
                               value=[123.675, 116.28, 103.53])
        x = torch.from_numpy(x.transpose(2, 0, 1)).float()
        x = ((x - self.MEAN) / self.STD)[None].to(self.device)
        d, _, _ = self.m.inference({"input": x})
        d = d.squeeze()
        d = d[pad[0]: d.shape[0] - pad[1], pad[2]: d.shape[1] - pad[3]]
        d = F.interpolate(d[None, None], size=(H, W), mode="bilinear", align_corners=False).squeeze()
        d = d * (fx / 1000.0)
        return torch.clamp(d, 0, 300).float().cpu().numpy()


REGISTRY = {
    "da3_metric": DA3Metric,
    "dav2_metric_outdoor": DAV2MetricOutdoor,
    "metric3d_v2": Metric3DV2,
}


def build(name, device="cuda"):
    return REGISTRY[name](device)
