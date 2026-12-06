import cv2
import numpy as np


def apply(rgb, cond):
    """cond is None, ("bright", factor) or ("blur", sigma). rgb is uint8 HxWx3."""
    if cond is None:
        return rgb
    kind, p = cond
    if kind == "bright":
        return np.clip(rgb.astype(np.float32) * p, 0, 255).astype(np.uint8)
    if kind == "blur":
        return cv2.GaussianBlur(rgb, (0, 0), sigmaX=p, sigmaY=p)
    raise ValueError(kind)


def load_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
