"""
gradcam.py  —  Gradient-weighted Class Activation Mapping (Grad-CAM)
               Works with ResNet50, EfficientNet-B3, ConvNeXt-Tiny
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def _read_bgr_image(path: str) -> np.ndarray | None:
    path_obj = Path(path)
    try:
        data = np.fromfile(path_obj, dtype=np.uint8)
        if data.size > 0:
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if bgr is not None:
                return bgr
    except Exception:
        pass
    try:
        rgb = np.array(Image.open(path_obj).convert("RGB"))
    except Exception:
        return None
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class GradCAM:
    """
    Grad-CAM for multi-task model.
    Usage:
        cam = GradCAM(model, target_layer_name)
        heatmap = cam(input_tensor, task="hba1c", class_idx=1)
    """

    def __init__(self, model, target_layer_name: str):
        self.model  = model
        self.target = target_layer_name
        self._acts  = None
        self._grads = None
        self._hook_handles = []
        self._register_hooks()

    def _get_layer(self):
        layer = self.model
        for attr in self.target.split("."):
            if attr.isdigit():
                layer = layer[int(attr)]
            else:
                layer = getattr(layer, attr)
        return layer

    def _register_hooks(self):
        layer = self._get_layer()

        def forward_hook(module, inp, out):
            self._acts = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self._grads = grad_out[0].detach()

        self._hook_handles.append(layer.register_forward_hook(forward_hook))
        self._hook_handles.append(layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()

    def __call__(self, input_tensor: torch.Tensor,
                 task: str = "hba1c", class_idx: int = 1) -> np.ndarray:
        """
        Returns normalised CAM as numpy array (H × W), values in [0, 1].
        """
        self.model.eval()
        input_tensor = input_tensor.unsqueeze(0) if input_tensor.dim() == 3 \
                       else input_tensor

        self.model.zero_grad()
        logits = self.model(input_tensor)
        score  = logits[task][0, class_idx]
        score.backward()

        # global average pooling over spatial dims
        acts  = self._acts[0]          # (C, H, W)
        grads = self._grads[0]         # (C, H, W)
        weights = grads.mean(dim=(1, 2))    # (C,)

        cam = torch.zeros(
            acts.shape[1:],
            dtype=acts.dtype,
            device=acts.device,
        )
        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = F.relu(cam)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.cpu().numpy()


# ── Overlay helper ─────────────────────────────────────────────────────────────
def overlay_heatmap(original_bgr: np.ndarray, cam: np.ndarray,
                    alpha: float = 0.45) -> np.ndarray:
    """
    Overlay CAM heatmap on original BGR image.
    Returns BGR image.
    """
    h, w = original_bgr.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = (cm.jet(cam_resized)[:, :, :3] * 255).astype(np.uint8)
    heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_bgr, 1 - alpha, heatmap_bgr, alpha, 0)
    return overlay


# ── Publication-ready Grad-CAM figure ─────────────────────────────────────────
def save_gradcam_figure(img_paths: list, model, device: torch.device,
                        transform, task: str, class_idx: int,
                        out_path: str, title: str = None,
                        n_cols: int = 4) -> None:
    """
    Creates a grid: [original | heatmap overlay] × n_examples.
    """
    from dataset import get_gradcam_transform

    model.eval()
    cam_gen = GradCAM(model, model.gradcam_layer)
    tf = get_gradcam_transform()

    n = len(img_paths)
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows * 2, n_cols,
                              figsize=(n_cols * 3.5, n_rows * 5.5))
    if axes.ndim == 1:
        axes = axes.reshape(n_rows * 2, n_cols)

    for i, img_path in enumerate(img_paths):
        row_orig    = (i // n_cols) * 2
        row_overlay = row_orig + 1
        col         = i % n_cols

        # load
        bgr = _read_bgr_image(img_path)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Grad-CAM
        pil_img = Image.fromarray(rgb)
        inp     = tf(pil_img).unsqueeze(0).to(device)
        cam     = cam_gen(inp, task=task, class_idx=class_idx)
        overlay = overlay_heatmap(bgr, cam)
        overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        axes[row_orig, col].imshow(rgb)
        axes[row_orig, col].set_title(Path(img_path).stem[:20], fontsize=7)
        axes[row_orig, col].axis("off")

        axes[row_overlay, col].imshow(overlay_rgb)
        axes[row_overlay, col].axis("off")

    # hide unused cells
    for j in range(n, n_rows * n_cols):
        axes[(j // n_cols) * 2,     j % n_cols].axis("off")
        axes[(j // n_cols) * 2 + 1, j % n_cols].axis("off")

    # row labels
    for r in range(n_rows):
        axes[r * 2,     0].set_ylabel("Original",     fontsize=9, rotation=90)
        axes[r * 2 + 1, 0].set_ylabel("Grad-CAM",     fontsize=9, rotation=90)

    sup = title or f"Grad-CAM — Task: {task.upper()}"
    plt.suptitle(sup, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Grad-CAM figure → {out_path}")
    cam_gen.remove_hooks()
