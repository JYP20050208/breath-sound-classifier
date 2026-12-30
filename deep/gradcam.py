# -*- coding: utf-8 -*-
"""Grad-CAM：定位对分类判断贡献最大的时间-频率区域（叠加在 mel 频谱上）。"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def grad_cam(model, x: torch.Tensor, target_class: int | None = None):
    """x: (1, 1, n_mels, T)；返回 (cam, probs, target_class)，cam 形状 (n_mels, T)，值域 0~1。"""
    model.eval()
    activations, gradients = [], []

    def forward_hook(_module, _inp, output):
        activations.append(output)

    def backward_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer = model.features[-3]  # 最后一个 Conv2d 的 ReLU 输出
    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        cls = int(np.argmax(probs)) if target_class is None else int(target_class)
        logits[0, cls].backward()
        act = activations[0][0]            # (C, h, w)
        grad = gradients[0][0]             # (C, h, w)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        return cam.detach().cpu().numpy(), probs, cls
    finally:
        h1.remove()
        h2.remove()
