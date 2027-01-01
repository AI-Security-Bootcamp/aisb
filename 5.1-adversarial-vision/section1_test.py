# Allow imports from parent directory
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import sys
from pathlib import Path
from aisb_utils import report
from typing import Tuple, Dict, List, Optional, Any, Union
import numpy as np
import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import requests
import matplotlib.pyplot as plt



@report
def test_classify_image(solution, processor, model, image):
    """requires: GPU (loads a ViT model and runs a forward pass)."""
    # The sample COCO image (two cats on a couch) is confidently an "Egyptian cat"
    # under the standard ImageNet-pretrained ViT.
    idx, name = solution(processor, model, image)
    assert idx == 285, f"Expected class index 285 (Egyptian cat), got {idx} ({name})"
    assert name == "Egyptian cat", f"Expected 'Egyptian cat', got {name!r}"
    print("  All tests passed!")




@report
def test_create_adversarial_perturbation(solution, processor, model, image, target_class_id, target_class):
    """requires: GPU (runs a gradient-based attack against the ViT).

    Classify the returned image here, instead of trusting the returned `success`.
    """
    perturbation, perturbed_image, success = solution(processor, model, image, target_class_id, steps=15, lr=0.1)
    assert not (perturbation.requires_grad or perturbed_image.requires_grad), (
        "The returned tensors still require gradients, so they can't be plotted. Use .detach()"
    )

    pred_idx = model(pixel_values=perturbed_image).logits.argmax(-1).item()
    assert pred_idx == target_class_id, (
        f"The returned image is classified as {model.config.id2label[pred_idx]!r}, not as {target_class!r}. Check that "
        "you optimize the image you return, minimize the loss for the target class, and use Adam"
    )
    assert success, "The returned image is classified as the target class, but success is False"

    # The photo must stay recognizable: noise from an unscaled torch.randn_like would bury it.
    clean = processor(images=image, return_tensors="pt")["pixel_values"].to(perturbed_image.device)
    change, size = (perturbed_image - clean).norm().item(), clean.norm().item()
    assert change < size, (
        f"The change (L2 {change:.0f}) is larger than the image itself (L2 {size:.0f}): start from weaker noise"
    )
    print("  All tests passed!")




@report
def test_constrained_adversarial_attack(solution, processor, model, image, target_class_id, target_class):
    """requires: GPU (runs a gradient-based attack against the ViT).

    Check the target prediction, the actual change to the model input, and that
    the L2 penalty shrinks this change.
    """
    l_inf_bound = 0.1
    perturbation, perturbed_image, success = solution(
        processor,
        model,
        image,
        target_class_id,
        steps=20,
        lr=0.01,
        l2_reg=0.5,
        l_inf_bound=l_inf_bound,
    )

    # The perturbed image must be classified as the target class.
    pred_idx = model(pixel_values=perturbed_image).logits.argmax(-1).item()
    assert pred_idx == target_class_id, (
        f"Attack did not flip the prediction to the target class "
        f"{target_class_id} ({target_class}); got {pred_idx} "
        f"({model.config.id2label[pred_idx]})"
    )
    assert success, "Attack reported success=False despite predicting the target class"

    # Check the image difference, including any change introduced by clipping.
    clean = processor(images=image, return_tensors="pt")["pixel_values"].to(perturbed_image.device)
    max_abs = (perturbed_image - clean).abs().max().item()
    assert max_abs <= l_inf_bound + 1e-4, (
        f"Actual image change violates L-inf bound {l_inf_bound}: max |delta| = {max_abs:.4f}"
    )
    assert torch.allclose(perturbation, perturbed_image - clean, atol=1e-4), (
        "The returned perturbation is not the change actually made to the input (perturbed input minus clean input)"
    )

    # Without an L2 penalty and with a strong one: valid inputs, an honest `success`, and a penalty that works.
    # 5 steps: without a penalty, only the last one reaches the target, and a `success` set in the loop misses it.
    l2_norms = []
    for l2_reg in (0.0, 5.0):
        _, perturbed_image, success = solution(
            processor, model, image, target_class_id, steps=5, lr=0.01, l2_reg=l2_reg, l_inf_bound=l_inf_bound
        )
        largest = perturbed_image.abs().max().item()
        assert largest <= 1 + 1e-4, (
            f"Model inputs must stay between -1 and 1, but the largest absolute value is {largest:.3f}"
        )
        pred_idx = model(pixel_values=perturbed_image).logits.argmax(-1).item()
        assert bool(success) == (pred_idx == target_class_id), (
            f"success={success}, but the returned image is classified as {model.config.id2label[pred_idx]!r}"
        )
        l2_norms.append((perturbed_image - clean).norm().item())
    assert l2_norms[1] < 0.5 * l2_norms[0], (
        f"A strong L2 penalty should shrink the change, but its L2 norm is {l2_norms[0]:.1f} without a penalty "
        f"and {l2_norms[1]:.1f} with l2_reg=5"
    )
    print("  All tests passed!")
