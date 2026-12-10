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
import io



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
def test_adversarial_perturbation(solution, processor, model, image, target_class_id):
    """requires: GPU (runs a gradient-based attack against the ViT)."""
    perturbation, perturbed_image, success = solution(processor, model, image, target_class_id, steps=10, lr=0.1)
    clean = processor(images=image, return_tensors="pt")["pixel_values"].to(perturbed_image.device)
    assert perturbation.shape == clean.shape, f"Expected perturbation shape {tuple(clean.shape)}, got {tuple(perturbation.shape)}"
    assert torch.allclose(perturbed_image, clean + perturbation, atol=1e-5), (
        "perturbed_image should equal the processed clean image plus the perturbation"
    )
    with torch.no_grad():
        pred_idx = model(pixel_values=perturbed_image).logits.argmax(-1).item()
    assert pred_idx == target_class_id, (
        f"The returned image is classified as {model.config.id2label[pred_idx]!r}, "
        f"not the target {model.config.id2label[target_class_id]!r}"
    )
    assert success, "success should be True when the returned image is classified as the target"
    print("  All tests passed!")




@report
def test_constrained_adversarial_attack(solution, processor, model, image, target_class_id, target_class):
    """requires: GPU (runs a gradient-based attack against the ViT).

    Check the target prediction and the actual change to the model input.
    """
    l_inf_bound = 0.1
    perturbation, perturbed_image, success = solution(
        processor,
        model,
        image,
        target_class_id,
        steps=40,
        lr=0.05,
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
    print("  All tests passed!")




@report
def test_to_uint8_image(solution, processor, image):
    clean = processor(images=image, return_tensors="pt")["pixel_values"]
    # The attack results are on the model's device, so call the solution with a tensor there.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = solution(processor, clean.to(device))
    assert isinstance(img, Image.Image) and img.mode == "RGB", f"Expected an RGB PIL image, got {img!r}"
    assert img.size == (224, 224), f"Expected a 224x224 image, got {img.size}"
    # Re-processing the saved image must give back the clean input up to 8-bit rounding.
    roundtrip = processor(images=img, return_tensors="pt")["pixel_values"]
    max_err = (roundtrip - clean).abs().max().item()
    assert max_err < 0.01, f"Re-processing the image changed the input by up to {max_err:.4f} (expected < 0.01)"
    # Values outside the valid range must be clipped, not wrapped around.
    saturated = np.asarray(solution(processor, torch.full_like(clean, 5.0).to(device)))
    assert (saturated == 255).all(), "Inputs above the valid range should map to 255"
    print("  All tests passed!")
