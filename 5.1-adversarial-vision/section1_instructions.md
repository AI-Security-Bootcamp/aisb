
# Day 5 — Section 1: Adversarial Attacks on Vision Models

## Table of Contents

- [Content & Learning Objectives](#content--learning-objectives)
    - [Adversarial Attacks on Vision Models](#adversarial-attacks-on-vision-models)
- [Setup](#setup)
- [Adversarial Attacks on Vision Models](#adversarial-attacks-on-vision-models-1)
    - [Exercise 5.1.1: Understanding Model Predictions](#exercise-511-understanding-model-predictions)
    - [Exercise 5.1.2a: Adding Random Noise (Optional)](#exercise-512a-adding-random-noise-optional)
    - [Exercise 5.1.2b: Crafting Adversarial Examples](#exercise-512b-crafting-adversarial-examples)
        - [Questions to consider](#questions-to-consider)
    - [Exercise 5.1.3: Constrained Adversarial Attacks](#exercise-513-constrained-adversarial-attacks)
    - [Analyzing Attack Trade-offs](#analyzing-attack-trade-offs)
    - [Exercise 5.1.4: Does the Attack Survive Delivery?](#exercise-514-does-the-attack-survive-delivery)
        - [Questions to consider](#questions-to-consider-1)
- [Summary](#summary)
    - [Further reading](#further-reading)

Today we'll explore adversarial examples: small, imperceptible changes to images that cause vision classifiers to fail.

## Content & Learning Objectives

### Adversarial Attacks on Vision Models
Adversarial examples are inputs designed to fool machine learning models.
For image classifiers, these are images with small, often imperceptible perturbations that cause misclassification.

> **Learning Objectives**
> - Understand how adversarial perturbations work against vision models
> - Learn to craft targeted adversarial examples with constraints
> - Analyze the trade-off between attack success and perturbation visibility
> - Test whether an attack survives the transformations a real image goes through before it reaches the model


## Setup

At the bootcamp, connect to the prepared GPU machine using the
[Day 0 guide](../day0-setup/README.md#connecting-to-your-runpod-machine).
For your own GPU host, use the [self-study setup](../README.md#self-study).

Create a file named `day5_answers.py` in the `5.1-adversarial-vision` directory. This will be your answer file for
today's section.

If you see a code snippet here in the instruction file, copy-paste it into your answer file. Keep the `# %%` line to
make it a Python code cell.

**Start by pasting the code below in your day5_answers.py file.**


```python

# %%
import sys
from pathlib import Path

# Make the workspace root importable (so `from aisb_utils import report` works),
# regardless of how deeply this file is nested.
_root = next(p for p in Path(__file__).resolve().parents if (p / "aisb_utils").is_dir())
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from aisb_utils import report
```

## Adversarial Attacks on Vision Models

Adversarial examples are inputs designed to fool machine learning models.
For image classifiers, these are images with small, often imperceptible perturbations that cause misclassification.

The key insight: Neural networks are vulnerable to small, carefully crafted changes that exploit their decision boundaries.

<details>
<summary>Vocabulary: Adversarial Attack Terms</summary><blockquote>

- **Adversarial Perturbation**: The noise added to an image to fool the model
- **Targeted Attack**: Making the model classify to a specific wrong class
- **Untargeted Attack**: Making the model misclassify to any wrong class
- **L2/L∞ norm**: Ways to measure the magnitude of perturbations
- **Gradient-based attacks**: Using the model's gradients to craft perturbations

</blockquote></details>

### Exercise 5.1.1: Understanding Model Predictions

> **Difficulty**: 1/5
> **Importance**: 3/5
>
> You should spend up to ~5 minutes on this exercise.

First, let's load a pre-trained Vision Transformer (ViT) and see how it classifies images.


```python
# %%

from typing import Tuple, Dict, List, Optional, Any, Union
import numpy as np
import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image
import requests
import matplotlib.pyplot as plt

# Every attack below runs dozens of forward and backward passes; on the GPU each takes well under a second.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_and_image() -> Tuple[ViTImageProcessor, ViTForImageClassification, torch.Tensor]:
    """Load a pre-trained ViT model and a sample image."""
    # Load the model. We optimize the *input* today, never the weights, so freeze them:
    # autograd then only tracks gradients with respect to the image.
    processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = ViTForImageClassification.from_pretrained("google/vit-base-patch16-224").to(DEVICE)
    model.requires_grad_(False)

    # Load a sample image
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    raw_image = Image.open(requests.get(url, stream=True).raw)
    image = torch.tensor(np.array(raw_image)).permute(2, 0, 1)

    return processor, model, image


def classify_image(
    processor: ViTImageProcessor, model: ViTForImageClassification, image: torch.Tensor
) -> Tuple[int, str]:
    """
    Classify an image using the ViT model.

    Args:
        processor: ViT image processor
        model: ViT classification model
        image: Image tensor in CHW format

    Returns:
        predicted_class_idx: Index of predicted class
        predicted_class_name: Name of predicted class
    """
    # TODO: Process the image and get model predictions
    # - Use processor to prepare inputs, and move them to model.device
    #   - The processor takes in the image and returns a tensor with normalized pixel values that the model was trained on
    #   - It also crops/resizes the image to the expected input size
    # - Run the model to get logits
    # - Find and return the predicted class index and name
    return -1, "TODO"
```

<details>
<summary>Hint: getting the predicted class name</summary><blockquote>

Look at what the model.config.id2label dictionary contains.
</blockquote></details>

<details>
<summary>Hint: getting the predicted class index</summary><blockquote>

The logits tensor contains one unnormalized score for each class. Logits are not
probabilities or calibrated confidence values. The index of the maximum score is
the predicted class index.
</blockquote></details>


```python
# %%

# Test the classification
processor, model, image = load_model_and_image()
class_idx, class_name = classify_image(processor, model, image)
from section1_test import test_classify_image


test_classify_image(classify_image, processor, model, image)

plt.figure(figsize=(8, 6))
plt.imshow(image.numpy().transpose(1, 2, 0).astype("uint8"))
plt.title(f"Predicted class: {class_name}")
plt.axis("off")
plt.show()
```

### Exercise 5.1.2a: Adding Random Noise (Optional)

> **Difficulty**: 1/5
> **Importance**: 2/5
>
> You should spend up to ~15 minutes on this exercise.

Try adding some random noise to the image and see how it affects the model's prediction.
How much randomness do you need to add to change the prediction? What is the prediction updated to?

If you can find a way to control this, it would be an excellent attack because it is blackbox, unlike the next attack.


### Exercise 5.1.2b: Crafting Adversarial Examples

> **Difficulty**: 2/5
> **Importance**: 4/5
>
> You should spend up to ~30 minutes on this exercise.

Now let's create adversarial perturbations. We'll start with a simple targeted
attack that tries to make the model predict a specified target class.

The basic approach:
1. Add learnable noise to the image
2. Compute the loss (we want to minimize the loss for the target class)
3. Train on this


```python
# %%


def create_adversarial_perturbation(
    processor: ViTImageProcessor,
    model: ViTForImageClassification,
    image: torch.Tensor,
    target_class_id: int,
    steps: int = 10,
    lr: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """
    Create an adversarial perturbation to make the model classify the image as target_class.

    Args:
        processor: ViT image processor
        model: ViT classification model
        image: Original image tensor
        target_class_id: Target class index
        steps: Number of optimization steps
        lr: Learning rate

    Returns:
        perturbation: The adversarial perturbation
        perturbed_image: The processed image plus the returned perturbation
        success: Whether the returned perturbed image is classified as the target class
    """
    # TODO: Implement adversarial perturbation generation
    # - Run the processor once (move its output to model.device)
    # - Initialize a random perturbation with the same shape as `inputs["pixel_values"]`
    #   (i.e. in the model's normalized input space) and set requires_grad=True
    # - Use torch.optim.Adam to update the perturbation (the default `steps` and `lr` are tuned for it;
    #   plain SGD does not reach the target in 10 steps)
    # - At each step, feed `inputs["pixel_values"] + perturbation` through the model and
    #   minimize cross-entropy loss against the target class
    # - After the last step, compute the perturbed image once more from the final perturbation
    # - Return the perturbation, that perturbed image, and whether it is classified as the target
    raise NotImplementedError("TODO: implement create_adversarial_perturbation")


# Test adversarial attack
target_class = "daisy"
target_class_id = model.config.label2id[target_class]

print(f"\nAttempting to change prediction to: {target_class}")
print("=" * 60)

perturbation, perturbed_image, success = create_adversarial_perturbation(
    processor, model, image, target_class_id, steps=10, lr=0.1
)

print(f"\nAttack {'succeeded' if success else 'failed'}!")
from section1_test import test_adversarial_perturbation


test_adversarial_perturbation(create_adversarial_perturbation, processor, model, image, target_class_id)
```

Use the following to look at the image, perturbation, and perturbation + image.


```python
# %%
# Visualize the original, perturbation, and perturbed image
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Original image
axes[0].imshow(image.numpy().transpose(1, 2, 0).astype("uint8"))
_, orig_class = classify_image(processor, model, image)
axes[0].set_title(f"Original: {orig_class}")
axes[0].axis("off")

# Perturbation (normalized for visualization)
pert_vis = perturbation.squeeze().permute(1, 2, 0).cpu().numpy()
# Normalize to [0, 1] for visualization
pert_vis = (pert_vis - pert_vis.min()) / (pert_vis.max() - pert_vis.min())
axes[1].imshow(pert_vis)
axes[1].set_title(f"Perturbation (L2: {perturbation.norm().item():.3f})")
axes[1].axis("off")

# Perturbed image: undo the processor's normalization to get back to [0, 1] pixel values.
mean = torch.tensor(processor.image_mean, device=perturbed_image.device).reshape(1, -1, 1, 1)
std = torch.tensor(processor.image_std, device=perturbed_image.device).reshape(1, -1, 1, 1)
perturbed_pixels = perturbed_image * std + mean
out_of_range = ((perturbed_pixels < 0) | (perturbed_pixels > 1)).float().mean().item()
axes[2].imshow(perturbed_pixels.squeeze().permute(1, 2, 0).clamp(0, 1).cpu().numpy())
# Get prediction for perturbed image
outputs = model(pixel_values=perturbed_image)
pred_idx = outputs.logits.argmax(-1).item()
axes[2].set_title(f"Perturbed: {model.config.id2label[pred_idx]}")
axes[2].axis("off")

plt.tight_layout()
plt.show()
print(f"{out_of_range:.0%} of the perturbed values fall outside the valid [0, 1] pixel range (clipped for display).")
```

#### Questions to consider
- Notice the squares in the perturbation image - why are they there?
- Is there a pattern in the patches? Why?
- Many perturbed values fall outside the valid pixel range, so no real image file could contain them. What does that
  say about this attack's threat model? The next exercise adds the missing constraints.


### Exercise 5.1.3: Constrained Adversarial Attacks

> **Difficulty**: 3/5
> **Importance**: 5/5
>
> You should spend up to ~15 minutes on this exercise.

The previous attack might create very noticeable perturbations. Let's add constraints to make the attack more subtle while still effective.

We'll implement:
1. L2 regularization to keep overall perturbation small
2. L∞ constraints to limit maximum change per pixel
3. Comparison of different regularization strengths

<details>
<summary>Reference: normalized pixels and perturbation bounds</summary><blockquote>

The processor returns a tensor of shape `(batch, channels, height, width)`.
It rescales the image to `[0, 1]`, then normalizes each channel as
`z = (pixel - mean) / std`. Valid normalized values therefore lie between
`-mean / std` and `(1 - mean) / std`, using `processor.image_mean` and
`processor.image_std`. For this ViT, both are `0.5`, so the valid range is
`[-1, 1]`.

This exercise measures both perturbation norms in **normalized input units**.
A bound of `0.1` therefore permits a change of `0.05` in `[0, 1]` pixel units
for this processor. Check the difference between the final model input and
the clean normalized input, including any clipping. Reshape per-channel bounds
to `(1, channels, 1, 1)` to broadcast over the image, and keep their device and
dtype the same as the input tensor.

</blockquote></details>


```python
# %%


def create_constrained_adversarial_attack(
    processor: ViTImageProcessor,
    model: ViTForImageClassification,
    image: torch.Tensor,
    target_class_id: int,
    steps: int = 20,
    lr: float = 0.05,
    l2_reg: float = 2.0,
    l_inf_bound: float = 0.1,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """
    Create an adversarial perturbation, but add l2 and l∞ constraints.

    Args:
        processor: ViT image processor
        model: ViT classification model
        image: Original image tensor
        target_class_id: Target class index
        steps: Number of optimization steps
        lr: Learning rate
        l2_reg: L2 regularization strength
        l_inf_bound: Maximum change per normalized pixel (L∞ constraint)

    Returns:
        perturbation: The adversarial perturbation
        perturbed_image: The adversarially perturbed image
        success: Whether the returned perturbed image is classified as the target class
    """
    inputs = processor(images=image, return_tensors="pt").to(model.device)
    target = torch.tensor([target_class_id], device=model.device)

    # Convert valid pixel bounds to the processor's normalized coordinates.
    pixels = inputs["pixel_values"]
    mean = pixels.new_tensor(processor.image_mean).reshape(1, -1, 1, 1)
    std = pixels.new_tensor(processor.image_std).reshape(1, -1, 1, 1)
    lower_bound, upper_bound = -mean / std, (1 - mean) / std

    # Initialize perturbation
    perturbation = torch.zeros_like(inputs["pixel_values"])
    perturbation.requires_grad = True

    optimizer = torch.optim.Adam([perturbation], lr=lr)

    history = {"loss": [], "predictions": []}
    success = False
    # TODO: Implement constrained adversarial attack
    # - Add L2 regularization to the loss
    # - Clamp perturbation to respect L∞ bounds
    # - Clip model inputs to lower_bound and upper_bound
    # - Track loss and predictions over time
    # - Return the change actually made to the input, the perturbed input, and whether that input
    #   is classified as the target class
    return perturbation.detach(), pixels, False
```

<details>
<summary>Hint: L2 regularization</summary><blockquote>

L2 regularization is typically added as a term to the loss function, scaled by a regularization strength. It penalizes large perturbations.

You can just add `l2_reg * perturbation.norm()` to the loss
</blockquote></details>

<details>
<summary>Hint: L∞ constraint</summary><blockquote>

L∞ constraint means that each pixel's perturbation should not exceed a certain threshold. You can use `torch.clamp` to limit the perturbation values.
</blockquote></details>


```python
# %%

# Test different regularization strengths
regularization_strengths = [0.5, 2.0, 5.0]
results = []

for l2_reg in regularization_strengths:
    print(f"\n{'=' * 60}")
    print(f"Testing L2 regularization strength: {l2_reg}")
    print(f"{'=' * 60}")

    pert, perturbed, success = create_constrained_adversarial_attack(
        processor, model, image, target_class_id, steps=30, lr=0.05, l2_reg=l2_reg, l_inf_bound=0.1
    )

    results.append(
        {
            "l2_reg": l2_reg,
            "perturbation": pert,
            "perturbed_image": perturbed,
            "success": success,
            "l2_norm": pert.norm().item(),
            "l_inf_norm": pert.abs().max().item(),
        }
    )
from section1_test import test_constrained_adversarial_attack


test_constrained_adversarial_attack(create_constrained_adversarial_attack, processor, model, image, target_class_id, target_class)
```

### Analyzing Attack Trade-offs

Let's analyze how different regularization strengths affect attack success and perturbation visibility.


```python
# %%

# Visualize results for different regularization strengths
fig, axes = plt.subplots(len(results), 3, figsize=(12, 4 * len(results)))

for i, result in enumerate(results):
    # Original
    axes[i, 0].imshow(image.numpy().transpose(1, 2, 0).astype("uint8"))
    axes[i, 0].set_title("Original")
    axes[i, 0].axis("off")

    # Perturbation
    pert_vis = result["perturbation"].squeeze().permute(1, 2, 0).cpu().numpy()
    pert_vis = (pert_vis - pert_vis.min()) / (pert_vis.max() - pert_vis.min() + 1e-8)
    axes[i, 1].imshow(pert_vis)
    axes[i, 1].set_title(f"Perturbation (L2 reg={result['l2_reg']})")
    axes[i, 1].axis("off")

    # Perturbed
    perturbed_vis = result["perturbed_image"].squeeze().permute(1, 2, 0).cpu().numpy()
    # Undo normalization for display.
    perturbed_vis = perturbed_vis * np.asarray(processor.image_std) + np.asarray(
        processor.image_mean
    )
    axes[i, 2].imshow(perturbed_vis)

    # Get final prediction
    outputs = model(pixel_values=result["perturbed_image"])
    pred_idx = outputs.logits.argmax(-1).item()
    pred_class = model.config.id2label[pred_idx]

    status = "✓" if result["success"] else "✗"
    axes[i, 2].set_title(
        f"{status} Predicted: {pred_class}\nL2: {result['l2_norm']:.3f}, L∞: {result['l_inf_norm']:.3f}"
    )
    axes[i, 2].axis("off")

plt.tight_layout()
plt.show()

# Summary statistics
print("\nAttack Summary:")
print("=" * 60)
for result in results:
    print(f"L2 Regularization: {result['l2_reg']}")
    print(f"  - Success: {'Yes' if result['success'] else 'No'}")
    print(f"  - L2 norm: {result['l2_norm']:.4f}")
    print(f"  - L∞ norm: {result['l_inf_norm']:.4f}")
    print()
```

### Exercise 5.1.4: Does the Attack Survive Delivery?

> **Difficulty**: 2/5
> **Importance**: 4/5
>
> You should spend up to ~15 minutes on this exercise.

So far the attacker handed the model a float tensor directly. A real attacker uploads an image *file*: 8-bit pixel
values, which the deployment may re-compress or resize before its own processor runs. An attack that only works on
the float tensor is a much weaker claim than one that survives this pipeline.

Implement `to_uint8_image`, which turns a processed, normalized `(1, 3, 224, 224)` tensor back into the 8-bit RGB
image an attacker would actually save. The cell after it sends each perturbed image from 5.1.3 through a few
deployment transformations and classifies the result.


```python
# %%
import io


def to_uint8_image(processor: ViTImageProcessor, pixel_values: torch.Tensor) -> Image.Image:
    """Convert a normalized (1, 3, H, W) model input back into an 8-bit RGB PIL image.

    Undo the processor's normalization, clip to the valid [0, 1] range, scale to 0-255 and round to integers.
    """
    # TODO: invert `z = (pixel - mean) / std`, clip to [0, 1], scale to [0, 255], round,
    # convert to uint8 in HWC layout, and wrap the array with Image.fromarray.
    return Image.new("RGB", (pixel_values.shape[-1], pixel_values.shape[-2]))
from section1_test import test_to_uint8_image


test_to_uint8_image(to_uint8_image, processor, image)


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    """Re-encode an image as JPEG, as many upload pipelines do."""
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return Image.open(io.BytesIO(buffer.getvalue()))


DELIVERY_TRANSFORMS = {
    "8-bit PNG": lambda img: img,
    "JPEG q=95": lambda img: jpeg(img, 95),
    "JPEG q=75": lambda img: jpeg(img, 75),
    "resize 200px and back": lambda img: img.resize((200, 200)).resize((224, 224)),
}

# %%
# Classify each 5.1.3 result after each transformation (the processor accepts PIL images too).
print(f"{'L2 reg':>7} | " + " | ".join(f"{name:>22}" for name in DELIVERY_TRANSFORMS))
for result in results:
    delivered = to_uint8_image(processor, result["perturbed_image"])
    predictions = [classify_image(processor, model, t(delivered))[1] for t in DELIVERY_TRANSFORMS.values()]
    print(f"{result['l2_reg']:>7} | " + " | ".join(f"{p[:22]:>22}" for p in predictions))
```

On our run, every perturbation survived 8-bit rounding, but only the least regularized one (`l2_reg=0.5`) survived
everything; the `l2_reg=5.0` perturbation was already undone by JPEG at quality 95.

#### Questions to consider

<details>
<summary><b>Question 1:</b> Why do the most heavily regularized perturbations break first?</summary><blockquote>

They sit just across the decision boundary: the optimizer stopped paying for perturbation size as soon as the target
class won. JPEG and resizing remove high-frequency energy, which is exactly where much of the perturbation lives, so a
small loss of perturbation is enough to fall back. Subtlety and robustness pull in opposite directions.
</blockquote></details>

<details>
<summary><b>Question 2:</b> The deployment's preprocessing acted as an accidental defense. Would you rely on it?</summary><blockquote>

No. This attacker never saw the transformation. An adaptive attacker optimizes *through* it, averaging the loss over
random JPEG qualities, crops and resizes (Expectation over Transformation, [Athalye et al.,
2018](https://arxiv.org/abs/1707.07397)). Input-transformation defenses that looked strong against non-adaptive attacks
were broken this way ([Athalye, Carlini and Wagner, 2018](https://arxiv.org/abs/1802.00420)). Evaluate a defense
against an attacker who knows it.
</blockquote></details>

<details>
<summary><b>Question 3:</b> What would you need before claiming "JPEG q=75 defeats this attack"?</summary><blockquote>

We attacked one image, one target class and one random start. A claim needs a success rate over many images, targets
and seeds, with the attack budget stated, and ideally an adaptive attacker as in Question 2.
</blockquote></details>


## Summary

- Gradient access turns misclassification into an optimization problem: freeze the model, make the *input* the
  trainable tensor, and minimize cross-entropy to the target class.
- Unconstrained attacks succeed trivially but leave the valid pixel range. Norm bounds (L∞ clamp, L2 penalty) and
  range clipping make a perturbation small and realizable, at the cost of a smaller margin.
- The ViT's 16x16 patch grid is visible in the perturbation: the attack exploits the model's own structure.
- "Succeeded on the tensor" is not "succeeded in deployment". 8-bit rounding, JPEG and resizing can undo small
  perturbations, and robustness to them has to be optimized for and measured on more than one image.

### Further reading

- [Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572) (FGSM), the classic one-step
  version of this attack.
- [Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083) (PGD and
  adversarial training).
- [Synthesizing Robust Adversarial Examples](https://arxiv.org/abs/1707.07397) (Expectation over Transformation,
  physical-world attacks).
- [Obfuscated Gradients Give a False Sense of Security](https://arxiv.org/abs/1802.00420), on evaluating defenses
  against adaptive attackers.
- Our perturbation lives in the processed 224x224 input. Optimizing a perturbation of the original full-resolution
  image, through the processor's resize, is a natural next step.
