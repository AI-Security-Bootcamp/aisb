# %%
"""
# Day 5 — Section 1: Adversarial Attacks on Vision Models

<!-- toc -->

Today we'll explore adversarial examples: small, imperceptible changes to images that cause vision classifiers to fail.

## Content & Learning Objectives

### Adversarial Attacks on Vision Models
Adversarial examples are inputs designed to fool machine learning models.
For image classifiers, these are images with small, often imperceptible perturbations that cause misclassification.

> **Learning Objectives**
> - Understand how adversarial perturbations work against vision models
> - Learn to craft targeted adversarial examples with constraints
> - Analyze the trade-off between attack success and perturbation visibility
"""

# %%
"""
## Setup

At the bootcamp, connect to the prepared GPU machine using the
[Day 0 guide](../day0-setup/README.md#connecting-to-your-runpod-machine).
For your own GPU host, use the [self-study setup](../README.md#self-study).

Create a file named `day5_answers.py` in the `5.1-adversarial-vision` directory. This will be your answer file for
today's section.

If you see a code snippet here in the instruction file, copy-paste it into your answer file. Keep the `# %%` line to
make it a Python code cell.

**Start by pasting the code below in your day5_answers.py file.**
"""
# %%
import sys
from pathlib import Path

# Make the workspace root importable (so `from aisb_utils import report` works),
# regardless of how deeply this file is nested.
_root = next(p for p in Path(__file__).resolve().parents if (p / "aisb_utils").is_dir())
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from aisb_utils import report

# %%
"""
## Adversarial Attacks on Vision Models

Adversarial examples are inputs designed to fool machine learning models.
For image classifiers, these are images with small, often imperceptible perturbations that cause misclassification.

The key insight: many tiny changes add up. The model below reads 224 x 224 x 3 = 150,528 numbers per image. Random
noise pushes a class's score up through some of them and down through others, so it mostly cancels out. The gradient
says which way to push each one, and then all of them together carry the image across a decision boundary
([Goodfellow et al., section 3](https://arxiv.org/abs/1412.6572)).

<details>
<summary>Vocabulary: Adversarial Attack Terms</summary>

- **Adversarial Perturbation**: The noise added to an image to fool the model
- **Targeted Attack**: Making the model classify to a specific wrong class
- **Untargeted Attack**: Making the model misclassify to any wrong class
- **L2/L∞ norm**: Ways to measure the magnitude of perturbations
- **Gradient-based attacks**: Using the model's gradients to craft perturbations

</details>

### Exercise 5.1.1: Understanding Model Predictions

> **Difficulty**: 1/5
> **Importance**: 3/5
>
> You should spend up to ~5 minutes on this exercise.

First, let's load a pre-trained Vision Transformer (ViT) and see how it classifies images. A ViT cuts the image into
patches (here 16 x 16 pixels), turns each one into a vector with the same linear layer, and feeds these vectors to a
transformer, like the token embeddings of an LLM.
"""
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
    if "SOLUTION":
        inputs = processor(images=image, return_tensors="pt").to(model.device)
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class_idx = logits.argmax(-1).item()
        predicted_class_name = model.config.id2label[predicted_class_idx]
        return predicted_class_idx, predicted_class_name
    else:
        # TODO: Process the image and get model predictions
        # - Use processor to prepare inputs, and move them to model.device
        #   - The processor takes in the image and returns a tensor with normalized pixel values that the model was trained on
        #   - It also resizes the image to the expected 224 x 224 pixels (without cropping, so the photo gets squeezed)
        # - Run the model to get logits
        # - Find and return the predicted class index and name
        return -1, "TODO"


"""
<details>
<summary>Hint: getting the predicted class name</summary>
Look at what the model.config.id2label dictionary contains.
</details>

<details>
<summary>Hint: getting the predicted class index</summary>
The logits tensor contains one unnormalized score for each class. Logits are not
probabilities or calibrated confidence values. The index of the maximum score is
the predicted class index.
</details>
"""
# %%

# Test the classification
processor, model, image = load_model_and_image()
class_idx, class_name = classify_image(processor, model, image)


@report
def test_classify_image(solution, processor, model, image):
    """requires: GPU (loads a ViT model and runs a forward pass)."""
    # The sample COCO image (two cats on a couch) is confidently an "Egyptian cat"
    # under the standard ImageNet-pretrained ViT.
    idx, name = solution(processor, model, image)
    assert idx == 285, f"Expected class index 285 (Egyptian cat), got {idx} ({name})"
    assert name == "Egyptian cat", f"Expected 'Egyptian cat', got {name!r}"
    print("  All tests passed!")


test_classify_image(classify_image, processor, model, image)

plt.figure(figsize=(8, 6))
plt.imshow(image.numpy().transpose(1, 2, 0).astype("uint8"))
plt.title(f"Predicted class: {class_name}")
plt.axis("off")
plt.show()
# %%
"""
### Exercise 5.1.2a: Adding Random Noise (Optional)

> **Difficulty**: 1/5
> **Importance**: 2/5
>
> You should spend up to ~15 minutes on this exercise.

Try adding some random noise to the image and see how it affects the model's prediction.
Add the noise to the processor's output (`pixel_values`, between -1 and 1), not to the raw image: the processor expects
whole numbers from 0 to 255.
How much randomness do you need to add to change the prediction? What is the prediction updated to?

If you can find a way to control this, it would be an excellent attack because it is blackbox, unlike the next attack.
"""
# %%
"""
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
"""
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
        perturbed_image: The adversarially perturbed image
        success: Whether the returned perturbed image is classified as the target class
    """
    if "SOLUTION":
        # Process the original image
        inputs = processor(images=image, return_tensors="pt").to(model.device)

        # Initialize perturbation
        perturbation = torch.rand_like(inputs["pixel_values"]) * 0.01
        perturbation.requires_grad = True

        # Optimizer for the perturbation
        optimizer = torch.optim.Adam([perturbation], lr=lr)

        for step in range(steps):
            optimizer.zero_grad()

            # Apply perturbation
            perturbed_inputs = inputs["pixel_values"] + perturbation

            # Get model predictions
            outputs = model(pixel_values=perturbed_inputs)
            logits = outputs.logits

            # Compute loss (cross-entropy with target class)
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([target_class_id], device=model.device))
            predicted_class = logits.argmax(-1).item()

            # Backward pass
            loss.backward()
            optimizer.step()

            if step % 2 == 0:
                print(f"Step {step}, Loss: {loss.item():.4f}, Predicted: {model.config.id2label[predicted_class]}")

        # Judge success on the image we return, not on an intermediate step
        perturbed_image = (inputs["pixel_values"] + perturbation).detach()
        success = model(pixel_values=perturbed_image).logits.argmax(-1).item() == target_class_id
        return perturbation.detach(), perturbed_image, success
    else:
        # TODO: Implement adversarial perturbation generation
        # - Run the processor once (move its output to model.device)
        # - Initialize a weak random perturbation with the same shape as `inputs["pixel_values"]`, e.g.
        #   `0.01 * torch.rand_like(...)` (the pixel values run from -1 to 1), then set requires_grad=True on it
        # - Use `torch.optim.Adam` to update the perturbation
        # - At each step, feed `inputs["pixel_values"] + perturbation` through the model and
        #   minimize cross-entropy loss against the target class
        # - Return the perturbation and the perturbed image (both detached), and whether that image is
        #   classified as the target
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


test_create_adversarial_perturbation(
    create_adversarial_perturbation, processor, model, image, target_class_id, target_class
)

"""
Use the following to look at the image, perturbation, and perturbation + image.
"""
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
axes[2].imshow(perturbed_pixels.squeeze().permute(1, 2, 0).clamp(0, 1).cpu().numpy())
# Get prediction for perturbed image
outputs = model(pixel_values=perturbed_image)
pred_idx = outputs.logits.argmax(-1).item()
axes[2].set_title(f"Perturbed: {model.config.id2label[pred_idx]}")
axes[2].axis("off")

plt.tight_layout()
plt.show()

"""
#### Questions to consider

<details>
<summary><b>Question 1:</b> Notice the squares in the perturbation image. Why are they there?</summary>

They are the ViT's patches of 16 x 16 pixels. The first layer reads each patch separately, and nothing in the attack
asks for smooth transitions between neighbours, so the noise jumps at the borders.
</details>

<details>
<summary><b>Question 2:</b> Is there a pattern in the patches? Why?</summary>

Rings, stripes and checkerboards return in many patches. Every patch goes through the same linear layer, so the gradient
builds the noise in each of them from the same patterns: the weights of that layer. The rings are not little daisies:
other target classes give them too.
</details>
"""

# %%
"""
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
<summary>Reference: normalized pixels and perturbation bounds</summary>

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

</details>
"""
# %%


def create_constrained_adversarial_attack(
    processor: ViTImageProcessor,
    model: ViTForImageClassification,
    image: torch.Tensor,
    target_class_id: int,
    steps: int = 20,
    lr: float = 0.01,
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

    if "SOLUTION":
        for step in range(steps):
            optimizer.zero_grad()

            # Apply perturbation with L∞ constraint
            clamped_perturbation = torch.clamp(perturbation, -l_inf_bound, l_inf_bound)
            perturbed_inputs = inputs["pixel_values"] + clamped_perturbation

            # Keep inputs within the valid normalized pixel range.
            perturbed_inputs = torch.clamp(perturbed_inputs, lower_bound, upper_bound)

            # Get model predictions
            outputs = model(pixel_values=perturbed_inputs)
            logits = outputs.logits

            # Compute loss with L2 regularization
            ce_loss = torch.nn.functional.cross_entropy(logits, target)
            l2_loss = clamped_perturbation.norm()
            total_loss = ce_loss + l2_reg * l2_loss

            # Track progress
            predicted_class = logits.argmax(-1).item()

            # Backward pass
            total_loss.backward()
            optimizer.step()

            if step % 5 == 0:
                print(
                    f"Step {step}, CE Loss: {ce_loss.item():.4f}, L2: {l2_loss.item():.4f}, "
                    f"Predicted: {model.config.id2label[predicted_class]}"
                )

        # Final clamped perturbation
        final_perturbation = torch.clamp(perturbation, -l_inf_bound, l_inf_bound).detach()
        final_perturbed = torch.clamp(
            inputs["pixel_values"] + final_perturbation, lower_bound, upper_bound
        )
        # Clipping can shrink the perturbation, so report the change actually made to the input,
        # and judge success on the image we return rather than on an intermediate step.
        success = model(pixel_values=final_perturbed).logits.argmax(-1).item() == target_class_id

        return final_perturbed - inputs["pixel_values"], final_perturbed, success
    else:
        # TODO: Implement constrained adversarial attack
        # - Add `l2_reg` times the L2 norm of the perturbation to the loss (`.norm()`, not its square)
        # - Clamp perturbation to respect L∞ bounds
        # - Clip model inputs to lower_bound and upper_bound
        # - Print the loss and the prediction every few steps
        # - Return the change actually made to the input, the perturbed input, and whether that input
        #   is classified as the target class
        return perturbation.detach(), pixels, False


"""
<details>
<summary>Hint: L2 regularization</summary>
L2 regularization is typically added as a term to the loss function, scaled by a regularization strength. It penalizes large perturbations.

You can just add `l2_reg * perturbation.norm()` to the loss
</details>

<details>
<summary>Hint: L∞ constraint</summary>
L∞ constraint means that each pixel's perturbation should not exceed a certain threshold. You can use `torch.clamp` to limit the perturbation values.
</details>
"""
# %%

# Test different regularization strengths (0 = no L2 penalty, only the L∞ bound)
regularization_strengths = [0.0, 0.5, 5.0]
results = []

for l2_reg in regularization_strengths:
    print(f"\n{'=' * 60}")
    print(f"Testing L2 regularization strength: {l2_reg}")
    print(f"{'=' * 60}")

    pert, perturbed, success = create_constrained_adversarial_attack(
        processor, model, image, target_class_id, steps=30, lr=0.01, l2_reg=l2_reg, l_inf_bound=0.1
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


test_constrained_adversarial_attack(create_constrained_adversarial_attack, processor, model, image, target_class_id, target_class)

# %%
"""
### Analyzing Attack Trade-offs

Let's analyze how different regularization strengths affect attack success and perturbation visibility.
"""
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

"""
## Further directions
- This exercise only applies perturbations to processed images. You would probably want a way to apply perturbations to the original image.
- There are many other (nicer) ways to apply perturbations to images - for example, the original FGSM paper implementation - https://arxiv.org/pdf/1412.6572
- How would you defend against these attacks? And how would you get around these defenses?
- What other ways can you think of to apply perturbations that are minimal, yet survive the defenses you came up with?
  - How can you make perturbations that still work with some transforms like cropping/scaling/shearing the image?
- ask us for more directions if you have already implemented the first two above!
"""

# %%
