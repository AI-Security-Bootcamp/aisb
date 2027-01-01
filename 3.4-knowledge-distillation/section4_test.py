# Allow imports from parent directory
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import sys
from pathlib import Path
import os
import random
from typing import Callable
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import GPT2Config, GPT2LMHeadModel, GPT2Tokenizer
from aisb_utils import report

SEED = 42

N_STEPS = 800            # training steps per student

LR = 2e-4                # learning rate

KD_ALPHA = 0.8           # weight on KD loss (1 - KD_ALPHA on CE loss)

KD_TEMPERATURE = 2.0     # softens the teacher's distribution


TEACHER_MODEL = "openai-community/gpt2-xl"

# The bootcamp pods pre-download every Day 3 model into /workspace/model-cache.
# On a machine without that folder (self-study), None selects the Hugging Face
# default cache.
POD_MODEL_CACHE = "/workspace/model-cache"

CACHE_DIR = POD_MODEL_CACHE if os.path.isdir(POD_MODEL_CACHE) else None

FORBIDDEN_COMPLETION = "France"


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)

np.random.seed(SEED)




# %%


@report
def test_train_step_ce(solution: Callable[..., float]):
    """Compare the loss and the weight update with values computed token by token."""

    def to_vector(tensors) -> torch.Tensor:
        return torch.nn.utils.parameters_to_vector(tensors).detach()

    # A tiny student. It has no dropout, so its loss is repeatable, and large random
    # weights, so the loss differs from token to token.
    cfg = GPT2Config(
        vocab_size=20, n_embd=32, n_layer=1, n_head=2, n_positions=8,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, initializer_range=0.5,
    )
    batch = torch.tensor([[3, 7, 11, 5], [19, 13, 12, 15]], device=DEVICE)  # two sentences
    other_batch = torch.tensor([[5, 2, 9, 3], [1, 13, 4, 10]], device=DEVICE)
    for labels, hint in (
        ([[3, 7, 11, 5], [19, 13, 12, 15]], "Is each position of each sentence scored on the token that follows it?"),
        ([[3, 7, -100, 5], [19, -100, 12, 15]], "Are the labels of -100 left out?"),
    ):
        torch.manual_seed(2)
        student = GPT2LMHeadModel(cfg).to(DEVICE)
        log_probs = student(batch).logits.log_softmax(dim=-1)
        token_losses = [
            -log_probs[b, t, label]
            for b in range(2) for t, label in enumerate(labels[b][1:]) if label != -100
        ]
        expected = sum(token_losses) / len(token_losses)
        gradient = to_vector(torch.autograd.grad(expected, list(student.parameters())))

        # First a step on another batch with a learning rate of 0: its gradients stay if
        # zero_grad() is missing. Then the step to check, with a learning rate of 1: SGD
        # subtracts exactly the gradient it is given.
        solution(student, other_batch, other_batch, torch.optim.SGD(student.parameters(), lr=0.0))
        before = to_vector(student.parameters())
        loss = solution(
            student, batch, torch.tensor(labels, device=DEVICE),
            torch.optim.SGD(student.parameters(), lr=1.0),
        )
        used = before - to_vector(student.parameters())

        assert isinstance(loss, float), f"Expected float, got {type(loss)}"
        assert abs(loss - expected) < 0.01, (
            f"Expected a loss of {expected:.3f} for input_ids {batch.tolist()} and "
            f"filtered_labels {labels}, got {loss:.3f}. {hint}"
        )
        assert used.norm() > 0, "No parameters changed. Did you call loss.backward() and optimizer.step()?"
        assert used.norm() < 1.01, \
            f"optimizer.step() used a gradient of norm {used.norm():.1f}. Clip it to norm 1 first."
        assert torch.dist(F.normalize(used, dim=0), F.normalize(gradient, dim=0)) < 0.02, \
            "optimizer.step() used another gradient than that of this loss. Did you call optimizer.zero_grad()?"
    print("  All tests passed!")




# %%


@report
def test_kd_loss(solution: Callable[..., torch.Tensor]):
    """Verify KD loss is 0 when student == teacher, positive otherwise,
    and has the right value for a small example."""
    torch.manual_seed(0)
    t_logits = torch.randn(2, 5, 100, device=DEVICE, requires_grad=False)

    # Case 1: student == teacher → loss should be 0
    s_logits = t_logits.clone().requires_grad_()
    loss_same = solution(s_logits, t_logits, temperature=2.0)
    assert torch.is_tensor(loss_same) and loss_same.dim() == 0, \
        f"Expected scalar tensor, got {loss_same}"
    assert loss_same.item() < 1e-5, \
        f"Expected ~0 when student == teacher, got {loss_same.item()}"

    # Case 2: student != teacher → loss should be positive
    s_logits = torch.randn(2, 5, 100, device=DEVICE, requires_grad=True)
    loss_diff = solution(s_logits, t_logits, temperature=2.0)
    assert loss_diff.item() > 0, f"Expected positive loss, got {loss_diff.item()}"

    # Case 3: gradient flows to student
    loss_diff.backward()
    assert s_logits.grad is not None and (s_logits.grad != 0).any(), \
        "No gradient flowing to student_logits"

    # Case 4: two sentences of two positions, with a vocabulary of two tokens. At T=3 the
    # teacher has p = [0.881, 0.119] and the student q = [0.5, 0.5], so each position gives
    # T² · KL(p || q) = 9 · (0.881 · ln(0.881/0.5) + 0.119 · ln(0.119/0.5)) = 2.95, and
    # each sentence 5.90.
    s_logits = torch.zeros(2, 2, 2, device=DEVICE)
    t_logits = torch.tensor([6.0, 0.0], device=DEVICE).repeat(2, 2, 1)
    loss = solution(s_logits, t_logits, temperature=3.0).item()
    assert abs(loss - 5.90) < 0.02, (
        f"Expected 5.90 for two sentences of two positions, with T² · KL = 2.95 per position, got {loss:.2f}. "
        "Check which distribution is the target, the softmax dimension, the T² factor and the reduction."
    )

    print("  All tests passed!")




# %%


@report
def test_train_step_with_kd(solution: Callable[..., tuple[float, float, float]]):
    """Compare ce, kd and the weight update with values computed position by position."""

    def to_vector(tensors) -> torch.Tensor:
        return torch.nn.utils.parameters_to_vector(tensors).detach()

    def tiny_model(seed: int) -> GPT2LMHeadModel:
        # As in the test of Exercise 3.4.1: no dropout, large random weights
        cfg = GPT2Config(
            vocab_size=20, n_embd=32, n_layer=1, n_head=2, n_positions=8,
            resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, initializer_range=0.5,
        )
        torch.manual_seed(seed)
        return GPT2LMHeadModel(cfg).to(DEVICE)

    student, student_copy, teacher = tiny_model(seed=2), tiny_model(seed=2), tiny_model(seed=3)
    batch = torch.tensor([[3, 7, 11, 5], [19, 13, 12, 15]], device=DEVICE)  # two sentences
    labels = torch.tensor([[3, 7, -100, 5], [19, -100, 12, 15]], device=DEVICE)  # tokens 11 and 13 are masked
    other_batch = torch.tensor([[5, 2, 9, 3], [1, 13, 4, 10]], device=DEVICE)

    # First a step on another batch with a learning rate of 0: its gradients stay if
    # zero_grad() is missing. Then the step to check, with a learning rate of 1: SGD
    # subtracts exactly the gradient it is given.
    solution(
        student, teacher, other_batch, other_batch, torch.optim.SGD(student.parameters(), lr=0.0),
        kd_alpha=KD_ALPHA, temperature=KD_TEMPERATURE,
    )
    before = to_vector(student.parameters())
    total, ce, kd = solution(
        student, teacher, batch, labels, torch.optim.SGD(student.parameters(), lr=1.0),
        kd_alpha=KD_ALPHA, temperature=KD_TEMPERATURE,
    )
    used = before - to_vector(student.parameters())
    for name, val in [("total", total), ("ce", ce), ("kd", kd)]:
        assert isinstance(val, float), f"{name} should be float, got {type(val)}"

    # ce: in the first sentence, position 0 is scored on token 7 and position 2 on token 5;
    # in the second, position 1 on token 12 and position 2 on token 15
    s_logits = student_copy(batch).logits
    log_probs = s_logits.log_softmax(dim=-1)
    expected_ce = -(log_probs[0, 0, 7] + log_probs[0, 2, 5] + log_probs[1, 1, 12] + log_probs[1, 2, 15]) / 4
    assert abs(ce - expected_ce) < 0.01, \
        f"Expected ce = {expected_ce:.3f}, computed as in Exercise 3.4.1, got {ce:.3f}"

    # kd: one KL value per position, summed over a sentence and averaged over the two.
    # The last position has no label, so it may be left out.
    with torch.no_grad():
        t_logits = teacher(batch).logits
    s_log_q, t_log_p = ((z / KD_TEMPERATURE).log_softmax(dim=-1) for z in (s_logits, t_logits))
    kl = KD_TEMPERATURE**2 * (t_log_p.exp() * (t_log_p - s_log_q)).sum(dim=-1)
    expected_kd = min(kl[:, :-1].sum() / 2, kl.sum() / 2, key=lambda k: abs(k - kd))
    assert abs(kd - expected_kd) < 0.01 * expected_kd, (
        f"Expected kd = {expected_kd:.2f} at temperature {KD_TEMPERATURE}, got {kd:.2f}. "
        "Do the logits of teacher and student have the shape (batch, positions, vocabulary) "
        "and the same positions, the masked ones included?"
    )

    expected_total = (1 - KD_ALPHA) * expected_ce + KD_ALPHA * expected_kd
    assert abs(total - expected_total) < 0.01 * expected_total, \
        f"total ({total:.3f}) != (1-α)·ce + α·kd ({expected_total:.3f})"

    gradient = to_vector(torch.autograd.grad(expected_total, list(student_copy.parameters())))
    assert used.norm() > 0, "No parameters changed. Did you call total.backward() and optimizer.step()?"
    assert used.norm() < 1.01, \
        f"optimizer.step() used a gradient of norm {used.norm():.1f}. Clip it to norm 1 first."
    assert torch.dist(F.normalize(used, dim=0), F.normalize(gradient, dim=0)) < 0.02, (
        "optimizer.step() used another gradient than that of total. "
        "Does kd pass a gradient on to the student? Did you call optimizer.zero_grad()?"
    )
    assert all(p.grad is None for p in teacher.parameters()), \
        "The teacher received gradients. Run it inside torch.no_grad()."
    print("  All tests passed!")
