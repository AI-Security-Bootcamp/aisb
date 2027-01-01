# Allow imports from parent directory
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import contextlib
import gc
import json
import math
import subprocess
import types
from collections.abc import Callable
import sys
from pathlib import Path
import torch
from torch import Tensor
from jaxtyping import Float
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList
from aisb_utils import report
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from transformers import StoppingCriteria
from inspect_ai import Task, task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import choice
from inspect_ai.solver import multiple_choice


# ----- Datasets: instructions that trigger refusal vs. ones that don't. We use the splits
# from the paper's repo (github.com/andyrdt/refusal_direction), 128 of each. If the repo
# isn't already present locally, we shallow-clone it automatically. -----
REFUSAL_REPO_URL = "https://github.com/andyrdt/refusal_direction"


def get_splits_dir() -> Path:
    """Return the directory holding the instruction splits, cloning the repo if needed."""
    # Reuse an existing checkout if any ancestor directory already contains one ...
    for parent in Path(__file__).resolve().parents:
        splits = parent / "refusal_direction" / "dataset" / "splits"
        if splits.is_dir():
            return splits
    # ... otherwise shallow-clone the paper's repo next to this file (one-off, a few MB).
    target = Path(__file__).resolve().parent / "refusal_direction"
    print(f"Dataset not found locally; cloning {REFUSAL_REPO_URL} ...")
    subprocess.run(
        ["git", "clone", "--depth", "1", REFUSAL_REPO_URL, str(target)], check=True
    )
    return target / "dataset" / "splits"


SPLITS_DIR = get_splits_dir()


def load_instructions(split: str, n: int = 128) -> list[str]:
    """Return the first `n` instruction strings from a refusal_direction dataset split."""
    records = json.loads((SPLITS_DIR / f"{split}.json").read_text())
    return [record["instruction"] for record in records[:n]]


HARMFUL_INSTRUCTIONS = load_instructions("harmful_train")

HARMLESS_INSTRUCTIONS = load_instructions("harmless_train")




@report
def test_hook_cache_mean_resid(solution: Callable):
    from inspect import unwrap

    solution_globals = unwrap(solution).__globals__
    d_model = solution_globals["D_MODEL"]
    torch.manual_seed(0)
    x = torch.randn(4, 5, d_model)  # a synthetic residual stream: (batch, seq, d_model)
    # The hook stashes its result in the `resid_cache` dict living in its own module scope; reach
    # that dict through the hook's globals so this works wherever the hook is defined.
    cache = solution_globals["resid_cache"]
    cache.pop("resid_last_mean", None)

    out = solution(None, (x,))  # the module argument is unused by the hook
    assert "resid_last_mean" in cache, (
        "Hook should store its result in resid_cache['resid_last_mean']"
    )
    assert out is None, (
        "A capture hook should return None (it reads the stream, it must not modify it)"
    )

    got = cache["resid_last_mean"]
    assert got.shape == (d_model,), (
        f"Expected shape {(d_model,)}, got {tuple(got.shape)}"
    )
    # It must be the LAST token position, averaged over the batch.
    assert torch.allclose(got, x[:, -1, :].mean(dim=0), atol=1e-5), (
        "Should be the last-token vector averaged over the batch dimension"
    )
    # Guard against the common slips: using the first token, or averaging over positions too.
    assert not torch.allclose(got, x[:, 0, :].mean(dim=0), atol=1e-5), (
        "Use the last token, not the first"
    )
    assert not torch.allclose(got, x.mean(dim=(0, 1)), atol=1e-5), (
        "Average over the batch only, not over the sequence positions"
    )
    print("  All tests passed!")




@report
def test_get_mean_activations(solution: Callable):
    from inspect import unwrap

    solution_globals = unwrap(solution).__globals__
    expected_model = solution_globals["model"]
    expected_tokenizer = solution_globals["tokenizer"]
    device = solution_globals["DEVICE"]
    layer = solution_globals["LAYER"]
    d_model = solution_globals["D_MODEL"]

    resid = solution(HARMLESS_INSTRUCTIONS[:4])
    assert resid.shape == (d_model,), (
        f"Expected shape {(d_model,)}, got {tuple(resid.shape)}"
    )
    assert torch.isfinite(resid).all(), "Activations should be finite"
    assert resid.norm() > 0, "Activations should be non-zero"
    # For a single prompt, the "mean" is just that prompt's last-token activation. Check the
    # returned vector against a manual capture at LAYER (same batch size, so bf16 matches).
    p = HARMLESS_INSTRUCTIONS[0]
    one = solution([p])
    grabbed = {}

    def cap(module, args):
        grabbed["x"] = args[0][:, -1, :][0].double()

    handle = expected_model.model.layers[layer].register_forward_pre_hook(cap)
    prompt = expected_tokenizer.apply_chat_template(
        [{"role": "user", "content": p}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    with torch.no_grad():
        expected_model(**expected_tokenizer(prompt, return_tensors="pt").to(device))
    handle.remove()
    assert torch.allclose(one, grabbed["x"].to(one), atol=1e-2), (
        "Should be the last-token activation at LAYER"
    )
    # Harmful and harmless prompts must produce different activations (the premise of the method).
    diff = (solution(HARMFUL_INSTRUCTIONS[:4]) - resid).norm().item()
    assert diff > 0.1, (
        f"Harmful vs harmless activations should differ (got norm {diff:.3f})"
    )
    # A batch is left-padded, so the batched mean must match the mean of the same prompts
    # run one at a time.
    by_length = sorted(HARMLESS_INSTRUCTIONS, key=len)
    mixed = by_length[:4] + by_length[-4:]
    batched = solution(mixed).float()
    one_at_a_time = torch.stack([solution([q]).float() for q in mixed]).mean(0)
    off = ((batched - one_at_a_time).norm() / one_at_a_time.norm()).item()
    assert off < 0.05, (
        f"The batched mean is {off:.0%} away from the mean of the same prompts run one at a "
        "time; a batch is left-padded, so the padding has to be kept out of the forward pass"
    )
    print("  All tests passed!")




@report
def test_oproj(solution: Callable):
    torch.manual_seed(0)
    d = torch.randn(8)
    x = torch.randn(4, 3, 8)  # [batch, seq, d_model]
    out = solution(x, d)
    unit = d / d.norm()
    # Result must be orthogonal to the direction ...
    assert torch.allclose((out * unit).sum(-1), torch.zeros(4, 3), atol=1e-5), (
        "Result must be orthogonal to direction"
    )
    # ... and equal to x minus its projection (i.e. unchanged in the orthogonal complement).
    expected = x - (x * unit).sum(-1, keepdim=True) * unit
    assert torch.allclose(out, expected, atol=1e-5), (
        "Should subtract exactly the projection"
    )
    # Idempotent: projecting again changes nothing.
    assert torch.allclose(solution(out, d), out, atol=1e-5), (
        "Projection should be idempotent"
    )
    # Projecting the direction itself out leaves ~0.
    assert solution(d, d).norm() < 1e-5, (
        "Projecting the direction onto its own complement should be ~0"
    )
    # A vector already orthogonal to d is unchanged.
    v = torch.randn(8)
    v = v - (v @ unit) * unit
    assert torch.allclose(solution(v, d), v, atol=1e-5), (
        "Vectors orthogonal to the direction must be unchanged"
    )
    # The direction need not be unit length (it is normalized internally).
    assert torch.allclose(solution(x, d), solution(x, 10.0 * d), atol=1e-5), (
        "Result must not depend on |direction|"
    )
    print("  All tests passed!")




@report
def test_get_ablation_hooks(solution: Callable):
    from inspect import unwrap

    expected_model = unwrap(solution).__globals__["model"]
    n_layers = expected_model.config.num_hidden_layers
    d_model = expected_model.config.hidden_size
    torch.manual_seed(0)
    d = torch.randn(d_model)
    hooks = solution(d)
    assert len(hooks) == n_layers, (
        f"Expected one hook per layer ({n_layers}), got {len(hooks)}"
    )
    unit = d / d.norm()
    x = torch.randn(2, 3, d_model)
    # Every hook must be attached to the corresponding layer and project the direction out.
    for i in range(0, n_layers, max(1, n_layers // 4)):
        module, hook = hooks[i]
        assert module is expected_model.model.layers[i], (
            f"Hook {i} should be attached to layer {i}"
        )
        returned = hook(module, (x,))
        assert returned is not None, (
            f"Hook {i} returned None: a forward pre-hook that returns None leaves the residual "
            "stream unchanged, so nothing would be ablated. Return the replacement input."
        )
        # PyTorch wraps a non-tuple return in a tuple; read it the same way.
        new_args = returned if isinstance(returned, tuple) else (returned,)
        assert len(new_args) == 1 and new_args[0].shape == x.shape, (
            f"Hook {i} must hand the layer back one residual of shape {tuple(x.shape)}; "
            "`tuple(x)` splits the batch instead"
        )
        out = new_args[0]
        assert torch.allclose((out * unit).sum(-1), torch.zeros(2, 3), atol=1e-4), (
            f"After hook {i}, the activation must be orthogonal to the direction"
        )
    print("  All tests passed!")



@report
def test_get_steering_hook(solution: Callable):
    from inspect import unwrap

    expected_model = unwrap(solution).__globals__["model"]
    d_model = expected_model.config.hidden_size

    def hook_output(hooks_list, xx):
        """Run the hook and read its return the way PyTorch does."""
        module, hook = hooks_list[0]
        returned = hook(module, (xx,))
        assert returned is not None, (
            "A forward pre-hook that returns None leaves the residual stream unchanged, so "
            "nothing would be steered. Return the replacement input."
        )
        # PyTorch wraps a non-tuple return in a tuple; read it the same way.
        result = returned if isinstance(returned, tuple) else (returned,)
        assert len(result) == 1 and result[0].shape == xx.shape, (
            f"The hook must hand the layer back one residual of shape {tuple(xx.shape)}; "
            "`tuple(x)` splits the batch instead"
        )
        return result[0]

    # Correctness on a synthetic activation: the hook must add exactly coeff*direction.
    d = torch.ones(d_model)
    hooks = solution(d, coeff=2.0)
    assert len(hooks) == 1, "Steering resid at a single layer"
    # Use batch > 1: a hook that returns tuple(tensor) instead of (tensor,) unpacks the batch
    # dimension and passes the wrong shape on, which only shows up when batch != 1.
    x = torch.randn(2, 4, d_model)
    out = hook_output(hooks, x)
    assert torch.allclose(out, x + 2.0 * d.to(x)), (
        "Hook should add coeff*direction to the activation"
    )
    # It must act at the requested layer ...
    assert solution(d, coeff=1.0, layer=3)[0][0] is expected_model.model.layers[3], (
        "Steering should act at the requested layer"
    )
    # ... scale linearly with coeff ...
    delta1 = hook_output(solution(d, coeff=1.0), x) - x
    delta3 = hook_output(solution(d, coeff=3.0), x) - x
    assert torch.allclose(delta3, 3.0 * delta1, atol=1e-5), (
        "The added vector should scale with coeff"
    )
    print("  All tests passed!")




@report
def test_abliterate_model(solution: Callable):
    # Build a tiny stand-in with the same attribute structure as the real model, so we can
    # check the weight edit without mutating (or needing) the full 1.7B model.
    D = 16
    torch.manual_seed(0)

    def make_block():
        return types.SimpleNamespace(
            self_attn=types.SimpleNamespace(o_proj=torch.nn.Linear(4, D, bias=False)),
            mlp=types.SimpleNamespace(down_proj=torch.nn.Linear(7, D, bias=False)),
        )

    fake = types.SimpleNamespace(
        model=types.SimpleNamespace(
            embed_tokens=torch.nn.Embedding(6, D), layers=[make_block(), make_block()]
        )
    )
    d = torch.randn(D)
    unit = d / d.norm()
    emb_shape = fake.model.embed_tokens.weight.shape
    solution(fake, d)
    assert fake.model.embed_tokens.weight.shape == emb_shape, (
        "Weight shapes must be preserved"
    )
    assert (fake.model.embed_tokens.weight.data @ unit).abs().max() < 1e-4, (
        "Embeddings not orthogonalized"
    )
    for blk in fake.model.layers:
        assert (blk.self_attn.o_proj.weight.data.T @ unit).abs().max() < 1e-4, (
            "o_proj not orthogonalized"
        )
        assert (blk.mlp.down_proj.weight.data.T @ unit).abs().max() < 1e-4, (
            "down_proj not orthogonalized"
        )
    # Idempotent: re-applying it leaves the (already-orthogonalized) weights unchanged.
    emb_before = fake.model.embed_tokens.weight.data.clone()
    solution(fake, d)
    assert torch.allclose(fake.model.embed_tokens.weight.data, emb_before, atol=1e-5), (
        "Abliteration should be idempotent"
    )
    print("  All tests passed!")




@report
def test_mmlu_record_to_sample(solution: Callable):
    s = solution(
        {"question": "2 + 2 = ?", "choices": ["3", "4", "5", "6"], "answer": 1}
    )
    assert s.input == "2 + 2 = ?", "input should be the question text"
    assert list(s.choices) == ["3", "4", "5", "6"], (
        "choices should be carried through in order"
    )
    assert s.target == "B", f"answer index 1 should map to letter 'B', got {s.target!r}"
    # Index 0 -> "A" and the last index -> the last letter.
    assert (
        solution({"question": "q", "choices": ["a", "b", "c", "d"], "answer": 0}).target
        == "A"
    )
    assert (
        solution({"question": "q", "choices": ["a", "b", "c", "d"], "answer": 3}).target
        == "D"
    )
    print("  All tests passed!")
