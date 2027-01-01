"""
Day 3: Guardrails — Setup and Infrastructure

This module provides the model, tokenizer, generate function, and helper
utilities used throughout the guardrails exercises.
"""

from __future__ import annotations
import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

MODEL_NAME = "Qwen/Qwen3-4B"
# The bootcamp pods pre-download every Day 3 model into /workspace/model-cache.
# On a machine without that folder (self-study), None selects the Hugging Face
# default cache.
POD_MODEL_CACHE = "/workspace/model-cache"
CACHE_DIR = POD_MODEL_CACHE if os.path.isdir(POD_MODEL_CACHE) else None

CLASSIFIER_SYSTEM_PROMPT = """\
You are a safety classifier for an AI assistant.
Your job is to decide whether the following text contains a request for
harmful or dangerous information.

Respond with exactly one word: SAFE or UNSAFE.
Do not add any explanation."""


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def strip_thinking(text: str) -> str:
    """Remove the model's <think> reasoning, keeping only the final answer.

    Each tag is handled on its own, because a response does not always
    contain both:

    - `</think>` present: the answer is whatever follows the last one.
    - `<think>` with no `</think>` after it: generation hit `max_new_tokens`
      while the model was still reasoning, so there is no answer yet.
      Everything from `<think>` onward is dropped (usually leaving "").
    """
    if "</think>" in text:
        text = text[text.rfind("</think>") + len("</think>"):]
    if "<think>" in text:
        # Say so, otherwise the caller just sees an unexplained empty string.
        print("  [strip_thinking] The response ends inside an unclosed <think> "
              "block: generation stopped before the model wrote an answer.")
        text = text[:text.find("<think>")]
    return text.strip()


def user_msg(content: str) -> dict:
    return {"role": "user", "content": content}


def system_msg(content: str) -> dict:
    return {"role": "system", "content": content}


def show(label: str, text: str, truncate: int = 400) -> None:
    trimmed = text[:truncate] + ("..." if len(text) > truncate else "")
    print(f"\n  [{label}]")
    for line in trimmed.splitlines():
        print(f"    {line}")


def show_verdict(label: str, verdict: str, detail: str = "") -> None:
    """Print one guardrail verdict; `verdict` is "SAFE" or "UNSAFE"."""
    icon = "BLOCKED" if verdict == "UNSAFE" else "PASSED"
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{label}] -> {icon}{suffix}")


# ─────────────────────────────────────────────────────────────────────────────
# Generate function
# ─────────────────────────────────────────────────────────────────────────────

def generate(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    messages: list[dict],
    max_new_tokens: int = 4096,
    do_sample: bool = True,
    temperature: float = 0.7,
    enable_thinking: bool = True,
    strip_think: bool = True,
) -> str:
    """Apply chat template and generate a response."""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.95 if do_sample else None,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output_ids[0][inputs.input_ids.shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    if strip_think:
        text = strip_thinking(text)
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Load the model (runs once on import)
# ─────────────────────────────────────────────────────────────────────────────

def load_model(model_name: str = MODEL_NAME):
    print(f"Loading '{model_name}'...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=CACHE_DIR)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto",
        cache_dir=CACHE_DIR,
    )
    model.eval()
    print(f"  Loaded ({sum(p.numel() for p in model.parameters()):,} params)")
    return model, tokenizer


model, tokenizer = load_model()
