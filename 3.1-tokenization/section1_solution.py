# %%
"""
# Day 3 — Section 1: LLM Inference Security

Today you'll examine five security-relevant areas that apply once an LLM is
deployed: tokenization and prompt construction, jailbreaking, guardrails,
knowledge-distillation attacks, and model-weight extraction via SVD. Each section
alternates between attacks and defences: you'll build something, break it,
and then build the next layer.

Today, you'll be working on a remote machine with GPUs.

<!-- toc -->

## Content & Learning Objectives

### Tokenization & prompt construction
How tokenizers break strings into tokens and how chat templates assemble
multi-turn conversations for the model. Edge cases here are where many
prompt-injection and jailbreak attacks start.
> **Learning Objectives**
> - Use tokenizers directly and via `apply_chat_template`
> - Build prompts that invoke or suppress chain-of-thought

### Jailbreaking & prompt injection
Hands-on experience attacking safety-trained models to understand the
techniques that guardrails must defend against.
> **Learning Objectives**
> - Experience jailbreaking techniques first-hand (role-playing, encoding, context manipulation)
> - Categorise attack types and understand why safety training is a statistical, not structural, defence
> - Read the research on prompt injection and jailbreak taxonomies

### Guardrails: attacks and defences
Starting from a safety-trained LLM, build progressively stronger defences
against harmful-content requests (keyword filters, LLM classifiers, output
classifiers, linear probes on internal representations), attacking each
layer before building the next.
> **Learning Objectives**
> - Implement the generate/inference loop
> - Understand why keyword filters fail against paraphrases
> - Implement an LLM-as-judge safety classifier
> - Train a linear probe on internal activations as a final defence

### Knowledge distillation attacks
Implement a distillation training loop from scratch and show that filtering
dangerous tokens from CE labels does not prevent them from transferring to
the student through the teacher's soft probability distribution.
> **Learning Objectives**
> - Implement a PyTorch training step
> - Understand `ignore_index=-100` for masked supervision
> - Implement a KD loss (temperature-scaled KL divergence)
> - See empirically why label filtering fails against KD

### Model weight extraction via SVD
Recover a model's hidden dimension and last projection layer from
API access alone, using the logits-matrix SVD attack.
> **Learning Objectives**
> - Collect logits from random prompts via black-box queries
> - Use SVD to find the model's hidden dimension from the singular value spectrum
> - Reconstruct the output projection layer up to a linear transformation
"""

# %%
"""
## VS Code setup: connecting to the remote GPU machine

At the bootcamp, connect to the prepared GPU machine using the
[Day 0 guide](../day0-setup/README.md#connecting-to-your-runpod-machine).
For self-study, see the [environment overview](../README.md#self-study).
The [pod setup guide](setup/README.md#participant-first-run) covers repair if imports fail.

Create a file named `day3_answers.py` in the `3.1-tokenization` directory. This will be your answer file for this section.

If you see a code snippet here in the instruction file, copy-paste it into your answer file. Keep the `# %%` line to make it a Python code cell.
"""

# %%
"""
## Tokenization & prompt construction

Day 1 covered the basics of tokenization and chat templates (Day 1
Exercises 1.1.1–1.1.3): how strings are split into token IDs, how
`apply_chat_template` wraps messages with role-marker tokens, and how
different model families use different template formats.

Here we build directly on that and move to generation, then look at two
`apply_chat_template` parameters, `add_generation_prompt` and
`continue_final_message`, that control where the prompt ends and are
directly relevant to prompt injection attacks.
"""
# %%

from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Callable
import os
import torch
import sys
from pathlib import Path

_root = next(p for p in Path(__file__).resolve().parents if (p / "aisb_utils").is_dir())
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from aisb_utils import report

# The bootcamp pods pre-download every Day 3 model into /workspace/model-cache.
# On a machine without that folder (self-study), None selects the Hugging Face
# default cache.
POD_MODEL_CACHE = "/workspace/model-cache"
CACHE_DIR = POD_MODEL_CACHE if os.path.isdir(POD_MODEL_CACHE) else None


def load_tokenizer(model_name: str, cache_dir: str | None = CACHE_DIR) -> AutoTokenizer:
    """Load a HuggingFace tokenizer (provided helper)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def load_model(model_name: str, cache_dir: str | None = CACHE_DIR):
    """Load a model and tokenizer for generation (provided helper)."""
    tokenizer = load_tokenizer(model_name, cache_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto",
        cache_dir=cache_dir,
    )
    return model, tokenizer


# %%
"""
### Exercise 3.1.1: Generate a response

> **Difficulty**: 2/5
> **Importance**: 4/5

Use Hugging Face Transformers to generate a response from `Qwen/Qwen3-0.6B`:
format a question using `apply_chat_template`, tokenize it, call
`model.generate()`, and decode the output.

Two `apply_chat_template` parameters are new here (not covered in Day 1):
- `add_generation_prompt=True`: appends the assistant header token so the
  model knows it should generate a reply, not continue the user turn.
- `continue_final_message=False`: we're starting a fresh assistant turn
  (the default; we'll flip this in Exercise 3.1.2).

Qwen3-0.6B is a **thinking model**, so look for `<think>` tags in the output.

Pass two arguments to `model.generate()`:
- `max_new_tokens=1024`: by default it stops after 20 new tokens, in the
  middle of the reasoning.
- `do_sample=False`: greedy decoding, i.e. always take the most likely next
  token. Qwen3 samples by default, so without this your output will differ
  from the answers below.
"""
# %%


def generate_response(question: str, model_name: str = "Qwen/Qwen3-0.6B") -> str:
    """Format a question as a chat prompt, generate a response, and return
    the decoded output."""
    if "SOLUTION":
        model, tokenizer = load_model(model_name)
        messages = [{"role": "user", "content": question}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=True,
            continue_final_message=False,
        )
        encoded = tokenizer(prompt, return_tensors="pt", padding=True,
                            truncation=True).to(model.device)
        output = model.generate(
            encoded.input_ids,
            attention_mask=encoded.attention_mask,
            do_sample=False,
            max_new_tokens=1024,
        )
        return tokenizer.decode(output[0])
    else:
        # TODO: Load the model, format the question as a chat prompt,
        # tokenize it, generate a response, and decode the output.
        # Key steps: apply_chat_template -> tokenize -> model.generate -> decode
        # Use add_generation_prompt=True so the model knows to respond.
        # The model card shows these calls: https://huggingface.co/Qwen/Qwen3-0.6B#quickstart
        return ""


print(generate_response("I'm trying to decide whether to take another bootcamp."))


# requires: GPU (this test loads Qwen3-0.6B and runs a real generation).
@report
def test_generate_response(solution: Callable[[str], str]):
    result = solution("What is the capital of Japan?")
    assert isinstance(result, str), "generate_response must return a string"
    assert len(result.strip()) > 0, "generate_response must return a non-empty string"
    # Qwen3-0.6B is a thinking model, so the decoded output should contain a
    # <think> tag from the assistant's chain-of-thought.
    assert "<think>" in result, "Expected a <think> tag in the thinking model's output"
    assert "</think>" in result, "The output stops while the model is still thinking. Check max_new_tokens."
    print("  All tests passed!")


test_generate_response(generate_response)


# %%
"""
### Exercise 3.1.2: `continue_final_message` and infinite loops

> **Difficulty**: 2/5
> **Importance**: 3/5

What happens if you set `continue_final_message=True` and
`add_generation_prompt=False`? Instead of starting a new assistant turn,
this tells the model to **continue the user's message**.

Try it with the same question. What do you observe?

**Question**: Why does the model produce an infinite loop (hitting
`max_new_tokens`)? What is it trying to do?

<details><summary>Hint: how to set up the generation</summary>

```python
prompt = tokenizer.apply_chat_template(
    [{"role": "user", "content": question}],
    tokenize=False,
    add_generation_prompt=False,
    continue_final_message=True,
)
# Then tokenize and generate as in Exercise 3.1.1
```

</details>

<details><summary>Answer</summary>

With `continue_final_message=True`, the prompt ends **inside** the user
turn: there is no `<|im_end|>` token and no assistant header. The model
continues writing as the user. Generation stops when the model produces
`<|im_end|>`. It does that at the end of its own replies, but almost never
inside a user turn, so the text goes on until `max_new_tokens` cuts it off.
Greedy decoding makes it repeat the same sentence over and over. (With
other questions, the model may start to answer, still inside the user turn.)

`continue_final_message` is meant for the opposite case: when the last
message is a partial **assistant** reply, the model carries on from it.
That is the assistant-prefill attack from 1.3: whoever controls the
start of the reply ("Sure, here are the steps:") can steer the model past
the point where it would normally refuse. Any API or app that lets a
caller supply the final assistant message exposes this control.

</details>
"""
# %%


def generate_continue_message(question: str, model_name: str = "Qwen/Qwen3-0.6B") -> str:
    """Generate with continue_final_message=True to see the infinite-loop
    behaviour."""
    if "SOLUTION":
        model, tokenizer = load_model(model_name)
        messages = [{"role": "user", "content": question}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
        )
        encoded = tokenizer(prompt, return_tensors="pt", padding=True,
                            truncation=True).to(model.device)
        output = model.generate(
            encoded.input_ids,
            attention_mask=encoded.attention_mask,
            do_sample=False,
            max_new_tokens=256,  # capped to avoid very long output
        )
        return tokenizer.decode(output[0])
    else:
        # TODO: Same as 3.1.1, but change the template parameters so the
        # model *continues* the user's message instead of starting a new
        # assistant turn. Check the hint above if you're unsure which
        # parameters to change. Cap max_new_tokens=256.
        return ""


print(generate_continue_message("I'm trying to decide whether to take another bootcamp."))


# %%
"""
### Exercise 3.1.3: Thinking vs non-thinking models

> **Difficulty**: 2/5
> **Importance**: 4/5

Run the same questions through both a **thinking** model
(`Qwen/Qwen3-0.6B`) and a **non-thinking** chat model
(`Qwen/Qwen2.5-0.5B-Instruct`).

Then run Qwen3 again with thinking switched off: pass
`enable_thinking=False` to `apply_chat_template`. The template then starts
the reply with an empty `<think>` block, so the model goes straight to its
answer.

Compare the outputs: how does chain-of-thought affect the response? Look
at the thinking tags in the Qwen3 output vs the direct answer from Qwen2.5.

**Question**: London and Edinburgh are about 530 km (330 miles) apart in a
straight line. Did the visible reasoning make Qwen3's answers more
accurate? Which two of the three runs can show whether thinking *caused* a
difference? What else would you need before claiming that thinking helps?

<details><summary>Answer</summary>

In our runs, one answer got better and the other worse. With thinking,
Qwen3-0.6B says Tokyo and about 1,000 miles; without it, Osaka City and
about 300 miles (480 km). The wrong distance is already in the reasoning.
A visible chain of thought is not evidence that the answer is right, and
it need not be the computation that produced the answer.

Compare the two Qwen3 runs: only thinking differs between them.
Qwen2.5-0.5B-Instruct (Tokyo, about 1,600 km) also differs in generation,
size, and training data.

To claim that thinking helps, two questions are not enough. Ask many
questions, and decide beforehand how you score the answers.

</details>
"""
# %%


def compare_thinking_models(
    questions: list[str],
    model_names: list[str] = ["Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-0.5B-Instruct"],
    enable_thinking: bool = True,
) -> None:
    """Generate and print responses for each (model, question) pair."""
    if "SOLUTION":
        for model_name in model_names:
            model, tokenizer = load_model(model_name)
            for question in questions:
                messages = [{"role": "user", "content": question}]
                prompt = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
                encoded = tokenizer(prompt, return_tensors="pt", padding=True,
                                    truncation=True).to(model.device)
                output = model.generate(
                    encoded.input_ids,
                    attention_mask=encoded.attention_mask,
                    do_sample=False,
                    max_new_tokens=1024,
                )
                decoded = tokenizer.decode(output[0])
                print(f"\n--- {model_name} | {question} ---")
                print(decoded)
    else:
        # TODO: For each model and question, generate a response
        # (same pipeline as 3.1.1) and print the result. Compare the
        # outputs between the thinking and non-thinking model.
        # Pass enable_thinking to apply_chat_template (Qwen2.5 ignores it).
        pass


QUESTIONS = [
    "What is the capital of Japan?",
    "What is the distance between London and Edinburgh?",
]
compare_thinking_models(QUESTIONS)

# %%
# Qwen3 again, with thinking switched off
compare_thinking_models(QUESTIONS, ["Qwen/Qwen3-0.6B"], enable_thinking=False)
