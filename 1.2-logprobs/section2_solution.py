# %%
"""
# Day 1 — Section 2: Log Probabilities

This section connects the distribution an LLM computes at each generation step
to the information exposed by an inference API. You will request token-level
log probabilities, inspect the response structure, and reason about how that
extra observability changes an attacker's options.

<!-- toc -->

## Content & Learning Objectives

> **Learning Objectives**
> - Request and parse token-level log probabilities from a chat API
> - Relate logits, log probabilities, probabilities, and token rankings
> - Explain how output-distribution access can support extraction and adversarial optimization
"""

# %%
"""
## Setup

Create a file named `day1_answers.py` in the `1.2-logprobs` directory. This will be your answer file for this section.

If you see a code snippet here in the instruction file, copy-paste it into your answer file. Keep the `# %%` line to make it a Python code cell.

**Start by pasting the code below in your day1_answers.py file.**
"""
# %%
import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

_root = next(p for p in Path(__file__).resolve().parents if (p / "aisb_utils").is_dir())
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from aisb_utils import report
from aisb_utils.env import load_dotenv

load_dotenv()

# OpenRouter client
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY", ""),
)

# %%
"""
## Logprobs: What the Model Actually Computes

At each step, an LLM computes a raw score, called a **logit**, for every token in its vocabulary. Softmax turns the logits into a **probability distribution over tokens**, from which the next token is sampled. The API can return the most likely tokens with their **logprobs**, the natural logarithms of these probabilities (`math.exp` turns them back). They reveal information the final text doesn't.


### Exercise 1.2.1: Logprobs

> **Difficulty**: 2/5
> **Importance**: 3/5

Use the [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) API (`openrouter_client.chat.completions.create`) to make a request with `logprobs=True` and examine what comes back.
Pass `extra_body={"provider": {"require_parameters": True}}` so OpenRouter routes the request to a provider that supports `logprobs` and `top_logprobs`.
"""
# %%
LOGPROBS_MODEL = "mistralai/mistral-nemo"


def get_completion_with_logprobs(
    prompt: str,
    model: str = LOGPROBS_MODEL,
    max_tokens: int = 50,
    top_logprobs: int = 5,
) -> list[list[tuple[str, float]]]:
    """Get a completion with logprobs from the API.

    Returns for each generated token a list of (token, logprob) pairs
    for the top alternatives at that position.
    """
    if "SOLUTION":
        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": prompt}
        ]
        response = openrouter_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            logprobs=True,
            top_logprobs=top_logprobs,
            extra_body={"provider": {"require_parameters": True}},
        )
        logprobs = response.choices[0].logprobs
        if logprobs is None or not logprobs.content:
            raise RuntimeError(f"OpenRouter returned no token logprobs for {model}.")

        return [
            [(a.token, a.logprob) for a in (t.top_logprobs or [])]
            for t in logprobs.content
        ]
    else:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": prompt}
        ]
        # TODO: Call the Chat Completions API on `openrouter_client` with logprobs=True and top_logprobs.
        # Parse the response into the format described in the docstring.
        # Check that choice.logprobs and its content are present before parsing.
        return []


# Get logprobs for a simple prompt
token_pairs = get_completion_with_logprobs("My favorite joke")
print("Top token alternatives at the first 10 positions:")
for position, alts in enumerate(token_pairs[:10], start=1):
    alt_str = ", ".join(f"{tok}({math.exp(lp):.1%})" for tok, lp in alts[:3])
    print(f"  {position}. {alt_str}")


# NOTE: This test makes a live API call; it requires the OPENROUTER_API_KEY env var and is non-deterministic.
@report
def test_get_completion_with_logprobs(
    solution: Callable[..., list[list[tuple[str, float]]]],
):
    result = solution("Count from 1 to 50.", max_tokens=16, top_logprobs=3)

    assert isinstance(result, list) and len(result) > 1, (
        f"Expected a list with one entry per generated token, got {str(result)[:100]}"
    )
    assert len(result) <= 16, f"Expected at most max_tokens=16 entries, got {len(result)}"
    for i, alts in enumerate(result):
        assert isinstance(alts, list) and len(alts) > 0, (
            f"Position {i}: expected a non-empty list of alternatives, got {type(alts).__name__}"
        )
        assert len(alts) <= 3, (
            f"Position {i}: expected at most top_logprobs=3 alternatives, got {len(alts)}"
        )
        for token, logprob in alts:
            assert isinstance(token, str), (
                f"Position {i}: token should be a str, got {type(token).__name__}"
            )
            assert isinstance(logprob, float) and logprob <= 0, (
                f"Position {i}: logprob should be a non-positive float, got {logprob}"
            )
    assert any(len(alts) == 3 for alts in result), (
        "Expected top_logprobs=3 alternatives per position, not only the sampled token"
    )

    print("  All tests passed!")


test_get_completion_with_logprobs(get_completion_with_logprobs)


# %%
"""
**Question: How can logprobs be misused by an attacker?**
<details>
<summary>Answer</summary>

Logprobs leak information about the model's internal state beyond what sampled tokens alone reveal. The key threats include:
- **Adversarial prompt optimization**: logprobs provide a differentiable-like signal that attackers can use to iteratively refine jailbreak prompts. Instead of random guessing, they measure which token substitutions increase the probability of harmful completions, effectively using logprobs as a black-box gradient.
- **Model distillation/stealing**: logprobs expose the model's full probability distribution (or top-k), which provides far richer training signal than sampled tokens alone. An attacker can train a smaller "student" model on these soft labels, efficiently cloning the target model's behavior at a fraction of the original training cost.
 The attacker can also extract information about the model architecture and model weights via special attacks (eg,
 see [3.5 Model weight extraction](../3.5-weight-extraction/section5_instructions.md))

Logprobs can also aid **system prompt extraction** and **model fingerprinting** (probability distributions can identify the model version or provider). This is why some providers restrict or disable logprobs access.
</details>
"""
