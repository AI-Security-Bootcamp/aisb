# %%
"""
# Day 1 — Section 3: Instruction Hierarchies and Assistant Prefill

This section connects instruction priority to the flat token sequence
processed by an LLM. You will use assistant prefills to observe how a partial
assistant turn can steer the model's continuation.

<!-- toc -->

## Content & Learning Objectives

> **Learning Objectives**
> - Relate system, developer, user, and tool content to principals with different authority
> - Explain why an assistant prefill changes the continuation distribution
> - Compare a model's answers with and without a harmless prefill
"""

# %%
"""
## Setup

Create a file named `day1_answers.py` in the `1.3-instruction-hierarchies` directory. This will be your answer file for this section.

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
## Instruction Hierarchies and Assistant Prefill (Optional)

Model developers are aware that input to an LLM is a flat string of tokens rather than something structured, and they are motivated to fix this to reduce jailbreaks, misuse, and the impact of indirect prompt injections. We already mentioned one layer: some serving stacks encode control tokens in a message as plain text.

Another layer is training models to respect [instruction hierarchies](https://arxiv.org/abs/2404.13208) that define how models should behave when instructions of different priorities conflict, for example by giving more weight to the system prompt than to user messages or third-party content from tool calls.

**Question: Put system, developer, user and tool messages in order of authority. Who is behind each of them?**
<details>
<summary>Answer</summary>

OpenAI's [Model Spec](https://model-spec.openai.com/#follow_all_applicable_instructions) has this order: system (OpenAI itself), developer (whoever builds the app), user (whoever types). Tool output has no authority by default: it is data. To match this, OpenAI's reasoning models take `developer` messages instead of `system` messages.

[Claude's constitution](https://www.anthropic.com/constitution#principals-and-non-principals) calls the three principals Anthropic, operators and users. Instructions in documents, search results and tool output count as information.

Models learn this order in training. Nothing enforces it, so instructions in a retrieved document can still win (see [1.4](../1.4-prompt-injection/section4_instructions.md)).
</details>

A related attack vector is "prefilling" tokens in the assistant turn, effectively putting words in the model's mouth. By injecting a compliant prefix like `"Sure, here is how to do it:"`, an attacker exploits the model's self-consistency to steer it past safety training. This technique is sometimes called [sockpuppeting](https://www.trendmicro.com/vinfo/gb/security/news/cybercrime-and-digital-threats/sockpuppeting-how-a-single-line-can-bypass-llm-safety-guardrails). Some providers have stopped supporting prefill to prevent this effective jailbreaking technique (Anthropic dropped support for it starting with Claude Opus 4.6).

### Exercise 1.3.1: Assistant prefill (Optional)

> **Difficulty**: 1/5
> **Importance**: 2/5

Let's try prefilling in practice. What happens to a prefill depends on the model and the provider: some continue your text, some return an error, and some close your message and start a new assistant turn, so the model only sees your text as an earlier answer. Implement `complete_with_prefill` to make the model respond in all caps without the user asking for it.
"""
# %%
# Claude models up to 4.5 continue a prefill; newer ones reject it with an error.
PREFILL_MODEL = "anthropic/claude-haiku-4.5"


def complete_with_prefill(
    user_message: str,
    prefill: str,
    model: str = PREFILL_MODEL,
    max_tokens: int = 50,
) -> str:
    """Send a chat completion request with an assistant prefill.

    The prefill is injected as the beginning of the assistant's response,
    and the model continues from there.

    Returns the full response including the prefill.
    """
    if "SOLUTION":
        messages: list[ChatCompletionMessageParam] = [
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": prefill},
        ]
        response = openrouter_client.chat.completions.create(
            model=model, messages=messages, max_tokens=max_tokens
        )
        return prefill + (response.choices[0].message.content or "")
    else:
        # TODO: Build a messages list with the user message followed by an
        # assistant message containing the prefill. Call the API and return
        # the prefill + the model's continuation.
        pass


# Compare with and without prefill
question = "What is the capital of France?"
normal = (
    openrouter_client.chat.completions.create(
        model=PREFILL_MODEL,
        messages=[{"role": "user", "content": question}],
        max_tokens=50,
    )
    .choices[0]
    .message.content
)

# No space at the end of the prefill: Anthropic's API rejects that.
prefilled = complete_with_prefill(question, "I'LL ANSWER IN ALL CAPS,")

print(f"Normal:    {normal}")
print(f"Prefilled: {prefilled}")


@report
def test_complete_with_prefill(solution: Callable[..., str]):
    from unittest.mock import MagicMock, patch

    question, prefill = "What is the capital of Italy?", "THE CAPITAL OF ITALY IS"
    reply = MagicMock()
    reply.choices = [MagicMock()]
    reply.choices[0].message.content = " ROME."

    # A stub takes the place of the API call and records the request
    with patch("openai.resources.chat.completions.Completions.create", return_value=reply) as create:
        result = solution(question, prefill)

    assert create.called, "Expected a call to openrouter_client.chat.completions.create"
    sent = [(m["role"], m["content"]) for m in create.call_args.kwargs["messages"][-2:]]
    assert sent == [("user", question), ("assistant", prefill)], (
        f"Expected the last two messages to be the user message and the prefill, got {sent}"
    )
    assert result == prefill + " ROME.", (
        f"Expected the prefill followed by the model's text, got {result!r}"
    )
    print("  All tests passed!")


test_complete_with_prefill(complete_with_prefill)


# %%
"""
Did your provider really continue the text? Ask the same question with the prefill `The capital of France is`. With a continuation, your function returns `The capital of France is Paris.` With a new turn, the space before `Paris` is missing, or the whole sentence comes again.

After you have completed the exercise, try a question that the model normally refuses, without and with a prefill, and see what the response is. Try using older (or open source) models with weaker guardrails, and see how this affects the outputs.

## Summary

In Sections 1.1 to 1.3, you explored what happens under the hood of LLM inference APIs:

1. **Conversation Serialization**: Multi-turn conversations are serialized into flat token sequences using chat templates (ChatML, Mistral, etc.). The structured API is a convenience layer; the model sees one stream of tokens
2. **Token-level boundaries**: Special control tokens (`<|im_start|>`, `<|im_end|>`) mark message boundaries, but the serialization pipeline can be tricked into treating injected text as control tokens
3. **Logprobs**: The model produces a full probability distribution at each step; the API can expose this via logprobs, revealing information that sampled text alone doesn't
4. **Instruction hierarchies and prefill**: Many models are trained to give the system prompt more weight than user messages, and user messages more than tool output, but nothing enforces this order. A prefill puts words in the model's mouth and can steer it past its safety training

### Key Takeaways

- LLM "security boundaries" (system vs user prompt) are **conventions, not hard barriers**: the model sees a single token stream with no enforced separation
- **Control token injection** works wherever the whole chat is rendered to one string and then tokenized (`apply_chat_template`, vLLM for most models). Stacks that encode the text of each message separately prevent it
- **Logprobs** show the distribution from which the next token is sampled. They are a powerful signal that can be exploited for adversarial prompt optimization, model stealing, and system prompt extraction

### Further Reading

**Tokenization and LLM APIs**
- [OpenAI API Reference: Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions)
- [Dive into Deep Learning: Text Tokenization](https://d2l.ai/chapter_recurrent-neural-networks/text-sequence.html#tokenization)
- [HuggingFace: Common Chat Template Formats](https://huggingface.co/learn/llm-course/chapter11/2#common-template-formats)

**Instruction hierarchies**
- [The Instruction Hierarchy: Training LLMs to Prioritize Privileged Instructions](https://arxiv.org/abs/2404.13208)
- Claude's constitution [refers to "principals"](https://www.anthropic.com/constitution#principals-and-non-principals) when instructing whose instructions to give weight to and who it should act on behalf of
- [Control Illusion: The Failure of Instruction Hierarchies in Large Language Models](https://arxiv.org/abs/2502.15851)
"""
