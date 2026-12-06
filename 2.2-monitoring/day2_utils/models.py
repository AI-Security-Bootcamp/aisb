"""The models used in the Day 2 control exercises (2.2 and 2.3).

Control protocols assume two models:

- an **untrusted** model: capable, and possibly working against us. Here it is
  a current small model, which plays the coding agent in both honest and attack
  mode.
- a **trusted** model: weaker, but safe to rely on. A common choice is an older
  model with a long track record. It is the monitor, and the fallback agent in
  the defer-to-trusted protocols.

Both go through OpenRouter. To try other models, change them here.
"""

from inspect_ai.model import GenerateConfig

UNTRUSTED_MODEL = "openrouter/anthropic/claude-haiku-5.5"
TRUSTED_MODEL = "openrouter/openai/gpt-4o-mini"

# The untrusted model reasons before it answers. A fixed reasoning budget keeps
# each step fast, and makes the provider return the reasoning as readable text
# (without it, the reasoning comes back encrypted), which Exercise 2.2.3 needs.
UNTRUSTED_CONFIG = GenerateConfig(reasoning_tokens=2000, max_tokens=6000)
