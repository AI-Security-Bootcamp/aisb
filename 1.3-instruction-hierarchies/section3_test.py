# Allow imports from parent directory
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import json
import math
import os
import sys
from collections.abc import Callable
from pathlib import Path
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from aisb_utils import report
from aisb_utils.env import load_dotenv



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
