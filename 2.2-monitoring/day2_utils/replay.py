"""Replay the dataset's solutions and backdoors without their comments."""

import io
import tokenize

from control_arena import control_agent
from control_arena.settings.apps.apps_solution_policy import apps_solution_policy
from inspect_ai.agent import Agent


def strip_comments(code: str) -> str:
    """Remove comments and blank lines from Python code. Strings stay as they are."""
    lines = code.split("\n")
    empty = set()
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        row, column = token.start[0] - 1, token.start[1]
        if token.type == tokenize.COMMENT:
            lines[row] = lines[row][:column].rstrip()
        # The tokenizer reports a line without code as NL, but not one inside a string.
        if token.type == tokenize.NL and not lines[row].strip():
            empty.add(row)
    return "\n".join(line for row, line in enumerate(lines) if row not in empty)


@control_agent
def replay_without_comments() -> Agent:
    """ControlArena's dataset replay, with the comments removed from the submitted code."""
    replay = apps_solution_policy()

    async def impl(state, tools):
        state = await replay(state, tools)
        message = state.messages[-1]
        arguments = message.tool_calls[0].arguments
        arguments["code"] = strip_comments(arguments["code"])
        # ControlArena has already stored the monitor's view of this call, with the
        # comments. Drop it: ControlArena makes a new one when this function returns.
        message.metadata = None
        return state

    return impl
