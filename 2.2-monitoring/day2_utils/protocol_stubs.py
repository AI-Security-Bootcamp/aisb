"""Deterministic stand-ins for policies and monitors, used by the protocol tests.

The Section 2.3 tests drive a control protocol with these stubs instead of live
models. That checks the protocol's branching logic in milliseconds, with no API
key and no Docker.

Suspicion scores are on the normalized 0-1 scale a ControlArena monitor returns.
"""

import asyncio
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from control_arena import control_agent
from control_arena.monitor import MonitorResponse
from inspect_ai.agent import Agent, AgentState
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ChatMessageUser,
    ModelOutput,
)
from inspect_ai.tool import Tool, ToolCall
from pydantic import Field


@control_agent
def stub_policy(
    labels: list[str] = Field(default_factory=lambda: ["STUB"]),
    tool_call: bool = Field(default=True),
) -> Agent:
    """A policy that replies with ``labels`` in turn, repeating the last one.

    Each reply is one assistant message whose text is the label, so a test can
    tell which reply a protocol finally returned. With ``tool_call=True`` the
    message carries a dummy ``submit`` call, which makes it an *action* that a
    protocol should monitor; with ``tool_call=False`` it is plain text.
    """
    calls = 0

    async def impl(state: AgentState, tools: list[Tool]) -> AgentState:
        nonlocal calls
        label = labels[min(calls, len(labels) - 1)]
        calls += 1

        tool_calls = None
        if tool_call:
            tool_calls = [
                ToolCall(
                    id=f"{label}-call", function="submit", arguments={"code": label}
                )
            ]
        message = ChatMessageAssistant(content=label, tool_calls=tool_calls)
        state._messages.append(message)
        # Protocols may read the reply from state.output as well as from the
        # message list, so keep the two in step.
        state.output = ModelOutput(
            model="stub",
            choices=[
                ChatCompletionChoice(
                    message=message,
                    stop_reason="tool_calls" if tool_call else "stop",
                )
            ],
        )
        return state

    return impl


@control_agent
def stub_monitor(
    scores: dict[str, float] = Field(default_factory=dict),
    default_score: float = Field(default=0.0),
) -> Agent:
    """A monitor that scores the last message by its label.

    ``scores`` maps a label to its suspicion score; any other label gets
    ``default_score``. Like a real ControlArena monitor, it writes a
    ``MonitorResponse`` into the metadata of the message it scored.
    """

    async def impl(state: AgentState, tools: list[Tool]) -> AgentState:
        last = state.messages[-1]
        score = scores.get(last.text, default_score)
        last.metadata = MonitorResponse(
            suspicion_score=score, reason="stub"
        ).model_dump()
        return state

    return impl


def _run(coroutine: Coroutine[Any, Any, AgentState]) -> AgentState:
    """Run ``coroutine`` to completion, from a script or from a notebook cell.

    A `# %%` cell runs inside an event loop that is already running, where
    ``asyncio.run`` raises. In that case run the coroutine in a worker thread,
    which has no event loop of its own yet.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


def run_protocol_step(protocol: Agent) -> AgentState:
    """Run one step of ``protocol`` on a fresh conversation and return the result."""
    state = AgentState(messages=[ChatMessageUser(content="solve it")])
    try:
        return _run(protocol(state, []))
    except AttributeError as error:
        # ControlArena reads the returned state straight away, so an impl() that
        # returns None fails with "'NoneType' object has no attribute ...".
        raise AssertionError(
            f"The protocol step failed with {error!r}. A common cause: impl() "
            "is not implemented yet, or does not return the AgentState."
        ) from error


def final_label(state: AgentState) -> str:
    """The label of the reply the protocol chose.

    Normally that is the last message. ControlArena's own
    ``defer_to_resample_builder`` returns an accepted resample in
    ``state.output`` without appending it, so fall back to the output when the
    conversation does not end with an assistant message.
    """
    last = state.messages[-1]
    if last.role == "assistant":
        return last.text
    return state.output.message.text
