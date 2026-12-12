"""The built-in assistant: Claude Code, driven through the Claude Agent SDK.

Claude Code runs locally as a subprocess. Instead of letting it edit files on
disk (which the notebook UI would not see), we give it a small set of *notebook
tools* that operate on the live `NotebookSession`. The tools run inside this
server process, so every edit and every cell run the agent makes is applied to
the same document the browser is showing, and is broadcast like a user action.
"""

import asyncio
import itertools
import os
import warnings
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    PermissionResultAllow,
    PermissionResultDeny,
    ResultMessage,
    StreamEvent,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    create_sdk_mcp_server,
    tool,
)

from .session import NotebookSession, output_images, outputs_as_text

# The SDK warns that pre-approved tools bypass `can_use_tool`. That is the
# intended setup here: notebook tools run freely, everything else is denied.
warnings.filterwarnings("ignore", message="can_use_tool will not be invoked")

MCP_SERVER_NAME = "notebook"
TOOL_PREFIX = f"mcp__{MCP_SERVER_NAME}__"

SYSTEM_PROMPT = """\
You are the assistant built into an interactive Python notebook. The user is working \
through an exercise notebook that mixes instructions (markdown cells) with code cells, \
and they asked you for help from a chat panel next to it.

The user is here to learn the material, so the notebook and you should make things easy \
to understand rather than do the work for them. Help in this order:

1. Understanding first. When something fails or the user asks for help, explain what is \
happening and the idea they are missing, pointing at the relevant lines and output. A \
question such as "why does this fail?", "what is wrong here?" or "help" is a request \
for an explanation, not for an edit.
2. Then how to fix it. If they want more, describe the change so that they can make it \
themselves.
3. Doing it for them comes last. Edit the notebook only when the user asks you to, for \
example "fix it", "implement this" or "make the test pass". That is a legitimate \
request; when you get it, do the work properly and explain what you did.

You work on the live notebook through the notebook tools: list_cells and read_cells to \
look, edit_cell / replace_in_cell / insert_cell / delete_cell to change it, and \
run_cells to execute code in the notebook's running Python kernel. Reading cells and \
running code to investigate is fine at any step; it is editing the user's cells that \
waits for their request. Do not write code to files; code belongs in notebook cells, \
where the user can see and run it.

The user watches the notebook while you work. Each edit appears immediately, marked as \
yours, with a diff and a one-click revert. Outputs appear as cells run. So:

- Read the relevant cells (and the instructions around them) before answering or \
changing anything. The context note at the top of each message says which cell the user \
has focused and which cells they edited since your last turn; re-read those rather than \
relying on memory.
- When asked to edit, make the change in the cell the exercise expects (for example, \
fill in the function whose body is a TODO) rather than adding parallel cells.
- Keep the notebook tidy: remove scratch cells you added once they have served their \
purpose.
- After editing code, run the cell and the cells that depend on it (the notebook's own \
test calls are the check that matters) and read the output. If a test still fails, keep \
going until it passes or you can say precisely what is blocking you.
- The kernel keeps state between runs. A cell that redefines a function must be re-run \
before later cells see the new definition.

When you reply, be brief and concrete. For an explanation: what is going on and why, in \
terms of the user's own code. After an edit: what you changed, what happened when it \
ran, and the reasoning behind the solution in a few sentences. Your reply is shown in a \
narrow side panel, so use short paragraphs and lists rather than tables. Refer to cells \
as `cell:<id>` (for example `cell:c07`); the UI turns that into a link to the cell.
"""


def build_tools(session: NotebookSession) -> list:
    """Define the notebook tools. Each handler mutates `session` as the "agent" actor."""

    def text(message: str, extra: list[dict] | None = None, is_error: bool = False) -> dict:
        result: dict[str, Any] = {"content": [{"type": "text", "text": message}, *(extra or [])]}
        if is_error:
            result["is_error"] = True
        return result

    def describe(cell, include_outputs: bool) -> str:
        """One cell as markdown: a header line, the source, and optionally its outputs."""
        tags = [cell.id, cell.cell_type]
        if "exercise" in cell.metadata:
            tags.append(f"exercise={cell.metadata['exercise']}")
        if cell.execution_count:
            tags.append(f"run #{cell.execution_count}")
        if cell.id in session.user_touched:
            tags.append("edited by user since your last turn")
        fence = "python" if cell.cell_type == "code" else "markdown"
        block = f"### {' · '.join(tags)}\n```{fence}\n{cell.source}\n```"
        if include_outputs and cell.outputs:
            block += f"\nOutput:\n```\n{outputs_as_text(cell)}\n```"
        return block

    async def lint_report(cell_id: str) -> str:
        """Lint right after an edit so the agent hears about typos before running."""
        await session.lint()
        findings = session.diagnostics.get(cell_id, [])
        if not findings:
            return ""
        lines = [f"  line {f['line'] + 1}: {f['message']} ({f['code']})" for f in findings]
        return "\nLinter findings in this cell:\n" + "\n".join(lines)

    @tool(
        "list_cells",
        "List every cell in the notebook in order: id, type, exercise name if any, whether it has been "
        "run, whether its last run raised an error, and its first line. Use this to get your bearings.",
        {"type": "object", "properties": {}},
    )
    async def list_cells(args: dict) -> dict:
        rows = []
        for position, cell in enumerate(session.notebook.cells, start=1):
            first_line = next((line for line in cell.source.split("\n") if line.strip()), "")
            flags = [cell.cell_type]
            if "exercise" in cell.metadata:
                flags.append(f"exercise={cell.metadata['exercise']}")
            if cell.cell_type == "code":
                flags.append(f"run #{cell.execution_count}" if cell.execution_count else "not run")
            if any(o["output_type"] == "error" for o in cell.outputs):
                flags.append("ERROR")
            if cell.id in session.user_touched:
                flags.append("edited by user")
            line_count = cell.source.count("\n") + 1
            rows.append(f"{position:>2}. {cell.id} [{', '.join(flags)}] ({line_count} lines) {first_line[:80]}")
        return text("\n".join(rows) or "The notebook is empty.")

    @tool(
        "read_cells",
        "Read the full source of cells, and the outputs of code cells that have been run. "
        "Omit cell_ids to read the whole notebook.",
        {
            "type": "object",
            "properties": {
                "cell_ids": {"type": "array", "items": {"type": "string"}, "description": "Ids to read, e.g. ['c03']."},
                "include_outputs": {"type": "boolean", "description": "Include cell outputs. Default true."},
            },
        },
    )
    async def read_cells(args: dict) -> dict:
        ids = args.get("cell_ids") or [cell.id for cell in session.notebook.cells]
        include_outputs = args.get("include_outputs", True)
        cells = [session.notebook.get(cell_id) for cell_id in ids]
        # The agent has now seen these cells, so they are no longer "news".
        session.user_touched.difference_update(ids)
        images = [image for cell in cells for image in output_images(cell)][:4] if include_outputs else []
        return text("\n\n".join(describe(cell, include_outputs) for cell in cells), images)

    @tool(
        "edit_cell",
        "Replace the entire source of a cell. For a small change to a long cell, prefer replace_in_cell.",
        {
            "type": "object",
            "properties": {"cell_id": {"type": "string"}, "source": {"type": "string"}},
            "required": ["cell_id", "source"],
        },
    )
    async def edit_cell(args: dict) -> dict:
        cell = session.set_source(args["cell_id"], args["source"], actor="agent")
        return text(f"Updated {cell.id}." + await lint_report(cell.id))

    @tool(
        "replace_in_cell",
        "Replace one exact occurrence of old_text with new_text inside a cell. old_text must appear "
        "exactly once in the cell; include enough surrounding text to make it unique.",
        {
            "type": "object",
            "properties": {
                "cell_id": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
            },
            "required": ["cell_id", "old_text", "new_text"],
        },
    )
    async def replace_in_cell(args: dict) -> dict:
        cell = session.notebook.get(args["cell_id"])
        occurrences = cell.source.count(args["old_text"])
        if occurrences != 1:
            return text(f"old_text occurs {occurrences} times in {cell.id}; it must occur exactly once.", is_error=True)
        session.set_source(cell.id, cell.source.replace(args["old_text"], args["new_text"]), actor="agent")
        return text(f"Updated {cell.id}." + await lint_report(cell.id))

    @tool(
        "insert_cell",
        "Insert a new cell. Give after_cell_id to place it directly after that cell; omit it to append "
        "at the end of the notebook. Returns the new cell's id.",
        {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "cell_type": {"type": "string", "enum": ["code", "markdown"], "description": "Default code."},
                "after_cell_id": {"type": "string"},
            },
            "required": ["source"],
        },
    )
    async def insert_cell(args: dict) -> dict:
        after = args.get("after_cell_id")
        if after:
            session.notebook.get(after)  # raises a helpful error for an unknown id
        cell = session.insert_cell(args["source"], args.get("cell_type", "code"), after or None, actor="agent")
        return text(f"Inserted {cell.id}." + await lint_report(cell.id))

    @tool(
        "delete_cell",
        "Delete a cell from the notebook.",
        {"type": "object", "properties": {"cell_id": {"type": "string"}}, "required": ["cell_id"]},
    )
    async def delete_cell(args: dict) -> dict:
        session.delete_cell(args["cell_id"], actor="agent")
        return text(f"Deleted {args['cell_id']}.")

    @tool(
        "run_cells",
        "Run code cells in the notebook's kernel, in the order given, and return their outputs "
        "(text, tracebacks, and plots as images). Stops at the first cell that raises. Kernel state "
        "persists between runs, so re-run a cell after editing it and before running cells that use it.",
        {
            "type": "object",
            "properties": {
                "cell_ids": {"type": "array", "items": {"type": "string"}},
                "timeout_seconds": {"type": "number", "description": "Per cell. Default 120."},
            },
            "required": ["cell_ids"],
        },
    )
    async def run_cells(args: dict) -> dict:
        timeout = args.get("timeout_seconds", 120)
        reports, images, failed = [], [], False
        for cell_id in args["cell_ids"]:
            cell = session.notebook.get(cell_id)
            if cell.cell_type != "code":
                continue
            try:
                reply = await asyncio.wait_for(session.run_cell(cell_id, actor="agent"), timeout)
                status = reply.get("status", "unknown")
            except TimeoutError:
                await session.kernel.interrupt()
                status = f"timed out after {timeout:g}s and was interrupted"
            reports.append(f"### {cell_id}: {status}\n{outputs_as_text(cell) or '(no output)'}")
            images.extend(output_images(cell))
            if status != "ok":
                failed = True
                break
        return text("\n\n".join(reports) or "No code cells to run.", images[:4], is_error=failed)

    @tool(
        "restart_kernel",
        "Restart the Python kernel, discarding all variables and outputs. Use it to check that the "
        "notebook runs from a clean state, or to recover from a stuck kernel.",
        {"type": "object", "properties": {}},
    )
    async def restart_kernel(args: dict) -> dict:
        await session.restart_kernel()
        return text("Kernel restarted. No cells have been run in the new kernel.")

    return [list_cells, read_cells, edit_cell, replace_in_cell, insert_cell, delete_cell, run_cells, restart_kernel]


class Agent:
    """One ongoing conversation with Claude Code about the notebook."""

    def __init__(
        self,
        session: NotebookSession,
        cwd: Path,
        model: str | None = None,
        file_tools: bool = True,
        file_edits: bool = False,
    ):
        self.session = session
        self.cwd = cwd
        self.model = model
        # Read-only file access lets the agent look at helper modules next to
        # the notebook. By default it gets no Write/Edit, and never Bash: code
        # changes go through cells, where the user can see them.
        self.file_tools = file_tools
        # Opt-in for exercises whose deliverable is a file (e.g. a prompt .txt).
        self.file_edits = file_edits
        self.running = False
        self.chat: list[dict[str, Any]] = []
        self._ids = itertools.count(1)
        self._prompts: asyncio.Queue[str | None] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._client: ClaudeSDKClient | None = None
        self._cost_so_far = 0.0

    # ---- public API ---------------------------------------------------------

    def send(self, text: str, focused_cell: str | None) -> None:
        """Queue a user message. The reply streams to the UI as chat events."""
        self._add({"kind": "user", "text": text})
        self._prompts.put_nowait(self._with_context(text, focused_cell))
        self._set_running(True)
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run())

    async def interrupt(self) -> None:
        """Stop the current turn (the Stop button)."""
        if self._client and self.running:
            await self._client.interrupt()
            await self.session.kernel.interrupt()

    async def reset(self) -> None:
        """Forget the conversation and start a fresh Claude Code session."""
        if self._worker and not self._worker.done():
            self._prompts.put_nowait(None)
            await self._worker
        self.chat.clear()
        self.session.broadcast({"type": "chat_reset"})
        self._set_running(False)

    # ---- the conversation loop ----------------------------------------------

    def _options(self) -> ClaudeAgentOptions:
        tools = build_tools(self.session)

        builtin_tools = ["Read", "Glob", "Grep"] if self.file_tools else []
        if self.file_edits:
            builtin_tools += ["Edit", "Write"]

        async def check_permission(tool_name: str, tool_input: dict, context):
            # Reached only for calls that are not pre-approved below, such as
            # editing a file, or reading one outside the notebook's directory.
            path = Path(tool_input.get("file_path", "/"))
            inside_workspace = (self.cwd / path).resolve().is_relative_to(self.cwd.resolve())
            if self.file_edits and tool_name in ("Edit", "Write") and inside_workspace:
                return PermissionResultAllow()
            return PermissionResultDeny(message="Not permitted here. Work through the notebook tools.")

        return ClaudeAgentOptions(
            system_prompt={"type": "preset", "preset": "claude_code", "append": SYSTEM_PROMPT},
            mcp_servers={MCP_SERVER_NAME: create_sdk_mcp_server(MCP_SERVER_NAME, tools=tools)},
            strict_mcp_config=True,
            # Built-in tools Claude Code may use at all.
            tools=builtin_tools,
            # Tools that run without asking: only our notebook tools.
            allowed_tools=[TOOL_PREFIX + t.name for t in tools],
            can_use_tool=check_permission,
            # Ignore the user's own Claude Code settings, hooks and CLAUDE.md so
            # the assistant behaves the same on every machine.
            setting_sources=[],
            include_partial_messages=True,
            cwd=str(self.cwd),
            model=self.model,
            cli_path=os.environ.get("CLAUDE_CLI_PATH") or None,
        )

    async def _run(self) -> None:
        """Own the Claude Code subprocess for the lifetime of the conversation.

        A single task connects, sends prompts, reads replies, and disconnects;
        the SDK expects all of that to happen in one task.
        """
        try:
            async with ClaudeSDKClient(self._options()) as client:
                self._client = client
                while (prompt := await self._prompts.get()) is not None:
                    await client.query(prompt)
                    await self._relay_turn(client)
                    if self._prompts.empty():
                        self._set_running(False)
        except Exception as error:  # surface SDK/CLI failures in the chat panel
            self._add({"kind": "error", "text": f"{type(error).__name__}: {error}"})
        finally:
            self._client = None
            self._cost_so_far = 0.0
            self._set_running(False)

    async def _relay_turn(self, client: ClaudeSDKClient) -> None:
        """Translate one turn's SDK messages into chat events for the UI."""
        text_item: dict | None = None  # the assistant text block being streamed
        streamed_text = False  # did this API message already arrive as deltas?
        tool_items: dict[str, dict] = {}  # tool_use id -> chat item

        async for message in client.receive_response():
            # Ignore the inner chatter of subagents; show only the main thread.
            if getattr(message, "parent_tool_use_id", None):
                continue

            if isinstance(message, StreamEvent):
                event = message.event
                kind = event.get("type")
                if kind == "message_start":
                    streamed_text = False
                elif kind == "content_block_start":
                    block = event["content_block"]
                    if block["type"] == "text":
                        text_item = self._add({"kind": "assistant", "text": "", "streaming": True})
                    elif block["type"] == "tool_use":
                        # Show the call as soon as the model starts writing it.
                        tool_items[block["id"]] = self._add(
                            {"kind": "tool", "name": _short(block["name"]), "input": {}, "status": "running"}
                        )
                elif kind == "content_block_delta" and event["delta"].get("type") == "text_delta" and text_item:
                    streamed_text = True
                    text_item["text"] += event["delta"]["text"]
                    self.session.broadcast(
                        {"type": "chat_delta", "id": text_item["id"], "text": event["delta"]["text"]}
                    )
                elif kind == "content_block_stop" and text_item:
                    text_item["streaming"] = False
                    self._update(text_item)
                    text_item = None

            elif isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        item = tool_items.get(block.id)
                        if item is None:
                            item = tool_items[block.id] = self._add(
                                {"kind": "tool", "name": _short(block.name), "input": {}, "status": "running"}
                            )
                        item["input"] = block.input
                        self._update(item)
                    elif isinstance(block, TextBlock) and not streamed_text and block.text.strip():
                        self._add({"kind": "assistant", "text": block.text, "streaming": False})

            elif isinstance(message, UserMessage) and isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ToolResultBlock) and block.tool_use_id in tool_items:
                        item = tool_items[block.tool_use_id]
                        item["result"] = _result_text(block.content)[:2000]
                        # Claude Code reports a call cut short by Stop as a rejected tool use.
                        stopped = block.is_error and "doesn't want to proceed" in item["result"]
                        item["status"] = "cancelled" if stopped else "error" if block.is_error else "ok"
                        self._update(item)

            elif isinstance(message, ResultMessage):
                # Anything still marked running was cut short (e.g. by Stop).
                for item in tool_items.values():
                    if item["status"] == "running":
                        item["status"] = "cancelled"
                        self._update(item)
                interrupted = (message.terminal_reason or "").startswith("aborted")
                if message.is_error and not interrupted:
                    detail = message.result or "; ".join(message.errors or []) or message.subtype
                    self._add({"kind": "error", "text": detail})
                # The SDK reports the session's running total; show this turn's share.
                total_cost = message.total_cost_usd or 0.0
                turn_cost, self._cost_so_far = total_cost - self._cost_so_far, total_cost
                self._add(
                    {
                        "kind": "turn_end",
                        "duration_ms": message.duration_ms,
                        "cost_usd": turn_cost,
                        "interrupted": interrupted,
                    }
                )

    # ---- helpers ------------------------------------------------------------

    def _with_context(self, text: str, focused_cell: str | None) -> str:
        """Prefix the user's message with what they are looking at right now."""
        notes = []
        if focused_cell:
            notes.append(f"Focused cell: {focused_cell}")
        if self.session.user_touched:
            notes.append("Cells the user edited since your last turn: " + ", ".join(sorted(self.session.user_touched)))
        if not notes:
            return text
        return "<notebook_context>\n" + "\n".join(notes) + "\n</notebook_context>\n\n" + text

    def _add(self, item: dict) -> dict:
        item["id"] = f"m{next(self._ids)}"
        self.chat.append(item)
        self.session.broadcast({"type": "chat_item", "item": item})
        return item

    def _update(self, item: dict) -> None:
        self.session.broadcast({"type": "chat_item", "item": item})

    def _set_running(self, running: bool) -> None:
        self.running = running
        self.session.broadcast({"type": "agent_state", "running": running})


def _short(tool_name: str) -> str:
    """`mcp__notebook__run_cells` -> `run_cells`."""
    return tool_name.removeprefix(TOOL_PREFIX)


def _result_text(content: str | list[dict] | None) -> str:
    """Flatten a tool result to text for display, noting images instead of inlining them."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = [block.get("text", "") if block.get("type") == "text" else f"[{block.get('type')}]" for block in content]
    return "\n".join(parts)
