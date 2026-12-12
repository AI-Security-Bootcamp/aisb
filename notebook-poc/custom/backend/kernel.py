"""A thin async wrapper around one Jupyter (IPython) kernel.

We reuse the standard Jupyter kernel protocol through `jupyter_client`, so the
PoC gets real IPython semantics (rich outputs, tracebacks, interrupts, tab
completion) without implementing any of it.
"""

import asyncio
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from jupyter_client.kernelspec import KernelSpec
from jupyter_client.manager import AsyncKernelManager

# MIME types the browser knows how to render, richest first.
RENDERABLE_MIME_TYPES = ("text/html", "image/svg+xml", "image/png", "image/jpeg", "text/markdown", "text/plain")

OutputCallback = Callable[[dict[str, Any]], None]


class Kernel:
    """Start, talk to, and stop a single IPython kernel."""

    def __init__(self, cwd: Path, python: str = sys.executable):
        self.cwd = cwd
        self.python = python
        self.manager: AsyncKernelManager | None = None
        self.client = None
        # Callbacks waiting for messages from the kernel, keyed by request id.
        self._output_handlers: dict[str, OutputCallback] = {}
        self._replies: dict[str, asyncio.Future] = {}
        self._readers: list[asyncio.Task] = []
        # The kernel runs one cell at a time; the lock makes later runs queue up.
        self._run_lock = asyncio.Lock()

    async def start(self) -> None:
        self.manager = AsyncKernelManager()
        # Launch the kernel with an explicit interpreter instead of whatever
        # "python3" kernelspec happens to be installed on this machine.
        self.manager._kernel_spec = KernelSpec(
            argv=[
                self.python,
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
                "--log-level=ERROR",
                # Render plots at 2x resolution so they stay sharp on HiDPI screens.
                # The kernel then reports their intended display size (see apply_output_message).
                "--InlineBackend.figure_format=retina",
            ],  # fmt: skip
            display_name="Python",
            language="python",
        )
        await self.manager.start_kernel(cwd=str(self.cwd))
        self.client = self.manager.client()
        self.client.start_channels()
        await self.client.wait_for_ready(timeout=60)
        self._readers = [asyncio.create_task(self._read_iopub()), asyncio.create_task(self._read_shell())]

    async def shutdown(self) -> None:
        for reader in self._readers:
            reader.cancel()
        if self.client:
            self.client.stop_channels()
        if self.manager:
            await self.manager.shutdown_kernel(now=True)

    async def restart(self) -> None:
        """Throw away all kernel state and start a fresh interpreter."""
        await self.shutdown()
        self._fail_pending("Kernel restarted")
        await self.start()

    async def interrupt(self) -> None:
        if self.manager:
            await self.manager.interrupt_kernel()

    # ---- requests -----------------------------------------------------------

    async def execute(self, code: str, on_output: OutputCallback, on_start: Callable[[], None] | None = None) -> dict:
        """Run code and stream its outputs to `on_output`.

        Returns the kernel's execute_reply content, whose "status" is "ok",
        "error", or "aborted".
        """
        async with self._run_lock:
            if on_start:
                on_start()
            msg_id = self.client.execute(code, allow_stdin=False, stop_on_error=True)
            self._output_handlers[msg_id] = on_output
            try:
                return await self._reply(msg_id)
            finally:
                # Output messages can trail the reply slightly; let them drain.
                await asyncio.sleep(0.05)
                self._output_handlers.pop(msg_id, None)

    async def complete(self, code: str, cursor: int) -> dict:
        """Tab completion at a cursor offset, answered from live kernel state."""
        return await self._reply(self.client.complete(code, cursor), timeout=3)

    async def inspect(self, code: str, cursor: int) -> dict:
        """Signature and docstring for the object under the cursor."""
        return await self._reply(self.client.inspect(code, cursor, detail_level=0), timeout=3)

    async def _reply(self, msg_id: str, timeout: float | None = None) -> dict:
        future = asyncio.get_running_loop().create_future()
        self._replies[msg_id] = future
        try:
            return await asyncio.wait_for(future, timeout)
        finally:
            self._replies.pop(msg_id, None)

    # ---- message pumps ------------------------------------------------------

    async def _read_shell(self) -> None:
        """Route replies (execute_reply, complete_reply, ...) to their waiters."""
        while True:
            message = await self.client.get_shell_msg()
            future = self._replies.get(message["parent_header"].get("msg_id"))
            if future and not future.done():
                future.set_result(message["content"])

    async def _read_iopub(self) -> None:
        """Route output messages to the callback of the cell that produced them."""
        while True:
            message = await self.client.get_iopub_msg()
            handler = self._output_handlers.get(message["parent_header"].get("msg_id"))
            if handler:
                handler(message)

    def _fail_pending(self, reason: str) -> None:
        for future in self._replies.values():
            if not future.done():
                future.set_result({"status": "aborted", "evalue": reason})


def apply_output_message(outputs: list[dict], message: dict) -> bool:
    """Fold one kernel iopub message into a cell's output list (nbformat-style).

    Returns True if `outputs` changed.
    """
    kind, content = message["msg_type"], message["content"]

    if kind == "stream":
        # Merge consecutive writes to the same stream into one block of text.
        if outputs and outputs[-1]["output_type"] == "stream" and outputs[-1]["name"] == content["name"]:
            outputs[-1]["text"] += content["text"]
        else:
            outputs.append({"output_type": "stream", "name": content["name"], "text": content["text"]})
    elif kind in ("display_data", "execute_result"):
        data = {mime: content["data"][mime] for mime in RENDERABLE_MIME_TYPES if mime in content["data"]}
        # Metadata carries the display size of high-resolution ("retina") images.
        outputs.append({"output_type": kind, "data": data, "metadata": content.get("metadata", {})})
    elif kind == "error":
        outputs.append(
            {
                "output_type": "error",
                "ename": content["ename"],
                "evalue": content["evalue"],
                "traceback": content["traceback"],
            }
        )
    elif kind == "clear_output":
        outputs.clear()
    else:
        return False
    return True
