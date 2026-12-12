"""HTTP + WebSocket server for the notebook UI.

Run with:  python -m backend.server --notebook path/to/notebook.py

The browser keeps one WebSocket open. It sends small JSON operations ("the user
edited cell c03", "run c05", "chat message") and receives the events that
`NotebookSession` and `Agent` broadcast. The server holds all state, so a page
reload (or a second tab) just receives the current snapshot again.
"""

import argparse
import asyncio
import itertools
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from .agent import Agent
from .kernel import Kernel
from .notebook import Notebook
from .session import NotebookSession, load_solutions

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


def create_app(
    notebook_path: Path,
    solutions_path: Path | None = None,
    kernel_python: str = sys.executable,
    model: str | None = None,
    file_tools: bool = True,
    file_edits: bool = False,
    authoring: bool = False,
) -> FastAPI:
    notebook = Notebook.load(notebook_path)
    kernel = Kernel(cwd=notebook_path.parent, python=kernel_python)
    session = NotebookSession(notebook, kernel, load_solutions(solutions_path), authoring=authoring)
    agent = Agent(session, cwd=notebook_path.parent, model=model, file_tools=file_tools, file_edits=file_edits)
    client_ids = itertools.count(1)
    background: set[asyncio.Task] = set()

    def spawn(coroutine) -> None:
        """Run a long operation (a cell run, a restart) without blocking the socket loop."""
        task = asyncio.create_task(coroutine)
        background.add(task)
        task.add_done_callback(background.discard)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await kernel.start()
        session.kernel_status = "idle"
        await session.lint()
        yield
        await kernel.shutdown()

    app = FastAPI(lifespan=lifespan)

    @app.websocket("/ws")
    async def websocket(socket: WebSocket) -> None:
        # This socket can execute code, so only pages served from this machine
        # may open it (blocks other websites from connecting to localhost).
        origin = socket.headers.get("origin")
        if origin and urlparse(origin).hostname not in LOCAL_HOSTS:
            await socket.close(code=4403)
            return
        await socket.accept()

        client_id = f"tab{next(client_ids)}"
        outbox: asyncio.Queue[dict] = asyncio.Queue()
        session.subscribe(outbox.put_nowait)

        async def pump() -> None:
            while True:
                await socket.send_json(await outbox.get())

        sender = asyncio.create_task(pump())
        outbox.put_nowait(
            {
                "type": "init",
                "client_id": client_id,
                **session.snapshot(),
                "chat": agent.chat,
                "agent_running": agent.running,
            }
        )
        try:
            while True:
                message = await socket.receive_json()
                try:
                    reply = await handle(message, client_id)
                except (KeyError, PermissionError) as error:
                    # A cell id that no longer exists, or a locked instruction cell.
                    reply = {"error": str(error)}
                if "req" in message:
                    outbox.put_nowait({"type": "reply", "req": message["req"], **(reply or {})})
        except WebSocketDisconnect:
            pass
        finally:
            session.unsubscribe(outbox.put_nowait)
            sender.cancel()

    async def handle(message: dict, client_id: str) -> dict | None:
        """Apply one operation sent by the browser."""
        op = message["op"]

        # -- editing --
        if op == "set_source":
            session.set_source(message["id"], message["source"], actor="user", origin=client_id)
        elif op == "insert_cell":
            cell = session.insert_cell(
                message.get("source", ""), message.get("cell_type", "code"), message.get("after"), actor="user"
            )
            return {"id": cell.id}
        elif op == "delete_cell":
            session.delete_cell(message["id"], actor="user")
        elif op == "restore_cell":
            session.restore_cell(message["id"])
        elif op == "move_cell":
            session.move_cell(message["id"], message["offset"])
        elif op == "set_cell_type":
            session.set_cell_type(message["id"], message["cell_type"])
        elif op == "resolve_agent_edit":
            session.resolve_agent_edit(message["id"], keep=message["keep"])
        elif op == "undo":
            session.undo()
        elif op == "redo":
            session.redo()

        # -- kernel --
        elif op == "run":
            spawn(session.run_cells(message["ids"], actor="user"))
        elif op == "run_all":
            spawn(session.run_cells([c.id for c in notebook.cells if c.cell_type == "code"], actor="user"))
        elif op == "interrupt":
            await kernel.interrupt()
        elif op == "restart":
            spawn(session.restart_kernel())

        # -- editor intelligence, answered from the live kernel --
        elif op == "complete":
            try:
                reply = await kernel.complete(message["code"], message["cursor"])
            except TimeoutError:  # the kernel is busy running a cell
                return {"matches": []}
            types = reply.get("metadata", {}).get("_jupyter_types_experimental", [])
            return {
                "matches": reply.get("matches", []),
                "types": [entry.get("type") for entry in types],
                "start": reply.get("cursor_start"),
                "end": reply.get("cursor_end"),
            }
        elif op == "inspect":
            try:
                reply = await kernel.inspect(message["code"], message["cursor"])
            except TimeoutError:
                return {"found": False}
            return {"found": reply.get("found", False), "text": reply.get("data", {}).get("text/plain", "")}

        # -- reference solutions --
        elif op == "get_solution":
            return {"source": session.solutions.get(message["exercise"])}

        # -- agent --
        elif op == "chat":
            agent.send(message["text"], message.get("focused"))
        elif op == "agent_interrupt":
            await agent.interrupt()
        elif op == "agent_reset":
            spawn(agent.reset())
        return None

    # Files next to the notebook, so markdown cells can show `![](resources/plot.png)`.
    app.mount("/files", StaticFiles(directory=notebook_path.parent), name="files")

    if FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    else:

        @app.get("/")
        async def missing_frontend() -> HTMLResponse:
            return HTMLResponse(
                "<p>Frontend not built. Run <code>npm install && npm run build</code> in frontend/.</p>"
            )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Notebook with a built-in coding agent (PoC)")
    parser.add_argument("--notebook", type=Path, required=True, help="Path to a `# %%` percent-format .py notebook")
    parser.add_argument(
        "--solutions", type=Path, help="Percent file with reference solutions (enables 'Peek solution')"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--kernel-python", default=sys.executable, help="Interpreter for the notebook kernel")
    parser.add_argument("--model", help="Claude model for the agent (default: Claude Code's default)")
    parser.add_argument(
        "--no-file-tools", action="store_true", help="Do not let the agent read files next to the notebook"
    )
    parser.add_argument(
        "--allow-file-edits",
        action="store_true",
        help="Let the agent edit files in the notebook's folder (not only cells)",
    )
    parser.add_argument(
        "--authoring", action="store_true", help="Instructor mode: instruction cells can be edited, moved and deleted"
    )
    args = parser.parse_args()

    app = create_app(
        args.notebook.resolve(),
        args.solutions.resolve() if args.solutions else None,
        kernel_python=args.kernel_python,
        model=args.model,
        file_tools=not args.no_file_tools,
        file_edits=args.allow_file_edits,
        authoring=args.authoring,
    )
    print(f"\n  Notebook: {args.notebook}\n  Open http://127.0.0.1:{args.port}\n")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
