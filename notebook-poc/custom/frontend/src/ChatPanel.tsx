// The assistant panel: a chat with Claude Code plus a live activity trail.
//
// Every tool call the agent makes is shown as one line ("Edited c05",
// "Ran c03, c05") with links to the cells involved, so the user can follow
// what is happening in the notebook and jump to it.

import { memo, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { renderMarkdown } from "./highlight";
import { Icon } from "./icons";
import type { ChatItem } from "./types";

interface Props {
  chat: ChatItem[];
  running: boolean;
  focusedCell: string | null;
  followAgent: boolean;
  /** Bumped by the parent to move keyboard focus into the message box. */
  focusRequest: number;
  onFollowAgent(follow: boolean): void;
  onSend(text: string): void;
  onStop(): void;
  onReset(): void;
  onCellRef(cellId: string): void;
}

type ToolItem = Extract<ChatItem, { kind: "tool" }>;

const SUGGESTIONS = [
  "Explain what the focused cell is asking me to do.",
  "Implement the focused exercise and make its test pass.",
  "Run the notebook from the top and tell me what fails.",
];

/** One-click prompts about the focused cell, always available above the message box. */
const QUICK_ACTIONS = [
  { label: "Explain", prompt: (cell: string) => `Explain cell:${cell} and what it is for. Do not change anything.` },
  {
    label: "Hint",
    prompt: (cell: string) =>
      `Give me a hint for cell:${cell}: the next step I should think about, not the solution. Do not edit the notebook.`,
  },
  { label: "Implement", prompt: (cell: string) => `Implement cell:${cell} and make its test pass.` },
];

/** The user's own message, with `cell:c05` mentions shown as the same chips the assistant uses. */
function UserText({ text }: { text: string }) {
  const parts = text.split(/(\bcell:c\d+)/g);
  return (
    <>
      {parts.map((part, i) =>
        part.startsWith("cell:c") ? (
          <a key={i} className="cell-ref" data-cell={part.slice(5)}>
            {part.slice(5)}
          </a>
        ) : (
          part
        ),
      )}
    </>
  );
}

function CellRefs({ ids }: { ids: string[] }) {
  return (
    <>
      {ids.map((id, i) => (
        <span key={id}>
          {i > 0 && ", "}
          <a className="cell-ref" data-cell={id}>
            {id}
          </a>
        </span>
      ))}
    </>
  );
}

/** A human-readable one-liner for each tool call. */
function describeTool(item: ToolItem): { icon: string; label: ReactNode } {
  const input = item.input as Record<string, any>;
  const ids: string[] = input.cell_ids ?? (input.cell_id ? [input.cell_id] : []);
  const done = item.status !== "running";
  switch (item.name) {
    case "list_cells":
      return { icon: "eye", label: done ? "Looked over the notebook" : "Looking over the notebook" };
    case "read_cells":
      return { icon: "eye", label: ids.length ? <>Read <CellRefs ids={ids} /></> : "Read the whole notebook" };
    case "edit_cell":
    case "replace_in_cell":
      return { icon: "pencil", label: <>{done ? "Edited" : "Editing"} <CellRefs ids={ids} /></> };
    case "insert_cell": {
      const created = item.result?.match(/Inserted (c\d+)/)?.[1];
      return { icon: "plus", label: created ? <>Added <CellRefs ids={[created]} /></> : "Adding a cell" };
    }
    case "delete_cell":
      return { icon: "trash", label: `Deleted ${ids.join(", ")}` };
    case "run_cells":
      return { icon: "play", label: <>{done ? "Ran" : "Running"} <CellRefs ids={ids} /></> };
    case "restart_kernel":
      return { icon: "restart", label: "Restarted the kernel" };
    case "Read":
      return { icon: "eye", label: `Read file ${String(input.file_path ?? "").split("/").pop()}` };
    case "Grep":
      return { icon: "eye", label: `Searched files for "${input.pattern ?? ""}"` };
    case "Glob":
      return { icon: "eye", label: `Listed files matching ${input.pattern ?? "*"}` };
    case "Edit":
    case "Write":
      return { icon: "pencil", label: `Edited file ${String(input.file_path ?? "").split("/").pop()}` };
    default:
      return { icon: "sparkle", label: item.name };
  }
}

const ToolLine = memo(function ToolLine({ item }: { item: ToolItem }) {
  const { icon, label } = describeTool(item);
  const failed = item.status === "error";
  return (
    <details className={`tool-line ${item.status}`}>
      <summary>
        <span className="tool-icon">
          {item.status === "running" ? <span className="spinner small" /> : <Icon name={icon} size={13} />}
        </span>
        <span className="tool-label">{label}</span>
        {failed && <span className="tool-status">{item.name === "run_cells" ? "raised an error" : "failed"}</span>}
        {item.status === "cancelled" && <span className="tool-status">stopped</span>}
      </summary>
      {item.result && <pre className="tool-result">{item.result}</pre>}
    </details>
  );
});

const AssistantText = memo(function AssistantText({ text }: { text: string }) {
  const html = useMemo(() => renderMarkdown(text, { cellRefs: true }), [text]);
  return <div className="bubble assistant prose" dangerouslySetInnerHTML={{ __html: html }} />;
});

export function ChatPanel(props: Props) {
  const { chat, running } = props;
  const [draft, setDraft] = useState("");
  const scroller = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const pinned = useRef(true); // keep the view at the bottom unless the user scrolled up

  useEffect(() => {
    const element = scroller.current;
    if (element && pinned.current) element.scrollTop = element.scrollHeight;
  }, [chat, running]);

  useEffect(() => {
    if (props.focusRequest > 0) input.current?.focus();
  }, [props.focusRequest]);

  const send = (text: string) => {
    if (!text.trim() || running) return;
    pinned.current = true;
    props.onSend(text.trim());
    setDraft("");
  };

  // Clicking a cell chip anywhere in the panel jumps to that cell.
  const onClick = (event: React.MouseEvent) => {
    const cellId = (event.target as HTMLElement).closest<HTMLElement>(".cell-ref")?.dataset.cell;
    if (cellId) {
      event.preventDefault();
      props.onCellRef(cellId);
    }
  };

  const last = chat[chat.length - 1];
  const waiting = running && !(last?.kind === "assistant" && last.streaming) && !(last?.kind === "tool" && last.status === "running");

  return (
    <aside className="chat" onClick={onClick}>
      <header className="chat-header">
        <span className="chat-title">
          <Icon name="sparkle" size={15} /> Assistant
        </span>
        <span className="spacer" />
        <label className="toggle" title="Scroll the notebook to each cell the assistant edits or runs">
          <input type="checkbox" checked={props.followAgent} onChange={(event) => props.onFollowAgent(event.target.checked)} />
          Follow
        </label>
        <button className="link" onClick={props.onReset} disabled={running || chat.length === 0} title="Start a new conversation">
          New chat
        </button>
      </header>

      <div
        className="chat-scroll"
        ref={scroller}
        onScroll={(event) => {
          const element = event.currentTarget;
          pinned.current = element.scrollHeight - element.scrollTop - element.clientHeight < 40;
        }}
      >
        {chat.length === 0 && (
          <div className="chat-empty">
            <p>
              Claude Code is connected to this notebook. It can read and edit cells and run them in the same kernel you
              use. Its edits show up in the notebook as they happen, with a diff and a revert button.
            </p>
            {SUGGESTIONS.map((suggestion) => (
              <button key={suggestion} className="suggestion" onClick={() => send(suggestion)}>
                {suggestion}
              </button>
            ))}
          </div>
        )}

        {chat.map((item) => {
          switch (item.kind) {
            case "user":
              return (
                <div key={item.id} className="bubble user">
                  <UserText text={item.text} />
                </div>
              );
            case "assistant":
              return item.text ? <AssistantText key={item.id} text={item.text} /> : null;
            case "tool":
              return <ToolLine key={item.id} item={item} />;
            case "error":
              return (
                <div key={item.id} className="chat-error">
                  {item.text}
                </div>
              );
            case "turn_end":
              return (
                <div key={item.id} className="turn-end">
                  {item.interrupted ? "Stopped" : "Done"} · {(item.duration_ms / 1000).toFixed(0)}s
                  {item.cost_usd != null && ` · $${item.cost_usd.toFixed(2)}`}
                </div>
              );
          }
        })}

        {waiting && (
          <div className="thinking">
            <span className="spinner small" /> Thinking…
          </div>
        )}
      </div>

      <footer className="chat-input">
        {props.focusedCell && (
          <div className="context-chip" title="The assistant is told which cell you have selected">
            Context: <a className="cell-ref" data-cell={props.focusedCell}>{props.focusedCell}</a>
            <span className="spacer" />
            {QUICK_ACTIONS.map((action) => (
              <button key={action.label} className="quick" disabled={running} onClick={() => send(action.prompt(props.focusedCell!))}>
                {action.label}
              </button>
            ))}
          </div>
        )}
        <div className="input-row">
          <textarea
            ref={input}
            value={draft}
            rows={Math.min(8, Math.max(2, draft.split("\n").length))}
            placeholder="Ask the assistant to explain, write, run or fix something…"
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                send(draft);
              }
            }}
          />
          {running ? (
            <button className="send stop" onClick={props.onStop} title="Stop the assistant">
              <Icon name="stop" size={14} filled />
            </button>
          ) : (
            <button className="send" onClick={() => send(draft)} disabled={!draft.trim()} title="Send (Enter)">
              <Icon name="send" size={15} filled />
            </button>
          )}
        </div>
      </footer>
    </aside>
  );
}
