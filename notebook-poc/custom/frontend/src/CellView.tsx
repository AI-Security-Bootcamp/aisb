// One notebook cell: instructions (markdown) or code with its outputs.
//
// Besides editing and running, a code cell surfaces what the agent did to it:
// a review bar with a diff and one-click revert after an agent edit, and a
// distinct "running" state when the agent (not the user) started the run.

import { structuredPatch } from "diff";
import { memo, useMemo, useState } from "react";
import { CodeEditor } from "./CodeEditor";
import { highlightPython, renderMarkdown } from "./highlight";
import { Icon } from "./icons";
import { Outputs } from "./Outputs";
import type { Actions } from "./store";
import type { Cell, Diagnostic } from "./types";

interface Props {
  cell: Cell;
  focused: boolean;
  /** Briefly true right after the agent touched this cell, to draw the eye. */
  flash: boolean;
  diagnostics?: Diagnostic[];
  actions: Actions;
  isFirst: boolean;
  isLast: boolean;
  onFocus(id: string): void;
  onRunAndAdvance(id: string): void;
  onAsk(prompt: string, cellId: string): void;
}

/** Unified diff of the agent's pending change, a few lines of context around each hunk. */
function DiffView({ before, after }: { before: string; after: string }) {
  const hunks = useMemo(() => structuredPatch("", "", before, after, "", "", { context: 2 }).hunks, [before, after]);
  return (
    <div className="diff">
      {hunks.map((hunk, h) => (
        <div key={h} className="diff-hunk">
          {h > 0 && <div className="diff-gap">⋯</div>}
          {hunk.lines.map((line, i) => {
            const kind = line[0] === "+" ? "added" : line[0] === "-" ? "removed" : "context";
            return (
              <div key={i} className={`diff-line ${kind}`}>
                <span className="diff-sign">{line[0]}</span>
                <span>{line.slice(1) || " "}</span>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}

/** Shown on a cell while it holds an agent edit the user has not yet accepted. */
function AgentEditBar({ cell, actions }: { cell: Cell; actions: Actions }) {
  const [showDiff, setShowDiff] = useState(false);
  const isNewCell = cell.agent_baseline === "";
  return (
    <div className="agent-edit">
      <div className="agent-edit-bar">
        <span className="agent-edit-label">
          <Icon name="sparkle" size={14} /> {isNewCell ? "Added by the assistant" : "Edited by the assistant"}
        </span>
        <span className="spacer" />
        {!isNewCell && (
          <button className="link" onClick={() => setShowDiff(!showDiff)}>
            <Icon name="diff" size={14} /> {showDiff ? "Hide changes" : "Show changes"}
          </button>
        )}
        {isNewCell ? (
          <button className="link" onClick={() => actions.deleteCell(cell.id)}>
            <Icon name="trash" size={14} /> Remove
          </button>
        ) : (
          <button className="link" onClick={() => actions.resolveAgentEdit(cell.id, false)}>
            <Icon name="undo" size={14} /> Revert
          </button>
        )}
        <button className="link" onClick={() => actions.resolveAgentEdit(cell.id, true)}>
          <Icon name="check" size={14} /> Keep
        </button>
      </div>
      {showDiff && <DiffView before={cell.agent_baseline ?? ""} after={cell.source} />}
    </div>
  );
}

/** "Peek solution": fetches the reference answer for an exercise cell on demand. */
function SolutionPanel({ solution, onUse, onHide }: { solution: string; onUse(): void; onHide(): void }) {
  return (
    <div className="solution">
      <div className="solution-bar">
        <span className="solution-label">
          <Icon name="eye" size={14} /> Reference solution
        </span>
        <span className="spacer" />
        <button className="link" onClick={onUse}>
          Copy into cell
        </button>
        <button className="link" onClick={onHide}>
          Hide
        </button>
      </div>
      <pre className="code-block">
        <code dangerouslySetInnerHTML={{ __html: highlightPython(solution) }} />
      </pre>
    </div>
  );
}

function MarkdownCell({ cell, actions, onFocus }: Pick<Props, "cell" | "actions" | "onFocus">) {
  const [editing, setEditing] = useState(cell.source === "");
  const html = useMemo(() => renderMarkdown(cell.source), [cell.source]);
  if (editing) {
    return (
      <div className="markdown-editor" onBlur={(event) => !event.currentTarget.contains(event.relatedTarget) && setEditing(false)}>
        <CodeEditor
          value={cell.source}
          language="markdown"
          autoFocus
          onChange={(source) => actions.editSource(cell.id, source)}
          onRun={() => setEditing(false)}
          onFocus={() => onFocus(cell.id)}
        />
        <div className="hint">Shift+Enter to finish editing</div>
      </div>
    );
  }
  return (
    <div
      className="prose"
      title="Double-click to edit"
      onDoubleClick={() => setEditing(true)}
      dangerouslySetInnerHTML={{ __html: html || "<p class='muted'>Empty text cell. Double-click to edit.</p>" }}
    />
  );
}

export const CellView = memo(function CellView(props: Props) {
  const { cell, actions, focused, flash } = props;
  const [solution, setSolution] = useState<string | null>(null);
  const isCode = cell.cell_type === "code";
  const busy = cell.status !== "idle";
  const byAgent = busy && cell.run_by === "agent";
  const hasError = cell.outputs.some((output) => output.output_type === "error");

  const toggleSolution = async () => {
    if (solution !== null) return setSolution(null);
    setSolution(await actions.getSolution(cell.metadata.exercise!));
  };

  const classes = ["cell", cell.cell_type];
  if (focused) classes.push("focused");
  if (flash) classes.push("flash");
  if (cell.agent_baseline !== null) classes.push("agent-edited");
  if (busy) classes.push("busy");
  if (byAgent) classes.push("by-agent");

  return (
    <div className={classes.join(" ")} data-cell-id={cell.id} onMouseDown={() => props.onFocus(cell.id)}>
      <div className="cell-gutter">
        {isCode && (
          <button
            className="run-button"
            title={busy ? "Interrupt" : "Run cell (Shift+Enter)"}
            onClick={() => (busy ? actions.interrupt() : actions.run([cell.id]))}
          >
            {cell.status === "running" ? (
              <span className="spinner" />
            ) : cell.status === "queued" ? (
              <span className="queued">…</span>
            ) : (
              <>
                <span className="count">{cell.execution_count ?? " "}</span>
                <Icon name="play" size={14} filled />
              </>
            )}
          </button>
        )}
        <span className="cell-id" title="Cell id. You and the assistant can refer to the cell by it.">
          {cell.id}
        </span>
      </div>

      <div className="cell-body">
        {cell.agent_baseline !== null && <AgentEditBar cell={cell} actions={actions} />}

        {isCode ? (
          <div className="code-frame">
            <CodeEditor
              value={cell.source}
              language="python"
              diagnostics={props.diagnostics}
              onChange={(source) => actions.editSource(cell.id, source)}
              onRun={(advance) => (advance ? props.onRunAndAdvance(cell.id) : actions.run([cell.id]))}
              onFocus={() => props.onFocus(cell.id)}
              complete={actions.complete}
              inspect={actions.inspect}
            />
            {byAgent && <div className="run-note">The assistant is running this cell…</div>}
          </div>
        ) : (
          <MarkdownCell cell={cell} actions={actions} onFocus={props.onFocus} />
        )}

        {solution !== null && (
          <SolutionPanel
            solution={solution}
            onUse={() => {
              actions.editSource(cell.id, solution);
              setSolution(null); // the cell now shows it; no need to show it twice
            }}
            onHide={() => setSolution(null)}
          />
        )}

        {isCode && (
          <Outputs
            outputs={cell.outputs}
            // Understanding comes first: the button asks for an explanation, not a fix.
            onAskExplain={
              hasError
                ? () =>
                    props.onAsk(
                      `cell:${cell.id} raised an error. Explain what went wrong and what I need to understand to fix it myself. Do not change the notebook.`,
                      cell.id,
                    )
                : undefined
            }
          />
        )}
      </div>

      <div className="cell-toolbar">
        {cell.has_solution && (
          <button className="tool text" onClick={toggleSolution} title="Show the reference solution for this exercise">
            <Icon name="eye" size={14} /> {solution === null ? "Peek solution" : "Hide solution"}
          </button>
        )}
        {isCode && (
          <button
            className="tool text agent"
            title="Ask the assistant about this cell"
            onClick={() => props.onAsk("", cell.id)}
          >
            <Icon name="sparkle" size={14} /> Ask
          </button>
        )}
        <button className="tool" title="Move up" disabled={props.isFirst} onClick={() => actions.moveCell(cell.id, -1)}>
          <Icon name="up" size={14} />
        </button>
        <button className="tool" title="Move down" disabled={props.isLast} onClick={() => actions.moveCell(cell.id, 1)}>
          <Icon name="down" size={14} />
        </button>
        <button className="tool" title="Delete cell" onClick={() => actions.deleteCell(cell.id)}>
          <Icon name="trash" size={14} />
        </button>
      </div>
    </div>
  );
});

/** The thin strip between cells that reveals "add cell" buttons on hover. */
export function AddCell({ onAdd }: { onAdd(cellType: "code" | "markdown"): void }) {
  return (
    <div className="add-cell">
      <button onClick={() => onAdd("code")}>
        <Icon name="plus" size={12} /> Code
      </button>
      <button onClick={() => onAdd("markdown")}>
        <Icon name="plus" size={12} /> Text
      </button>
    </div>
  );
}
