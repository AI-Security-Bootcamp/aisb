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
  /** Run every code cell above this one, in order. */
  onRunAbove(id: string): void;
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

/**
 * The reference solution for an exercise cell, reached from the cell's "more" menu.
 * It first offers a hint, in keeping with the order of help: understand, then
 * how to fix, and the finished answer last.
 */
function SolutionPanel(props: { solution: string | null; onHint(): void; onShow(): void; onUse(): void; onHide(): void }) {
  if (props.solution === null) {
    return (
      <div className="solution">
        <div className="solution-offer">
          <span>A hint usually teaches more than the finished answer.</span>
          <span className="spacer" />
          <button className="button agent" onClick={props.onHint}>
            <Icon name="lightbulb" size={14} /> Get a hint
          </button>
          <button className="button" onClick={props.onShow}>
            Show the solution
          </button>
          <button className="link" onClick={props.onHide}>
            Close
          </button>
        </div>
      </div>
    );
  }
  return (
    <div className="solution">
      <div className="solution-bar">
        <span className="solution-label">Reference solution</span>
        <span className="spacer" />
        <button className="link" onClick={props.onUse}>
          Copy into cell
        </button>
        <button className="link" onClick={props.onHide}>
          Hide
        </button>
      </div>
      <pre className="code-block">
        <code dangerouslySetInnerHTML={{ __html: highlightPython(props.solution) }} />
      </pre>
    </div>
  );
}

/** Questions worth asking about a cell in its current state: after a failure, or once an exercise passes. */
function suggestionsFor(cell: Cell, failed: boolean): { label: string; prompt: string }[] {
  const ref = `cell:${cell.id}`;
  if (failed) {
    const traceback = cell.outputs.flatMap((o) => (o.output_type === "error" ? o.traceback : [])).join("\n");
    const fromTest = /\btest_\w+/.test(traceback);
    return [
      { label: "Why did this fail?", prompt: `Why did ${ref} fail? Explain what I need to understand. Do not change the notebook.` },
      ...(fromTest
        ? [{ label: "What is this test checking?", prompt: `What is the test in ${ref} checking? Do not change the notebook.` }]
        : []),
      { label: "I'm stuck: give me a hint", prompt: `I'm stuck on ${ref}: give me a hint, not the solution. Do not change the notebook.` },
    ];
  }
  const passed = cell.metadata.exercise && cell.execution_count !== null && cell.status === "idle";
  if (!passed) return [];
  return [
    { label: "Review my solution", prompt: `Review my solution in ${ref}: what weakness or edge case did I miss? Do not change the notebook.` },
    { label: "Check my understanding", prompt: `Ask me a few questions to check my understanding of ${ref}.` },
    // Prompts the instructor attached to this exercise (`prompts=[...]` on its marker line).
    ...(cell.metadata.prompts ?? []).map((prompt) => ({ label: prompt, prompt: `${prompt} (about ${ref})` })),
  ];
}

function MarkdownCell({ cell, actions, onFocus }: Pick<Props, "cell" | "actions" | "onFocus">) {
  const [editing, setEditing] = useState(cell.source === "" && !cell.locked);
  const html = useMemo(() => renderMarkdown(cell.source), [cell.source]);
  if (cell.locked) {
    // Instructions that came with the notebook are read-only for participants.
    return <div className="prose" dangerouslySetInnerHTML={{ __html: html }} />;
  }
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
  // undefined: closed; null: offering a hint first; string: the solution itself.
  const [solution, setSolution] = useState<string | null | undefined>(undefined);
  const [menuOpen, setMenuOpen] = useState(false);
  const isCode = cell.cell_type === "code";
  const busy = cell.status !== "idle";
  const byAgent = busy && cell.run_by === "agent";
  const hasError = cell.outputs.some((output) => output.output_type === "error");
  const suggestions = isCode && !busy ? suggestionsFor(cell, hasError) : [];

  // Has this cell run, and does what ran still match what is on screen?
  const runState = !isCode
    ? null
    : cell.executed_source === null
      ? "not-run"
      : cell.executed_source !== cell.source
        ? "edited"
        : hasError
          ? "failed"
          : "ran";
  const runLabels = { "not-run": "not run", edited: "edited", failed: "error", ran: `ran ${cell.execution_count ?? ""}` };
  const runTitles = {
    "not-run": "This cell has not been run yet",
    edited: "Edited since it last ran: the output below is from the older version",
    failed: "Ran and raised an error",
    ran: "Ran without errors",
  };
  const runIcons = { "not-run": "circle", edited: "dot", failed: "x", ran: "check" };

  const classes = ["cell", cell.cell_type];
  if (focused) classes.push("focused");
  if (flash) classes.push("flash");
  if (cell.agent_baseline !== null) classes.push("agent-edited");
  if (busy) classes.push("busy");
  if (byAgent) classes.push("by-agent");
  if (cell.locked) classes.push("locked");
  if (runState) classes.push(`run-${runState}`);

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
                <span className="run-status">
                  <Icon name={runIcons[runState!]} size={14} filled={runState === "edited"} />
                </span>
                <Icon name="play" size={14} filled />
              </>
            )}
          </button>
        )}
        {runState && !busy && (
          <span className="run-label" title={runTitles[runState]}>
            {runLabels[runState]}
          </span>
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

        {solution !== undefined && (
          <SolutionPanel
            solution={solution}
            onHint={() => {
              setSolution(undefined);
              props.onAsk(`I'm stuck on cell:${cell.id}: give me a hint, not the solution. Do not change the notebook.`, cell.id);
            }}
            onShow={async () => setSolution(await actions.getSolution(cell.metadata.exercise!))}
            onUse={() => {
              if (typeof solution === "string") actions.editSource(cell.id, solution);
              setSolution(undefined); // the cell now shows it; no need to show it twice
            }}
            onHide={() => setSolution(undefined)}
          />
        )}

        {isCode && <Outputs outputs={cell.outputs} />}

        {suggestions.length > 0 && (
          <div className="suggestions">
            <Icon name="sparkle" size={13} />
            <span className="suggestions-label">Ask the assistant:</span>
            {suggestions.map((suggestion) => (
              <button key={suggestion.label} className="suggestion" onClick={() => props.onAsk(suggestion.prompt, cell.id)}>
                {suggestion.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {!cell.locked && (
        <div className="cell-toolbar">
          {isCode && (
            <button
              className="tool text"
              title="Run every code cell above this one, in order"
              disabled={props.isFirst}
              onClick={() => props.onRunAbove(cell.id)}
            >
              <Icon name="playAll" size={13} filled /> Run above
            </button>
          )}
          {isCode && (
            <button className="tool text agent" title="Ask the assistant about this cell" onClick={() => props.onAsk("", cell.id)}>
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
          {cell.has_solution && (
            <span className="menu-anchor">
              <button className="tool" title="More" aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>
                <Icon name="more" size={14} filled />
              </button>
              {menuOpen && (
                <div className="menu">
                  <button
                    onClick={() => {
                      setMenuOpen(false);
                      setSolution(null);
                    }}
                  >
                    Show reference solution
                  </button>
                </div>
              )}
            </span>
          )}
        </div>
      )}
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
