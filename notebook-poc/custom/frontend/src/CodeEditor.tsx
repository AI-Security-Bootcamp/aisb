// A CodeMirror 6 editor for one cell.
//
// Python cells get syntax highlighting, bracket handling, and three
// "language server"-style features that are answered by the notebook's own
// kernel and linter rather than a separate LSP process:
//   - completion  (kernel `complete_request`, so it knows live variables)
//   - hover docs  (kernel `inspect_request`)
//   - diagnostics (ruff, pushed from the server whenever the notebook changes)

import {
  acceptCompletion,
  autocompletion,
  closeBrackets,
  closeBracketsKeymap,
  closeCompletion,
  completionKeymap,
  type CompletionContext,
  type CompletionResult,
} from "@codemirror/autocomplete";
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { markdown } from "@codemirror/lang-markdown";
import { globalCompletion, localCompletionSource, python } from "@codemirror/lang-python";
import { bracketMatching, indentOnInput, indentUnit, syntaxHighlighting } from "@codemirror/language";
import { setDiagnostics, type Diagnostic as EditorDiagnostic } from "@codemirror/lint";
import { EditorState, Prec, type Text } from "@codemirror/state";
import { drawSelection, EditorView, hoverTooltip, keymap, lineNumbers } from "@codemirror/view";
import { classHighlighter } from "@lezer/highlight";
import { useEffect, useRef } from "react";
import type { Diagnostic } from "./types";

interface Props {
  value: string;
  language: "python" | "markdown";
  onChange(value: string): void;
  /** Shift-Enter (advance = true) or Ctrl/Cmd-Enter (advance = false). */
  onRun(advance: boolean): void;
  onFocus?(): void;
  diagnostics?: Diagnostic[];
  complete?(code: string, cursor: number): Promise<{ matches: string[]; types: string[]; start: number; end: number }>;
  inspect?(code: string, cursor: number): Promise<{ found: boolean; text: string }>;
  autoFocus?: boolean;
}

/** Jedi type names (reported by the kernel) -> CodeMirror completion icons. */
const COMPLETION_ICONS: Record<string, string> = {
  function: "function",
  class: "class",
  module: "namespace",
  instance: "variable",
  statement: "variable",
  keyword: "keyword",
  param: "variable",
  property: "property",
};

const stripAnsi = (text: string) => text.replace(/\x1b\[[0-9;]*m/g, "");

function toOffset(doc: Text, line: number, column: number): number {
  const target = doc.line(Math.min(Math.max(line + 1, 1), doc.lines));
  return Math.min(target.from + column, target.to);
}

export function CodeEditor(props: Props) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  // The editor is created once; it reads the latest callbacks through this ref.
  const latest = useRef(props);
  latest.current = props;

  useEffect(() => {
    /** Drop suggestions that would insert exactly what is already typed. */
    function withoutNoOps(result: CompletionResult | null, context: CompletionContext): CompletionResult | null {
      if (!result) return null;
      const typed = context.state.sliceDoc(result.from, context.pos);
      const options = result.options.filter((option) => option.label !== typed);
      return options.length > 0 ? { ...result, options } : null;
    }

    /** Ask the kernel first; if it is busy or has nothing, fall back to static completion. */
    async function completions(context: CompletionContext): Promise<CompletionResult | null> {
      return withoutNoOps(await rawCompletions(context), context);
    }

    async function rawCompletions(context: CompletionContext): Promise<CompletionResult | null> {
      if (!context.explicit && !context.matchBefore(/[\w.]$/)) return null;
      const complete = latest.current.complete;
      if (complete) {
        const timeout = new Promise<null>((resolve) => setTimeout(() => resolve(null), 1200));
        const reply = await Promise.race([complete(context.state.doc.toString(), context.pos), timeout]);
        if (reply && reply.matches.length > 0 && !context.aborted) {
          return {
            from: reply.start,
            to: reply.end,
            options: reply.matches.map((label, i) => ({ label, type: COMPLETION_ICONS[reply.types[i]] })),
            validFor: /^\w*$/,
          };
        }
      }
      return (await localCompletionSource(context)) ?? (await globalCompletion(context));
    }

    const hoverDocs = hoverTooltip(async (editor, pos) => {
      const word = editor.state.wordAt(pos);
      const inspect = latest.current.inspect;
      if (!word || !inspect) return null;
      const reply = await inspect(editor.state.doc.toString(), pos);
      if (!reply.found) return null;
      return {
        pos: word.from,
        end: word.to,
        above: true,
        create() {
          const dom = document.createElement("pre");
          dom.className = "hover-docs";
          dom.textContent = stripAnsi(reply.text).split("\n").slice(0, 24).join("\n");
          return { dom };
        },
      };
    });

    const run = (editor: EditorView, advance: boolean) => {
      closeCompletion(editor); // do not leave a suggestion list hanging over the output
      latest.current.onRun(advance);
      return true;
    };
    const runKeys = Prec.highest(
      keymap.of([
        { key: "Shift-Enter", run: (editor) => run(editor, true) },
        { key: "Mod-Enter", run: (editor) => run(editor, false) },
        // Tab accepts a suggestion when the list is open (as in Jupyter); otherwise it indents.
        { key: "Tab", run: acceptCompletion },
      ]),
    );

    const isPython = props.language === "python";
    const editor = new EditorView({
      parent: host.current!,
      state: EditorState.create({
        doc: props.value,
        extensions: [
          runKeys,
          history(),
          drawSelection(),
          indentOnInput(),
          bracketMatching(),
          closeBrackets(),
          indentUnit.of("    "),
          syntaxHighlighting(classHighlighter),
          keymap.of([...closeBracketsKeymap, ...completionKeymap, ...defaultKeymap, ...historyKeymap, indentWithTab]),
          ...(isPython
            ? [lineNumbers(), python(), autocompletion({ override: [completions] }), hoverDocs]
            : [markdown(), EditorView.lineWrapping]),
          EditorView.updateListener.of((update) => {
            if (update.docChanged) latest.current.onChange(update.state.doc.toString());
            if (update.focusChanged && update.view.hasFocus) latest.current.onFocus?.();
          }),
        ],
      }),
    });
    view.current = editor;
    if (props.autoFocus) editor.focus();
    return () => editor.destroy();
  }, []);

  // External change (the agent edited the cell, or a revert): replace the text.
  useEffect(() => {
    const editor = view.current;
    if (editor && props.value !== editor.state.doc.toString()) {
      editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: props.value } });
    }
  }, [props.value]);

  // Show the server's lint findings as squiggles with hover messages.
  useEffect(() => {
    const editor = view.current;
    if (!editor) return;
    const doc = editor.state.doc;
    const marks: EditorDiagnostic[] = (props.diagnostics ?? []).map((d) => {
      const from = toOffset(doc, d.line, d.column);
      const to = Math.max(toOffset(doc, d.end_line, d.end_column), Math.min(from + 1, doc.length));
      return { from, to, severity: d.severity, message: d.message, source: `ruff ${d.code}` };
    });
    editor.dispatch(setDiagnostics(editor.state, marks));
  }, [props.diagnostics, props.value]);

  return <div className="editor" ref={host} />;
}
