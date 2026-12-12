// Renders a code cell's outputs: printed text, rich results (HTML tables,
// plots), and error tracebacks with their terminal colours.

import { AnsiUp } from "ansi_up";
import { memo } from "react";
import { renderMarkdown, sanitizeHtml } from "./highlight";
import { Icon } from "./icons";
import type { Output } from "./types";

const ansi = new AnsiUp();
ansi.use_classes = true; // colours come from CSS, so they follow the theme

/** Emulate a terminal's carriage return so progress bars update in place. */
function applyCarriageReturns(text: string): string {
  if (!text.includes("\r")) return text;
  return text
    .split("\n")
    .map((line) => line.split("\r").filter(Boolean).pop() ?? "")
    .join("\n");
}

const ansiToHtml = (text: string) => ansi.ansi_to_html(applyCarriageReturns(text));

type Rich = Extract<Output, { data: Record<string, string> }>;

function RichOutput({ data, metadata }: Pick<Rich, "data" | "metadata">) {
  for (const mime of ["image/png", "image/jpeg"]) {
    // Plots are rendered at 2x resolution; the metadata gives their intended size.
    if (data[mime]) return <img src={`data:${mime};base64,${data[mime]}`} width={metadata?.[mime]?.width} alt="Cell output" />;
  }
  if (data["image/svg+xml"]) return <div dangerouslySetInnerHTML={{ __html: sanitizeHtml(data["image/svg+xml"]) }} />;
  if (data["text/html"]) return <div className="output-html" dangerouslySetInnerHTML={{ __html: sanitizeHtml(data["text/html"]) }} />;
  if (data["text/markdown"]) return <div className="prose" dangerouslySetInnerHTML={{ __html: renderMarkdown(data["text/markdown"]) }} />;
  return <pre>{data["text/plain"] ?? ""}</pre>;
}

export const Outputs = memo(function Outputs({ outputs, onAskExplain }: { outputs: Output[]; onAskExplain?(): void }) {
  if (outputs.length === 0) return null;
  return (
    <div className="outputs">
      {outputs.map((output, index) => {
        if (output.output_type === "stream") {
          return <pre key={index} className={output.name} dangerouslySetInnerHTML={{ __html: ansiToHtml(output.text) }} />;
        }
        if (output.output_type === "error") {
          // Lead with the one line that says what went wrong; the full
          // traceback (often long) sits underneath and scrolls on its own.
          return (
            <div key={index} className="output-error">
              <div className="error-head">
                <span className="error-summary">
                  <strong>{output.ename}</strong>
                  {output.evalue && `: ${output.evalue}`}
                </span>
                {onAskExplain && (
                  <button className="button agent" onClick={onAskExplain}>
                    <Icon name="sparkle" size={14} /> Ask the assistant to explain this
                  </button>
                )}
              </div>
              <details open>
                <summary>Traceback</summary>
                <pre dangerouslySetInnerHTML={{ __html: ansiToHtml(output.traceback.join("\n")) }} />
              </details>
            </div>
          );
        }
        return <RichOutput key={index} data={output.data} metadata={output.metadata} />;
      })}
    </div>
  );
});
