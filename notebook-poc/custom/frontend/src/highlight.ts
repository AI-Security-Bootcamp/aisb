// Static (non-editable) syntax highlighting and markdown rendering.

import { pythonLanguage } from "@codemirror/lang-python";
import { classHighlighter, highlightCode } from "@lezer/highlight";
import DOMPurify from "dompurify";
import { marked } from "marked";

export function escapeHtml(text: string): string {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/** Python source -> HTML with the same `tok-*` classes the editor uses. */
export function highlightPython(code: string): string {
  let html = "";
  highlightCode(
    code,
    pythonLanguage.parser.parse(code),
    classHighlighter,
    (text, classes) => {
      html += classes ? `<span class="${classes}">${escapeHtml(text)}</span>` : escapeHtml(text);
    },
    () => {
      html += "\n";
    },
  );
  return html;
}

marked.use({
  gfm: true,
  renderer: {
    code({ text, lang }) {
      const body = lang === "python" || lang === "py" ? highlightPython(text) : escapeHtml(text);
      return `<pre class="code-block"><code>${body}</code></pre>`;
    },
  },
});

// Links in instructions and chat replies open in a new tab. Relative links and
// images (`![](resources/plot.png)`) resolve against the notebook's folder.
DOMPurify.addHook("afterSanitizeAttributes", (node) => {
  if (node instanceof HTMLImageElement) {
    const src = node.getAttribute("src") ?? "";
    if (src && !/^([a-z]+:|\/)/i.test(src)) node.setAttribute("src", `/files/${src}`);
  }
  if (node instanceof HTMLAnchorElement && node.hasAttribute("href")) {
    const href = node.getAttribute("href")!;
    if (!/^([a-z]+:|\/|#)/i.test(href)) node.setAttribute("href", `/files/${href}`);
    node.setAttribute("target", "_blank");
    node.setAttribute("rel", "noopener noreferrer");
  }
});

/**
 * Markdown -> sanitized HTML.
 *
 * With `cellRefs`, mentions like `cell:c07` (how the agent refers to cells)
 * become clickable chips that scroll to the cell.
 */
export function renderMarkdown(source: string, options: { cellRefs?: boolean } = {}): string {
  if (options.cellRefs) {
    source = source.replace(/`?\bcell:(c\d+)`?/g, '<a class="cell-ref" data-cell="$1">$1</a>');
  }
  return DOMPurify.sanitize(marked.parse(source, { async: false }) as string);
}

export function sanitizeHtml(html: string): string {
  return DOMPurify.sanitize(html);
}
