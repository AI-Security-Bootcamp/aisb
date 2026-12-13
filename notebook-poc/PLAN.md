# Plan: notebook with a built-in assistant (real implementation)

A living record of what has been discussed, decided and asked for, so that no
context is lost before detailed planning starts. It is deliberately not more
detailed than that. Feedback from the mockup review is logged at the end and
folded into the sections above it.

## Goal

A notebook-like tool for the bootcamp's hands-on exercises:

- Instructions and code are mixed in one document, as in today's instruction files.
- Participants work mostly through a built-in coding assistant (Claude Code
  running locally), but can always edit code themselves.
- Participants can see and understand everything the assistant does.
- Fewer features than Jupyter, nicer styling.

## Principles

1. **Understanding before fixing.** The interface and the assistant make
   problems easy to understand; they do not fix things automatically. When a
   participant needs help, the order is: explain what they need to understand,
   then explain how to fix it, and only as a last resort (still allowed, on
   request) fix it for them. Buttons say "Explain", not "Fix".
2. **Everything the assistant does is visible and reversible.**
3. **Keep flexibility.** We expect to add custom features, so we own the parts
   they live in (notebook model, cell UI, assistant tools) and borrow only
   commodity parts.
4. **Standard formats underneath**, so content stays portable and moving to
   another front end later is not a content migration.

## Decisions

| Topic | Decision |
|---|---|
| Target architecture | **Option A**: our own shell, a server-owned notebook model and our own assistant tools (the PoC 2 design), with Jupyter's output layer borrowed for rendering outputs and ipywidgets. |
| Path | **Option C first** (targeted output fixes in the PoC 2 codebase), then A. Same codebase; nothing is thrown away. |
| Not chosen | Option B (custom application assembled from JupyterLab packages): constrains cell-level features and depends most on Jupyter's least mature parts. PoC 1 (configured JupyterLab + Jupyter AI) stays as a reference only. |
| File format | Plain Python with `# %%` cell markers (jupytext "percent" format). Instruction cells are `# %% [markdown]` comment blocks. Cell metadata is `key="value"` on the marker line. |
| Session state | Outputs, widget state, chat and review state go in a sidecar file the tool owns, kept out of git. It may be a standard `.ipynb`. |
| Instruction cells | **Locked by default**: participants cannot edit or delete them without a deliberate authoring mode. |
| Undo | **Notebook-wide undo and redo** covering edits, deletions, moves and assistant changes. |
| Assistant | Claude Code through the Claude Agent SDK, with notebook tools that act on the live server-side document. Read-only file access in the notebook folder; no shell; file edits opt-in. |
| Mockup | The PoC 2 mockup remains the reference for the interface. Only the inside of output areas changes with A. |

## What exists today

Built in PoC 2 and shown in the mockup so far: explain-first help, questions
offered next to cells, the reference solution in a "more" menu with a hint
first, "Run above", locked instruction cells, notebook-wide undo and redo, and a
visible run state on every code cell.
Not built yet: form cells, the output work (C and A), sidecar persistence,
stable cell ids, "reset to original".

- `custom/`: PoC 2, the base for the real implementation. FastAPI + React,
  IPython kernel, assistant with live edits, review bar (diff, Revert, Keep),
  activity trail, Explain / Hint / Implement prompts, peek solution, delete
  with an undo toast, kernel-based completion and hover, ruff diagnostics.
- `jupyterlab/`: PoC 1, reference only.
- `examples/`: demo exercise with reference solutions; `output_gallery.py`
  and a side-by-side picture of how each output type renders in both PoCs.
- `tools/instructions_to_notebook.py`: converts `*_instructions.md` to the
  notebook format.
- Mockup canvas: https://claude.ai/artifact/AZJbrCrbk9LufKmCbTjc8A
- Test VM `jan-experiment` (GCP project `aisb-dev`) running both PoCs with
  Claude Code through OpenRouter.

## Work to plan

Grouped by area. Each line is a known requirement or gap, not yet a design.

**Outputs (C, then A)**

- C: `input()` prompt; in-place display updates; LaTeX; sandboxed frames for
  script-driven HTML, plotly and embedded pages; `tqdm.auto` falling back to
  its text bar.
- A: Jupyter's renderers for all output types; ipywidgets through a relay
  between kernel and browser. Core widgets (sliders, `interact`, `tqdm.auto`)
  first; third-party widget libraries are the costly part.
- Keep our own error display (one-line cause plus "Explain") around Jupyter's.
- The current exercises use matplotlib, tqdm (some `tqdm.auto`) and `input()`;
  ipywidgets once; no plotly or circuitsvis yet.

**Document and safety**

- Locked instruction cells and an authoring mode.
- Notebook-wide undo and redo, as a log of the operations that already go
  through one path on the server.
- "Reset to original" for exercise cells.
- Stable cell ids on the marker line.
- Sidecar persistence, so outputs and chat survive a restart.
- jupytext's convention for `!cmd` and `%magic` lines, for exact round-trips.
- Autosave currently makes mistakes permanent within a second; undo and
  locking must cover that.

**Notebook interface**

- Every code cell shows whether it has run: not run, ran, raised an error, or
  edited since it last ran (so its output is from an older version). Shown as
  a glyph and a word in the gutter plus a coloured rail on the cell's edge.
- An easy-to-reach "run all before" action on every cell: run all code cells
  above it. To decide: whether it also runs the cell itself, and whether it
  should skip cells that are already up to date.

- Peek solution stays, but must not look like an invitation: it moves out of
  the cell's visible toolbar into a "more" menu, worded neutrally ("Show
  reference solution"), and offers a hint first when opened, in line with the
  order of help. It is always available (no gating on having run the cell),
  and instructors can switch it off per exercise.

**Form cells (input without showing code)** — agreed

- Some exercises ask for an input, such as a monitor prompt. The participant
  sees a form (text box), a Run button and the results, not the code.
- A form cell is an ordinary code cell. Each input is a plain assignment
  carrying an annotation, and the rest of the cell calls the test function, so
  the file stays valid Python in the same format.
- Modelled on Google Colab's forms where they fit:
  - a field is an assignment with a trailing `# @param` comment, for example
    `threshold = 0.5  # @param {type: "slider", min: 0, max: 1}`;
  - editing the form rewrites that assignment in the cell's source;
  - a cell can hold several fields, a title (`# @title`) and explanatory text
    (`# @markdown`);
  - field types Colab shows: string, number, slider, date, dropdown from a
    list, dropdown that also accepts typed input.
  Using the same annotation syntax would let these cells show as forms in
  Colab too.
- What we need beyond that: a multi-line text field (for prompts), and
  instructor control over whether the code starts hidden (a key on the cell's
  marker line). I could not confirm from the sources I reached how Colab
  handles either.
- The code that runs is always available behind a "Show code" toggle, for
  troubleshooting.
- Variant for long inputs kept in their own file (as 2.2 does today): the form
  is bound to that file instead of a string in the cell.
- To decide: whether revealed code is editable or read-only by default; which
  field types to support first.

**Assistant**

- The explain → how to fix → fix-on-request order (in PoC 2 already).
- Review of assistant edits: diff, Revert, Keep, Keep all.
- Reference solutions hidden from the assistant.
- Suggested questions: few, conservative, and shown in the notebook next to
  the cell they apply to, not in the assistant panel (which may be closed).
  Clicking one opens the panel and asks it about that cell. A well-written
  exercise should not need orientation prompts, so there are none.
  - On a cell that failed: "Why did this fail?", "What is this test
    checking?" (when a test raised the failure), "I'm stuck: give me a hint,
    not the solution."
  - On an exercise cell that passes: "Review my solution: what weakness or
    edge case did I miss?", "Ask me a few questions to check my
    understanding."
  - Instructor-written prompts: an instructor can attach one or a few
    suggested prompts to an exercise (for example "What else can I try?" where
    further experimentation makes sense). They appear with the others.
  - No shortcut that asks the assistant to do the work ("Implement" is
    removed). Doing it for the participant stays possible by asking in chat.
  - To decide: how instructor prompts are written in the file; how a "passing"
    exercise is recognised; whether the empty panel shows anything beyond a
    one-line description.
- Exercises whose deliverable is a file (for example 2.2's prompt text):
  assistant file edits exist behind a flag but are not shown in the UI.

**Content**

- `*_solution.py` stays the single source of truth. The build gains a notebook
  target: it writes the `# %%` notebook and its solutions file directly from
  the parsed solution file (prose strings become instruction cells, the
  `SOLUTION` branch becomes the reference solution). This replaces converting
  the generated markdown, which loses that information.
- Authors need a way to state, per cell, what the interface now uses: exercise
  name, instructor prompts, solution on or off, form fields and hidden code.
  Proposed: metadata on the `# %%` line in the solution file, passed through.
- **Both formats are supported for now**, from the same solution file: the
  existing `*_instructions.md` for participants who paste code by hand, and
  the new notebook. Nothing in the current conventions is dropped yet.
- Consequences of supporting both:
  - Anything added for the notebook (cell metadata, form annotations, hidden
    code, instructor prompts) must be harmless in the instructions: the
    marker line still renders as a plain `# %%`, and a form cell reads as
    ordinary code with a variable to edit.
  - The "create `dayD_answers.py` and paste each block" setup text belongs
    only in the instructions, so the build needs a way to mark content as
    for one format only. To decide how.
- Unchanged: `*_test.py` (imported by notebook cells as by answer files),
  hints, ratings, scaffolds that run before being filled in.
- CI: check each generated notebook runs as a scaffold without crashing and
  passes its tests with the solutions substituted.
- Solution files sit in the same checkout participants clone, inside the
  folder the assistant can read. Either exclude them from the assistant's file
  access or distribute built notebooks without them.
- Each section's environment becomes the kernel for its notebook (tried for
  2.2 only as far as imports).
- Open: how exercises should change when the assistant does much of the
  typing (more inputs, analysis and review; ratings were calibrated for
  hand-coding).

**Running it for a cohort**

- Today: one notebook and one user per server, bound to localhost.
- Solutions are hidden only from the assistant's own tools; code run in the
  kernel can read anything the participant can.
- The kernel is not sandboxed.
- Per-participant VMs through the instructor tooling, with Claude Code
  configured for OpenRouter; every assistant turn is billed to that key.

## Open questions

- How soon ipywidgets are needed, which sets when A starts.
- Whether solutions must be truly out of reach (off the machine or a
  sandboxed kernel) or hidden-by-default is enough.
- Whether to offer a "propose, then approve" mode for assistant edits in
  addition to review after the fact.
- Where the sidecar lives and whether it is an `.ipynb`.
- Whether one server should serve several notebooks (a section list or file
  browser).
- How file-deliverable exercises appear in the notebook.
- Whether instructors need a view of participant progress.
- Default model and cost limits for the assistant.

## Feedback log

- **Explain, not fix.** "Ask the assistant to fix this" became "Ask the
  assistant to explain this"; the help order in Principle 1 is the rule for
  the interface and the assistant. Done in PoC 2 and the mockup.
- **Lock instruction cells:** yes.
- **Notebook-wide undo and redo:** yes.
- **Architecture and format:** option A and the `# %%` file format approved.
- **Flexibility** to evolve the tool and add custom features is a priority.
- **Form cells.** For inputs such as a monitor prompt, show a text box, Run
  and results; the executing code stays viewable, and instructors can hide it
  by default. Same file format and test functions underneath. Approved;
  take inspiration from Colab's forms.
- **Run all before.** Each cell needs an easy-to-reach button that runs all
  cells above it.
- **Peek solution less prominent.** Keep the feature, but as shown it looks
  like an invitation to use it. Decided: always available, in a "more" menu;
  instructors can switch it off.
- **Suggested questions.** Be conservative: a well-written exercise should not
  need most of them. Keep "Why did this fail?", "What is this test checking?",
  "I'm stuck: give me a hint, not the solution.", "Review my solution: what
  weakness or edge case did I miss?" and "Ask me a few questions to check my
  understanding." Show them in the main interface when the context fits, not
  in the assistant panel. Let instructors add one or a few prompts per
  exercise. Remove the "Implement" shortcut.
- **Run state.** Make it easier to tell whether a cell has already been
  executed.
- **Content formats.** For now, support both the old instructions (pasting
  code by hand) and the new notebook format.
