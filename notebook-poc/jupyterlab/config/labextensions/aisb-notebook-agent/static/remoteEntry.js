/*
 * aisb-notebook-agent: a JupyterLab extension written by hand, without a build.
 *
 * JupyterLab normally loads "prebuilt" extensions as webpack module-federation
 * containers. A container is just an object with `init(shareScope)` and
 * `get(moduleName)`, registered on `window._JUPYTERLAB[<package name>]`, so a
 * small extension can provide one directly and skip the whole toolchain. The
 * price is that it cannot `import` JupyterLab packages; it works through the
 * `app` object (commands, shell, service manager) and plain DOM instead.
 *
 * The extension does four things:
 *   1. Opens the agent chat in the right side panel when the app starts.
 *   2. Marks the cells the agent edits or runs, so its actions are visible.
 *   3. Adds a "Show reference solution" button to exercise cells.
 *   4. Works around duplicate tabs for jupytext notebooks after a reload.
 */
(function () {
  'use strict';

  const PACKAGE_NAME = 'aisb-notebook-agent';
  const CHAT_NAME = 'agent';
  const CHAT_PANEL_ID = 'JupyterlabChat:sidepanel';
  const HIGHLIGHT_MS = 6000;
  const JUPYTEXT_FACTORY = 'Jupytext Notebook';

  // Commands that Jupyter AI's notebook tools run in the browser on behalf of
  // the agent, mapped to the verb shown on the cell.
  const AGENT_COMMANDS = {
    'jupyterlab-ai-commands:set-cell-content': 'edited',
    'jupyterlab-ai-commands:add-cell': 'added',
    'jupyterlab-ai-commands:run-cell': 'ran'
  };

  // -------------------------------------------------------------------------
  // Helpers
  // -------------------------------------------------------------------------

  /** Whether a main-area widget is a notebook panel (duck-typed). */
  function isNotebookPanel(widget) {
    return Boolean(
      widget && widget.context && widget.content && widget.content.widgets
    );
  }

  /** All notebook panels currently open in the main area. */
  function notebookPanels(app) {
    return Array.from(app.shell.widgets('main')).filter(isNotebookPanel);
  }

  /** Find the widget of the cell with this nbformat id, in any open notebook. */
  function findCell(app, cellId, notebookPath) {
    for (const panel of notebookPanels(app)) {
      if (notebookPath && panel.context.path !== notebookPath) {
        continue;
      }
      const cell = panel.content.widgets.find(c => c.model.id === cellId);
      if (cell) {
        return cell;
      }
    }
    return null;
  }

  function currentTime() {
    return new Date().toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit'
    });
  }

  // -------------------------------------------------------------------------
  // 1. Open the agent chat next to the notebook
  // -------------------------------------------------------------------------

  async function openAgentChat(app) {
    // Opens `agent.chat` in the server root, creating it on first use.
    await app.commands.execute('jupyterlab-chat:openWithMessage', {
      name: CHAT_NAME,
      inSidePanel: true
    });
    app.shell.activateById(CHAT_PANEL_ID);
  }

  // -------------------------------------------------------------------------
  // 2. Make the agent's notebook actions visible
  // -------------------------------------------------------------------------

  /**
   * Highlight the cell and leave a note such as "Agent edited 14:02 · ran 14:03"
   * under it. The note is rendered by CSS from the `data-aisb-agent` attribute,
   * so no DOM nodes are added to the cell.
   */
  function markAgentAction(cell, verb) {
    const actions = cell.aisbAgentActions || (cell.aisbAgentActions = {});
    actions[verb] = currentTime();
    const summary = Object.entries(actions)
      .map(([name, time]) => `${name} ${time}`)
      .join(' · ');
    cell.node.dataset.aisbAgent = `Agent ${summary}`;

    // Highlight the cell for a few seconds; the note above stays.
    cell.node.classList.add('aisb-agent-touched');
    clearTimeout(cell.aisbAgentTimer);
    cell.aisbAgentTimer = setTimeout(
      () => cell.node.classList.remove('aisb-agent-touched'),
      HIGHLIGHT_MS
    );
    cell.node.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  }

  function watchAgentCommands(app) {
    app.commands.commandExecuted.connect(async (_, executed) => {
      const verb = AGENT_COMMANDS[executed.id];
      if (!verb) {
        return;
      }
      const args = executed.args || {};

      // A run is marked as soon as it starts; edits once they are applied.
      if (verb === 'ran' && args.cellId) {
        const cell = findCell(app, args.cellId, args.notebookPath);
        if (cell) {
          markAgentAction(cell, verb);
        }
        return;
      }

      let result = {};
      try {
        result = (await executed.result) || {};
      } catch (error) {
        return; // The command failed, so the notebook did not change.
      }
      const cellId = result.cellId || args.cellId;
      const cell = cellId && findCell(app, cellId, result.notebookPath);
      if (cell) {
        markAgentAction(cell, verb);
      }
    });
  }

  // -------------------------------------------------------------------------
  // 3. "Show reference solution" button on exercise cells
  // -------------------------------------------------------------------------

  async function fetchSolution(app, notebookPath, exercise) {
    const settings = app.serviceManager.serverSettings;
    const query = new URLSearchParams({ notebook: notebookPath, exercise });
    const response = await fetch(`${settings.baseUrl}aisb/solution?${query}`, {
      headers: settings.token
        ? { Authorization: `token ${settings.token}` }
        : {}
    });
    if (!response.ok) {
      throw new Error(`No reference solution found (HTTP ${response.status})`);
    }
    return (await response.json()).source;
  }

  /** Add the solution button below the input of one exercise cell (once). */
  function addSolutionButton(app, panel, cell) {
    const exercise = cell.model.getMetadata('exercise');
    if (!exercise || cell.node.querySelector(':scope > .aisb-solution')) {
      return;
    }

    const container = document.createElement('div');
    container.className = 'aisb-solution';
    const button = document.createElement('button');
    button.className = 'aisb-solution-button';
    button.textContent = 'Show reference solution';
    const code = document.createElement('pre');
    code.className = 'aisb-solution-code';
    code.hidden = true;
    container.append(button, code);

    button.addEventListener('click', async () => {
      if (!code.hidden) {
        code.hidden = true;
        button.textContent = 'Show reference solution';
        return;
      }
      try {
        code.textContent = await fetchSolution(
          app,
          panel.context.path,
          exercise
        );
      } catch (error) {
        code.textContent = String(error.message || error);
      }
      code.hidden = false;
      button.textContent = 'Hide reference solution';
    });

    // Place it between the cell's input and its outputs.
    const input = cell.node.querySelector(':scope > .jp-Cell-inputWrapper');
    cell.node.insertBefore(container, input ? input.nextSibling : null);
  }

  /** Decorate a notebook now and whenever its list of cells changes. */
  async function setUpNotebook(app, panel, seen) {
    if (seen.has(panel)) {
      return;
    }
    seen.add(panel);
    // Opening an exercise: give the notebook the space of the file browser.
    app.shell.collapseLeft();
    await panel.context.ready;

    const decorate = () => {
      for (const cell of panel.content.widgets) {
        addSolutionButton(app, panel, cell);
      }
    };
    decorate();
    // Cell widgets are created just after the model changes, so wait a tick.
    panel.content.model.cells.changed.connect(() => setTimeout(decorate, 50));
  }

  // -------------------------------------------------------------------------
  // 4. Keep one tab per jupytext notebook across page reloads
  // -------------------------------------------------------------------------

  /**
   * JupyterLab remembers open notebooks and reopens them after a reload with
   * the stock "Notebook" factory, even if they are jupytext `.py` files that
   * were opened with the "Jupytext Notebook" factory. Later opens (the URL, the
   * agent's tools) then do not recognise the restored tab and add a second one
   * for the same file. Rewriting the factory of such requests makes every open
   * of a text notebook resolve to the same tab.
   */
  function openTextNotebooksWithJupytext(app) {
    const execute = app.commands.execute.bind(app.commands);
    app.commands.execute = (id, args) => {
      const isTextNotebook =
        id === 'docmanager:open' &&
        args &&
        args.factory === 'Notebook' &&
        typeof args.path === 'string' &&
        !args.path.endsWith('.ipynb');
      if (isTextNotebook) {
        return execute(id, { ...args, factory: JUPYTEXT_FACTORY });
      }
      return execute(id, args);
    };
  }

  // -------------------------------------------------------------------------
  // Plugin and module-federation container
  // -------------------------------------------------------------------------

  const plugin = {
    id: `${PACKAGE_NAME}:plugin`,
    description: 'Agent chat auto-open, agent activity marks, solution peek.',
    autoStart: true,
    activate: app => {
      const seen = new WeakSet();
      const scan = () => {
        for (const panel of notebookPanels(app)) {
          setUpNotebook(app, panel, seen).catch(console.error);
        }
      };

      openTextNotebooksWithJupytext(app);
      watchAgentCommands(app);
      app.shell.currentChanged.connect(scan);
      app.restored.then(() => {
        scan();
        openAgentChat(app).catch(error =>
          console.warn(`${PACKAGE_NAME}: could not open the chat`, error)
        );
      });
    }
  };

  window._JUPYTERLAB = window._JUPYTERLAB || {};
  window._JUPYTERLAB[PACKAGE_NAME] = {
    // Nothing is consumed from, or contributed to, the shared module scope.
    init: () => Promise.resolve(),
    get: moduleName => {
      if (moduleName !== './extension') {
        return Promise.reject(new Error(`Unknown module ${moduleName}`));
      }
      return Promise.resolve(() => ({ __esModule: true, default: plugin }));
    }
  };
})();
