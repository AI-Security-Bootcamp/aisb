// End-to-end check of the PoC, driven like a participant would use it.
//
// Opens the UI in headless Chromium, sends one chat message to the agent, and
// reports which notebook cells changed (source, output, "agent touched" note)
// without the page reloading. Screenshots are written along the way.
//
// Usage:
//   JUPYTER_TOKEN=poc ./run.sh /path/to/a/COPY/of/examples   # the agent edits files!
//   node verify/verify.js <outDir> "<message for the agent>" [timeoutSeconds]
//
// Requires Playwright with Chromium (`require('playwright')` must resolve).
const { chromium } = require('playwright');
const fs = require('fs');

const BASE_URL = process.env.POC_URL || 'http://127.0.0.1:8888';
const TOKEN = process.env.JUPYTER_TOKEN || 'poc';

(async () => {
  const [outDir, message, timeoutSeconds] = process.argv.slice(2);
  fs.mkdirSync(outDir, { recursive: true });

  const browser = await chromium.launch();
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 2
  });
  const page = await context.newPage();
  let navigations = 0;
  page.on('framenavigated', frame => {
    if (frame === page.mainFrame()) navigations++;
  });

  // "/" redirects to the first exercise notebook (see run.sh).
  await page.goto(`${BASE_URL}/?token=${TOKEN}`);
  await page.waitForSelector('.jp-Notebook .jp-CodeCell', { timeout: 60000 });
  const input = page.locator('.jp-chat-input-container textarea').first();
  await input.waitFor({ timeout: 30000 });
  await page.waitForTimeout(4000);
  await page.screenshot({ path: `${outDir}/01-overview.png` });

  /** Source, output and agent note of every code cell, read from the DOM. */
  const readCells = () =>
    page.$$eval('.jp-Notebook .jp-CodeCell', cells =>
      cells.map(cell => ({
        source: (cell.querySelector('.cm-content')?.innerText || '').slice(0, 120),
        output: (cell.querySelector('.jp-OutputArea')?.innerText || '').slice(0, 120),
        agentNote: cell.dataset.aisbAgent || null
      }))
    );
  const readChat = () =>
    page.$$eval('.jp-chat-message', messages =>
      messages.map(m => m.innerText.replace(/\s+/g, ' ').slice(0, 300))
    );

  const before = await readCells();
  navigations = 0; // only count navigations after the UI has loaded

  await input.click();
  await page.keyboard.type(message);
  await page.keyboard.press('Enter');

  // Poll until the agent has touched a cell and the chat has stopped changing.
  const deadline = Date.now() + Number(timeoutSeconds || 240) * 1000;
  let step = 0;
  let previousChat = '';
  let finished = false;
  while (Date.now() < deadline && !finished) {
    await page.waitForTimeout(2500);
    step++;
    await page.screenshot({
      path: `${outDir}/02-progress-${String(step).padStart(2, '0')}.png`
    });
    const chat = JSON.stringify(await readChat());
    if (chat !== previousChat) {
      console.log(`[${step}] chat: ${chat}`);
    }
    const typing = await page.getByText('is typing').count();
    const touched = (await readCells()).some(cell => cell.agentNote);
    finished = touched && !typing && chat === previousChat;
    previousChat = chat;
  }

  const after = await readCells();
  console.log(`\nPage navigations since the message was sent: ${navigations}`);
  after.forEach((cell, index) => {
    if (JSON.stringify(cell) !== JSON.stringify(before[index])) {
      console.log(`cell ${index} before: ${JSON.stringify(before[index])}`);
      console.log(`cell ${index} after:  ${JSON.stringify(cell)}`);
    }
  });
  await page.screenshot({ path: `${outDir}/03-after.png` });
  await browser.close();
  process.exit(finished ? 0 : 1);
})();
