const { chromium } = require('C:/Users/kenlu/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');

const edge = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const pageUrl = 'file:///C:/Users/kenlu/.codex/visualizations/2026/08/22/01a029df-da48-76f2-9a02-ebb902cb25df/glim4-scaling-100m.html';
const outputRoot = 'C:/Users/kenlu/.codex/visualizations/2026/08/22/01a029df-da48-76f2-9a02-ebb902cb25df';

(async () => {
  const browser = await chromium.launch({ headless: true, executablePath: edge });
  for (const width of [736, 360]) {
    const page = await browser.newPage({ viewport: { width, height: 600 }, deviceScaleFactor: 1 });
    await page.goto(pageUrl, { waitUntil: 'networkidle' });
    await page.waitForFunction(() => document.querySelectorAll('.series-line').length === 3);
    await page.screenshot({ path: `${outputRoot}/glim4-scaling-playwright-${width}.png` });
    const audit = await page.evaluate(() => ({
      viewport: document.documentElement.clientWidth,
      scrollWidth: document.documentElement.scrollWidth,
      series: document.querySelectorAll('.series-line').length,
      title: document.querySelector('h2')?.textContent,
    }));
    console.log(JSON.stringify({ width, ...audit }));
    await page.close();
  }
  await browser.close();
})();
