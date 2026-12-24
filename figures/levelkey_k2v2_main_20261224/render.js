// Export levelkey_k2v2_main.svg to PNG (2x) and vector PDF with Chromium (Playwright).
// Usage: node figures/levelkey_k2v2_main_20261224/render.js
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

(async () => {
  const dir = __dirname;
  const svg = fs.readFileSync(path.join(dir, 'levelkey_k2v2_main.svg'), 'utf8');
  const width = Number(/width="(\d+)"/.exec(svg)[1]);
  const height = Number(/height="(\d+)"/.exec(svg)[1]);
  const html = `<!doctype html><html><head><meta charset="utf-8"><style>
    @page { size: ${width}px ${height}px; margin: 0 }
    html, body { margin: 0; padding: 0; background: #fff }
    svg { display: block }
  </style></head><body>${svg}</body></html>`;
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 2 });
  await page.setContent(html);
  await page.screenshot({ path: path.join(dir, 'levelkey_k2v2_main.png'), clip: { x: 0, y: 0, width, height } });
  await page.pdf({ path: path.join(dir, 'levelkey_k2v2_main.pdf'), width: `${width}px`, height: `${height}px`,
                   printBackground: true, pageRanges: '1' });
  await browser.close();
  console.log(`rendered ${width}x${height} -> PNG (2x) + PDF`);
})();
