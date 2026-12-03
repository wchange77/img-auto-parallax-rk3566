// Capture a short paging sequence and assemble an animated GIF for the README.
import { mkdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

mkdirSync('out/frames', { recursive: true })
const b = await chromium.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' })
const p = await b.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1 })
await p.goto('http://127.0.0.1:8787/?i=2&auto=0&px=0.55&py=-0.3', { waitUntil: 'domcontentloaded' })
await p.waitForFunction(() => window.__gallery && window.__gallery.items[window.__gallery.index].state === 'ready', null, { timeout: 90000 })
await p.waitForTimeout(1500)

const FRAMES = 34
for (let i = 0; i < FRAMES; i++) {
  if (i === 6 || i === 20) await p.keyboard.press('ArrowRight')
  await p.screenshot({ path: `out/frames/f${String(i).padStart(2, '0')}.png` })
  await p.waitForTimeout(90)
}
await b.close()
console.log('frames done')
