#!/usr/bin/env node
// Renders the current parallax effect off-line: sweep the pointer from -1 to +1 over a card
// and save frames. Nothing touches the board.
//
//   node tools/depth_tour.mjs                          -> out/tour/<photo>-NN.png
//   EXTRA="focus=0&strength=0.04" PREFIX=cur node tools/depth_tour.mjs
import { mkdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

const BASE = process.env.GALLERY_URL || 'http://127.0.0.1:8787/gallery/'
const STEPS = Number(process.env.STEPS || 24)
const SHOTS = (process.env.SHOTS || '2,9').split(',').map(Number)
const EXTRA = process.env.EXTRA || ''
const PREFIX = process.env.PREFIX || ''
mkdirSync('out/tour', { recursive: true })

const browser = await chromium.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
})
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1 })

for (const index of SHOTS) {
  const q = `?i=${index}&auto=0&px=0${EXTRA ? `&${EXTRA}` : ''}`
  await page.goto(`${BASE}${q}`, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(() => window.__gallery && window.__gallery.status().state === 'ready', null, { timeout: 90000 })
  await page.waitForTimeout(1200)
  const name = (await page.evaluate(() => window.__gallery.status().photo)) + (PREFIX ? `-${PREFIX}` : '')
  for (let k = 0; k < STEPS; k++) {
    const v = +((-1 + 2 * k / (STEPS - 1)) * 0.95).toFixed(3)
    await page.evaluate((val) => {
      const g = window.__gallery
      g.pointer.x = val; g.pointerTarget.x = val
      g.pointer.y = 0; g.pointerTarget.y = 0
    }, v)
    await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))
    await page.screenshot({ path: `out/tour/${name}-${String(k).padStart(2, '0')}.png` })
  }
  console.log('swept', name)
}
await browser.close()
