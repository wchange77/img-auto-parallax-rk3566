#!/usr/bin/env node
// Renders the current parallax effect off-line: sweep the pointer from -1 to +1 over a card
// and save frames + a contact sheet. Nothing touches the board.
//
//   node tools/depth_tour.mjs            -> out/tour/*.png
import { mkdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

const BASE = process.env.GALLERY_URL || 'http://127.0.0.1:8787/gallery/'
const STEPS = Number(process.env.STEPS || 24)
const SHOTS = (process.env.SHOTS || '2,9').split(',').map(Number)
mkdirSync('out/tour', { recursive: true })

const browser = await chromium.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
})
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1 })

for (const index of SHOTS) {
  await page.goto(`${BASE}?i=${index}&auto=0&px=0`, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(() => window.__gallery && window.__gallery.status().state === 'ready', null, { timeout: 90000 })
  await page.waitForTimeout(1200)

  const info = await page.evaluate(() => {
    const g = window.__gallery
    const box = g.layout(g.index)
    return { box: { x: Math.round(box.x), y: Math.round(box.y), w: Math.round(box.w), h: Math.round(box.h) }, name: g.status().photo }
  })
  console.log(index, info.name, JSON.stringify(info.box))

  // two stills (depth view + flat) for the panel sheet
  await page.evaluate(() => { window.__gallery.pointer.x = window.__gallery.pointerTarget.x = 0 })
  await page.waitForTimeout(300)
  await page.screenshot({ path: `out/tour/${info.name}-flat.png` })
  await page.evaluate(() => { window.__gallery.view = 1 })
  await page.waitForTimeout(300)
  await page.screenshot({ path: `out/tour/${info.name}-depth.png` })
  await page.evaluate(() => { window.__gallery.view = 0 })

  // sweep
  for (let k = 0; k < STEPS; k++) {
    const v = +((-1 + 2 * k / (STEPS - 1)) * 0.95).toFixed(3)
    await page.evaluate((val) => {
      const g = window.__gallery
      g.pointer.x = val
      g.pointerTarget.x = val
      g.pointer.y = 0
      g.pointerTarget.y = 0
    }, v)
    await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))
    await page.screenshot({ path: `out/tour/${info.name}-${String(k).padStart(2, '0')}.png` })
  }
}
await browser.close()
console.log('frames done')
