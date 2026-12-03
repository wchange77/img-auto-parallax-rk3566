#!/usr/bin/env node
// Drive the gallery in a real Chrome (playwright-core, system Chrome — no browser download).
// Usage:
//   node tools/shot.mjs                       # interactive-ish: 1 shot after boot
//   node tools/shot.mjs --keys 3 --px 0.8     # press → 3 times, then shoot
//   node tools/shot.mjs --view depth --i 7
import { mkdirSync } from 'node:fs'
import { chromium } from 'playwright-core'

const args = process.argv.slice(2)
const get = (name, dflt) => {
  const i = args.indexOf(`--${name}`)
  return i >= 0 ? args[i + 1] : dflt
}
const OUT = get('out', 'out/gallery.png')
const INDEX = get('i', '0')
const PX = get('px', '0.65')
const PY = get('py', '-0.25')
const KEYS = Number(get('keys', '0'))
const VIEW = get('view', 'colour')
const WAIT = Number(get('wait', '1200'))
const LIVE = args.includes('--live')
const GAP = Number(get('gap', '300'))
const AFTER = Number(get('after', '220'))

mkdirSync('out', { recursive: true })

const browser = await chromium.launch({
  executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  args: ['--force-device-scale-factor=1', '--hide-scrollbars'],
})
const page = await browser.newPage({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 1 })
page.on('console', (m) => {
  if (m.type() === 'error' || m.type() === 'warning') console.log(`[console.${m.type()}] ${m.text()}`)
})
page.on('pageerror', e => console.log(`[pageerror] ${e.message}`))

const base = `?i=${INDEX}&px=${PX}&py=${PY}${VIEW === 'depth' ? '&view=depth' : ''}`
if (LIVE) {
  // real animation loop: the page the user actually opens
  await page.goto(`http://127.0.0.1:8787/${base}&auto=0`, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(() => window.__gallery && window.__gallery.items[window.__gallery.index].state === 'ready', null, { timeout: 90000 })
  await page.waitForTimeout(WAIT)
  for (let k = 0; k < Math.abs(KEYS); k++) {
    await page.keyboard.press(KEYS > 0 ? 'ArrowRight' : 'ArrowLeft')
    await page.waitForTimeout(GAP)
  }
  await page.waitForTimeout(AFTER)
}
else {
  await page.goto(`http://127.0.0.1:8787/${base}&shot=1`, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(() => document.title.startsWith('ready'), null, { timeout: 90000 })
  await page.waitForTimeout(WAIT)
}

await page.screenshot({ path: OUT })
const info = await page.evaluate(() => ({
  title: document.title,
  photo: document.body.dataset.photo,
  counter: document.getElementById('counter').textContent,
  fps: document.getElementById('fps').textContent,
  loaded: document.body.dataset.loaded,
  stage: document.body.dataset.stage,
  state: window.__gallery ? window.__gallery.items[window.__gallery.index].state : null,
  near: window.__gallery ? String(!!window.__gallery.items[window.__gallery.index].near) : null,
}))
console.log(JSON.stringify(info))
await browser.close()
