#!/usr/bin/env node
// Build gallery/manifest.json: photo + depth sizes, curated order.
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs'
import { basename, extname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import jpeg from 'jpeg-js'
import { PNG } from 'pngjs'

const ROOT = fileURLToPath(new URL('..', import.meta.url))
const PHOTOS = join(ROOT, 'gallery/photos')
const DEPTHS = join(ROOT, 'gallery/depths')
// alternate depth sets (same photos, different model) — present only if generated
const ALT = {
  zip: join(ROOT, 'gallery/depths-zip'),
  'zip-unfold': join(ROOT, 'gallery/depths-zip-unfold'),
}

const names = readdirSync(PHOTOS).filter(f => /\.jpe?g$/i.test(f)).map(f => basename(f, '.jpg'))

// interleave the upstream set (curated, real depth-of-field photos) with the picsum set
const repo = names.filter(n => !n.startsWith('picsum-')).sort()
const picsum = names.filter(n => n.startsWith('picsum-')).sort()
const order = []
for (let i = 0; i < Math.max(repo.length, picsum.length); i++) {
  if (repo[i]) order.push(repo[i])
  if (picsum[i]) order.push(picsum[i])
}

const items = []
for (const name of order) {
  const img = jpeg.decode(readFileSync(join(PHOTOS, name + '.jpg')), { useTArray: true })
  const d = PNG.sync.read(readFileSync(join(DEPTHS, name + '.depth.png')))
  const item = {
    name,
    photo: `photos/${name}.jpg`,
    depth: `depths/${name}.depth.png`,
    w: img.width,
    h: img.height,
    dw: d.width,
    dh: d.height,
    aspect: +(img.width / img.height).toFixed(4),
  }
  if (existsSync(join(ROOT, 'gallery/shifts', `${name}.png`)))
    item.shift = `shifts/${name}.png`
  for (const [key, dir] of Object.entries(ALT)) {
    if (existsSync(join(dir, `${name}.depth.png`)))
      item[`depth-${key}`] = `depths-${key}/${name}.depth.png`
  }
  items.push(item)
}

writeFileSync(join(ROOT, 'gallery/manifest.json'), `${JSON.stringify({ count: items.length, items }, null, 2)}\n`)
console.log(`manifest: ${items.length} items`)
for (const it of items.slice(0, 4)) console.log(` ${it.name} ${it.w}x${it.h} depth ${it.dw}x${it.dh}`)
