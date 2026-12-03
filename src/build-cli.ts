#!/usr/bin/env node
/**
 * img-auto-parallax-build precompute <patterns...> [--model name] [--resolution n|full] [--map-size model|full] [--levels n] [--suffix s] [--force]
 */
import process from 'node:process'
import { parseArgs } from 'node:util'
import { precompute } from './node'

const HELP = `Usage: img-auto-parallax-build precompute <patterns...> [options]

Generate depth maps (photo.jpg -> photo.depth.png) for <img-auto-parallax src-depth>.

Options:
  --model <name>       depth-anything (default) | midas | fastdepth
  --resolution <px>    model input long side (default 518), or "full" (slow, usually softer)
  --map-size <size>    model (default): the model's output size, small; the browser
                       upsamples it along the photo's edges. full: 1:1 with the photo
  --levels <n>         gray levels in the map, 2-256 (default 128; fewer is smaller)
  --suffix <suffix>    output suffix (default .depth.png)
  --force              regenerate even when up to date
  -h, --help           show this help
`

async function main(): Promise<void> {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      'model': { type: 'string' },
      'resolution': { type: 'string' },
      'map-size': { type: 'string' },
      'levels': { type: 'string' },
      'suffix': { type: 'string' },
      'force': { type: 'boolean' },
      'help': { type: 'boolean', short: 'h' },
    },
  })
  const [command, ...patterns] = positionals
  if (values.help || command !== 'precompute' || patterns.length === 0) {
    process.stdout.write(HELP)
    process.exitCode = values.help ? 0 : 1
    return
  }
  const started = performance.now()
  const result = await precompute(patterns, {
    model: values.model,
    resolution: values.resolution === undefined || values.resolution === 'full'
      ? values.resolution
      : Number(values.resolution),
    mapSize: values['map-size'] === 'full'
      ? 'full'
      : undefined,
    levels: values.levels
      ? Number(values.levels)
      : undefined,
    suffix: values.suffix,
    force: values.force,
    onProgress: ({ output, status, index, total }) => {
      process.stdout.write(`[${index + 1}/${total}] ${status === 'cached'
        ? 'cached   '
        : 'generated'} ${output}\n`)
    },
  })
  const seconds = ((performance.now() - started) / 1000).toFixed(1)
  process.stdout.write(`${result.generated.length} generated, ${result.cached.length} up to date, in ${seconds}s\n`)
}

main().catch((error) => {
  console.error(error)
  process.exitCode = 1
})
