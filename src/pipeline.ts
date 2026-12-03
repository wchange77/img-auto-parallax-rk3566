import type { Buffer, Gpu, Surface, Target } from 'vgpu'
import type { DepthProcessor } from './depth-processor'
import type { DepthModelSpec } from './models'
import type { PrecompiledFrame, PreparedFrame } from './preprocess'
import type { ParallaxDrawParams, ParallaxRenderer } from './renderer'
import { createDepthProcessor } from './depth-processor'
import { createParallaxRenderer } from './renderer'

/**
 * Convenience composition of {@link DepthProcessor} and {@link ParallaxRenderer} for
 * single-source elements like `<img-auto-parallax>`.
 */
export interface ParallaxPipeline {
  readonly hasResult: boolean
  readonly depth: DepthProcessor
  readonly renderer: ParallaxRenderer
  /** Store a new depth result (still GPU-resident) together with its frame. */
  update: (depth: Buffer, model: DepthModelSpec, prepared: Omit<PreparedFrame, 'nchw'>) => void
  /** Store a precompiled nearness map (0..1, near = 1) together with its frame. */
  setNearness: (frame: PrecompiledFrame) => void
  draw: (output: Surface | Target, params: ParallaxDrawParams) => void
  dispose: () => void
}

export function createParallaxPipeline(gpu: Gpu, label = 'img-auto-parallax'): ParallaxPipeline {
  const depth = createDepthProcessor(gpu, label)
  const renderer = createParallaxRenderer(gpu, label)

  return {
    get hasResult() {
      return depth.hasDepth
    },
    depth,
    renderer,

    update(rawDepth, model, prepared) {
      const colour = renderer.setColour({ rgba: prepared.rgba, size: prepared.colourSize })
      renderer.snapFocus()
      depth.fromModelBuffer(rawDepth, model, prepared.depthSize, colour)
    },

    setNearness(frame) {
      const colour = renderer.setColour({ rgba: frame.rgba, size: frame.colourSize })
      renderer.snapFocus()
      depth.fromNearness(frame.nearness, frame.depthSize, colour)
    },

    draw(output, params) {
      renderer.draw(output, depth, params)
    },

    dispose() {
      renderer.dispose()
      depth.dispose()
    },
  }
}
