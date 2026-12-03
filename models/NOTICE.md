# Bundled models

## Depth Anything V2 Small (`depth-anything-v2-small-q4f16.onnx`)

By Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng and Hengshuang Zhao.
Apache License 2.0, see [`LICENSE-2.0.txt`](./LICENSE-2.0.txt).

- Original weights: https://huggingface.co/depth-anything/Depth-Anything-V2-Small
- ONNX export (q4f16 quantisation, unmodified): https://huggingface.co/onnx-community/depth-anything-v2-small
- SHA-256: `eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e`

Only the *Small* variant is Apache-2.0; Base and Large are CC-BY-NC-4.0 and are not bundled.

## FastDepth (`fastdepth-320x256.onnx`)

By Diana Wofk, Fangchang Ma, Tien-Ju Yang, Sertac Karaman and Vivienne Sze (MIT).
MIT License, see [`LICENSE-fastdepth.txt`](./LICENSE-fastdepth.txt).

- Source: https://github.com/dwofk/fast-depth
- ONNX export (320×256 input), as used by https://vgpu.sh/examples/depth-estimation
- SHA-256: `dfc532a08f0ee34283d890d845e3824973f17240ad1d7eb617d9959ec8dc23c9`

## Not bundled

MiDaS v2.1 small (MIT, https://github.com/isl-org/MiDaS, 64 MB) loads on demand from
`https://vgpu.sh/models/depth/midas-v21-small-256.onnx`.
