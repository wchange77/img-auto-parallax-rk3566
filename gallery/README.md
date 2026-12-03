# gallery · 无限画布视差照片浏览器

零依赖的原生 WebGL2 页面（`#version 300 es`，和 Android 的 GLES 3.x 同方言）。40 张照片、40 张预计算深度图，左右键环形滑动，每张照片内部按深度做视差位移。

```bash
# 必须在仓库根目录起服务（相对路径要用到 gallery/manifest.json）
python3 -m http.server 8787 --directory gallery
open http://127.0.0.1:8787/
```

## 交互

| 输入 | 行为 |
|---|---|
| <kbd>←</kbd> <kbd>→</kbd> | 前后翻页（环形，浮点相机 + 指数缓动） |
| <kbd>空格</kbd> | 自动播放（2.6 s 一张）/ 暂停 |
| <kbd>D</kbd> | 深度视图（显示实际参与 warp 的近景图） |
| <kbd>[</kbd> <kbd>]</kbd> | 视差强度 ×1.15 / ÷1.15 |
| 鼠标移动 | 位移方向（`pointer` −1..1，缓动 3.2/s） |
| 滚轮 | 翻页 |

没鼠标时指针按正弦缓慢摆动，画面不会僵死。

## 管线

每张照片第一次出现时做 4 个全屏 pass（`src/shaders.js`），产物缓存到显存：

```
depth.png (518×350, 8bit, 近=亮)
   │
   ├─ JBU：颜色引导联合双边上采样 → 显示分辨率  (radius 2, σs 1.0, σr 0.08)
   ├─ dilate → erode（圆盘半径 = 长边/512）：形态学闭运算
   └─ sharpen：十字 ±4 判遮挡边 → 吸附局部极值 + 近侧长 1–4 px
   ↓
nearness (R16F) + colour (RGBA8)  →  每帧 warp
```

每帧只在可见卡片上跑 1 个 pass：

```
u = 像素 uv，o = pointer × strength（按卡片高度归一）
steps = clamp(ceil(|o × texSize|), 4, 28)
从近到远步进：s = u − o × (h − focus)，命中 n(s) ≥ h 即停；
  命中处若 n−prevN > jump → 判为遮挡后露出的洞，用背景方向 9×3 采样补；
  否则按 secant 插值取色；
```

近景图分辨率 = **卡片在屏幕上的实际像素**（不是固定的 1240）。这是和上游 demo 的一处刻意差异：按更大分辨率准备再缩小采样，会在中景草地/树叶上产生横条纹（缩小采样没有 mipmap），改成 1:1 之后干净了。

## 参数

URL 参数（都可不传）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `i` | 0 | 起始索引 |
| `strength` | 0.03 | 最大位移，卡片高度的比例 |
| `focus` | 0.35 | 保持不动的深度（< 它往后，> 它往前） |
| `jump` | 0.08 | 判为遮挡洞的深度跳变阈值 |
| `hole` | 1 | 0 = 不补洞（对照用） |
| `snap` | 1 | 0 = 跳过边缘吸附 |
| `view` | colour | `depth` = 深度视图 |
| `depth` | `da` | 深度来源：`da`（DA-V2-S 518）/ `zip`（ZipDepth 448×256）/ `zip-unfold`（512×288） |
| `warp` | `mlbw` | 位移来源：`mlbw`（学习式两层位移贴图）/ `march`（原来的 ray-march + 邻域补洞） |
| `mscale` | 0.35 | mlbw 位移（px @192）到本页位移的换算系数 |
| `shot` | — | 1 = 确定性单帧（配合 Playwright 截图，等目标图准备好才渲染） |
| `diag` | — | 1 = 左下角显示 renderer / 格式 / 卡片状态 / 帧率（`shot` 模式自动开） |
| `bench` | 0 | 秒数：跑这么久后把帧时间 p50/p95 打进页面（板上量 fps 用） |
| `auto` | 1 | 0 = 不进自动播放 |

## 位移：从"猜"到"学"

原来每个像素沿位移方向做 ray-march 找表面，露出的洞用背景邻域平均补。接上 `mlbw_dfix_a_192x108`（1.2 MB，两层水平位移 + 两个混合 logit）之后，`?warp=march` 那条路径的"人像旁边拖出第二个人"的重影基本消失——A/B 见 [../docs/REPORT.md](../docs/REPORT.md) §12。

网络是**离线烘成贴图**的（`tools/bake_shifts.mjs` → `gallery/shifts/*.png`），所以页面里没有任何推理运行时：板上的 WebView 是 Chromium 83，没有 WebAssembly SIMD，onnxruntime-web 跑不起来；烘成贴图后板上零成本。

## 已修的坑（都是 issues 里点名过的）

- **回绕定位**（#1）：卡片间距按"半宽 + 44 px + 半宽"算，并且只在环上走**短边**，39→0 只跨一张卡而不是整圈；
- **淘汰后空卡**（#2）：被 LRU 淘汰的卡片会重新入队准备；解码位图另有上限（18 张），超了按最久未用关闭；
- **纵横坐标**（#3）：不再依赖 `UNPACK_FLIP_Y_WEBGL`（Canvas 与 ImageBitmap 在 Chrome 上的行为不一致），统一在 shader 里做一次 flip；
- **闭运算没接上**（#4）：锐化的输入改成闭运算结果（和上游 WGSL 一致），之前白跑两个 pass；
- **降级**（#6）：深度图缺失时照样显示照片（`uHasDepth=0`），单张失败最多重试 2 次；
- **就绪信号**（#14）：`window.__gallery.status()` + `document.body.dataset.state`，截图脚本按它判成功、失败返回非零。

## 性能（M 系列 / Chrome，1600×1000）

| 阶段 | 耗时 |
|---|---|
| 每张照片准备（4 pass，1080×720） | 3–6 ms，只做一次 |
| 每帧（3 张可见卡片，warp ≤ 28 步） | 实测稳 60 fps（HUD 右下角显示） |
| 显存 | 每张 ≈ 1080×720×(4 + 2) B ≈ 4.7 MB；只保留最近 12 张，LRU 淘汰 |

## 搬到 RK3566 时改什么

- Mali-G52 支持 GLES 3.2 → 这些 pass 可以照搬成 compute；实测这块板在 1920×1080、**28 步**下仍有 **50–53 fps**（见 REPORT §9.5），所以 28 步不必先降，先按发热再决定。注意 ES 3.20 的 image 格式没有 `r16f`，用 `rgba16f` 或 `r32f`。
- 骨架代码见 [../docs/PORT-RK3566.md](../docs/PORT-RK3566.md)：GLSL 全文、预算表、`R16F` 的扩展要求、NV12 输入处理、ncnn 实时小模型方案。
- 深度图不需要每帧算：本页就是"离线深度 + 实时 warp"的形态，和板上要走的路线完全一致。
