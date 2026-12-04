# 无限画布 · 视差照片浏览器

一个把 [antfu/img-auto-parallax](https://github.com/antfu/img-auto-parallax) 的深度模型**拆出来离线跑**、并评估**能不能在 RK3566 上跑**的研究仓库。顺带做了一个可以直接玩的东西：**40 张照片的无限画布浏览，左右键滑动，每张照片跟着鼠标做深度视差**。

![无限画布](docs/images/rail-40.jpg)

*右侧是全部 40 张的缩略图栏（点一下就跳过去，当前张高亮）；`T` 键或 `?rail=0` 可以收起。*

![无限画布](docs/images/gallery-slide.gif)

> 左边/右边露出的是相邻照片；滑动过程中每张照片内部按自己的深度图做视差位移（近处动得多、远处动得少，露出的背景用邻域补）。

## 三件事，一次做完

| | 结论 | 证据 |
|---|---|---|
| **模型能不能拆** | 没有保护：权重就是明文 ONNX（DA-V2-S = Apache-2.0，FastDepth = MIT），sha256 与上游 NOTICE 一致。真正要还原的是前后处理 | [docs/REPORT.md](docs/REPORT.md) §1–2 |
| **拆完能不能跑** | 能。本机 ONNX Runtime 直接跑 `q4f16`，输出与官方预计算图 **Pearson 0.9982 / MAE 3.21/255** | [tools/run_depth.mjs](tools/run_depth.mjs) |
| **RK3566 行不行** | 预计算深度 + 板上纯渲染 = **实测 1920×1080 稳 45–53 fps**；DA-V2-S 518×350 ≈ 31 GMAC → 7 s 量级（不行）；FastDepth 只有 **0.598 GMAC → 0.14 s**（约 7 fps，与本项目在用的 MNv3-L 学生同级）；这块板 **没有 NPU 驱动**（无 `/dev/rknpu`，`librknnrt` 还是 2021 年的 1.1.0） | [docs/REPORT.md](docs/REPORT.md) §3–4，[docs/PORT-RK3566.md](docs/PORT-RK3566.md) |

## 跑起来（本地）

```bash
# 1) 起一个静态服务器（浏览器需要 http:// 才能读 manifest 和图片）
python3 -m http.server 8787 --directory gallery

# 2) 打开
open http://127.0.0.1:8787/
```

操作：

- <kbd>←</kbd> <kbd>→</kbd> 滑动（环形，40 张无限循环）——**默认不自动走，只有你按键/点屏幕才换下一张**
- <kbd>空格</kbd> 自动播放 / 暂停（默认关：只有你按 ←/→ 才会换下一张）
- <kbd>D</kbd> 深度视图（看每张图的近景图）
- <kbd>[</kbd> <kbd>]</kbd> 调视差强度
- 鼠标移动 → 视差方向；滚轮 → 翻页
- 触屏/板上：**点屏幕左三分之一 = 上一张，右三分之一 = 下一张**，中间不动；遥控器 ←/→ 也被转发（`MainActivity.dispatchKeyEvent`）
- 右侧缩略图栏：40 张全在上面，点任意一张直接跳过去；<kbd>T</kbd> 收起/展开

![RK3566 上的实际画面](docs/images/board-mlbw.jpg)

*上面这张是 RK3566（1920×1080 / DPR 2，Mali-G52）通过 `android/` 里的 WebView 壳跑同一份代码：`WebGL 2.0 / GLES 3.0`、R16F 帧缓冲、mlbw 学习式平移图（烘成贴图，板上零推理）、3 张卡片同屏，**45–50 fps**。APK 自包含（照片/深度/平移图全在 assets 里），不需要服务器也不需要 `adb reverse`。*

## 三种入口

| 入口 | 跑什么 | 怎么跑 |
|---|---|---|
| **浏览器 demo** | `gallery/index.html` + `gallery/src/*.js`（WebGL2，无框架） | `python3 -m http.server 8787 --directory gallery`，开 <http://127.0.0.1:8787/>；或直接 `npm run serve` |
| **离线工具** | `tools/*.mjs`：批量算深度、生成 manifest、截图/GIF；`tools/bench.c` + `tools/latency_estimate.py` 做板上算力与延迟换算 | `npm i && npm run depth && npm run manifest`（`npm test` 跑布局不变量） |
| **板端** | `android/`（WebView 壳 + 全量 assets，`./android/build.sh` 出 23 MB 自包含 APK）+ `docs/PORT-RK3566.md`（GLES 移植手册） | `adb install -r android/build/parallax-viewer.apk && adb shell am start -n com.wchange.parallax/.MainActivity`（无需服务器） |

`src/` 是上游 v0.3.2 的源码快照（只读、不参与构建，见 [src/NOTICE.md](src/NOTICE.md)），给报告和移植手册做可追溯引用。

## 整体结构

```
models/                 从上游取的原始 ONNX（未修改）
gallery/                ← 无限画布 demo（原生 WebGL2，无框架、无 CDN）
  photos/  depths/      40 张照片 + 本项目生成的 40 张深度图
  index.html src/       app.js / shaders.js / webgl.js / style.css
tools/
  run_depth.mjs         单张：图片 → 深度图 PNG（等价官方 build CLI 的深度段）
  batch_depth.mjs       批量：40 张 → gallery/depths/
  build_manifest.mjs    生成 gallery/manifest.json（尺寸/顺序）
  fetch_photos.sh       重新抓 40 张照片
  bench.c               RK3566 板上 NEON 微基准（fp32 GEMM / int8 sdot / 带宽）
  latency_estimate.py   用板上实测吞吐换算各模型延迟
  flopcount*.py         ONNX 参数量 / MAC 统计
  onnx_conv_stats.py    按 group 属性统计 Conv MAC（不依赖 onnx 包）
  verify_layout.mjs     布局不变量测试（回绕、竖图、单图清单、整圈无漂移）
  shot.mjs / make_gif.mjs  Playwright 截图与 GIF（用系统 Chrome，不下载浏览器）
android/                RK3566 WebView 壳（aapt2 + d8 + apksigner，无 Gradle）
docs/
  REPORT.md             拆解 + RK3566 可行性评估（完整数据）
  PORT-RK3566.md        移植手册：GLES 3.2 compute、ncnn/rknn、预算表、踩坑
  data/                 板上原始探测与微基准输出
  images/               截图与 GIF
```

视差用的是 `mlbw_dfix_a_192x108` 烘出来的两层位移贴图（`?warp=march` 可回到原来的 ray-march；A/B 见 [REPORT §12](docs/REPORT.md)）。

切换深度来源（同一批照片，三套预计算图）：`?depth=zip`（ZipDepth 448×256）、`?depth=zip-unfold`（512×288）、默认 DA-V2-S 518。见 [docs/REPORT.md](docs/REPORT.md) §11 的 A/B 结论——**观感差别很小，深度不是瓶颈**。

## 重新生成整条链

```bash
npm i onnxruntime-node pngjs jpeg-js          # 深度推理用
./tools/fetch_photos.sh                       # 40 张照片 → gallery/photos/
node tools/batch_depth.mjs 518 256             # → gallery/depths/（DA-V2-S，40 张约 10 秒）
node tools/batch_depth.mjs --model zip         # → gallery/depths-zip/（ZipDepth 448×256，需先导出 ONNX，见 REPORT §11）
node tools/bake_shifts.mjs                     # → gallery/shifts/（mlbw 两层位移贴图，3.5 秒）
node tools/build_manifest.mjs                  # → gallery/manifest.json
```

## RK3566 实测（rk3566_berlin_sy，Android 11，4×A55@1.8 GHz）

| 项目 | 1 线程 | 2 线程 | 4 线程 |
|---|---|---|---|
| fp32 GEMM（结果已对拍） | 1.7–2.4 GFLOPS | 2.5–4.1 | 3.9–6.8 |
| int8 sdot GEMM | 8.8 GMAC/s | — | — |
| memcpy | 5.5–6.0 GB/s | — | — |

换算基准：ncnn 小 conv 网在这块板上 ≈ **4.3 GMAC/s 单线程**（本项目 MNv3-L 384×384 / 150 ms 实测反推）。

| 模型 | GMAC | 1T | 4T | int8 |
|---|---|---|---|---|
| FastDepth 320×256 | 0.598 | 0.14 s | 0.09 s | 0.07 s |
| DA-V2-S 224×154 | 4.57 | 1.06 s | 0.65 s | 0.23 s |
| DA-V2-S 518×350 | 31.1 | 7.2 s | 4.4 s | 3.5 s |

所以要在这块板上实时，只能走"深度离线算、板上只做 warp（本仓库 demo 的做法）"，或者换 0.1–0.2 GMAC 的小模型（30–50 ms）。详见 [docs/PORT-RK3566.md](docs/PORT-RK3566.md)。

## Demo 是怎么实现上游那套算法的

`gallery/src/shaders.js` 是上游 WebGPU compute shader 的 GLSL ES 3.00 逐行移植（`#version 300 es`，和 Android 的 GLES 3.x 同方言）：

1. **JBU 上采样**：8bit 深度 → 显示分辨率，权重 = 空间高斯 × 颜色差高斯（radius 2、σspace 1、σrange 0.08）
2. **闭运算**：先膨胀后腐蚀（圆盘窗口），吃掉深度模型在细边上的毛刺
3. **边缘吸附**：十字 ±4 窗口内深度落差 > 0.15 判为遮挡边，像素吸附到局部极值，近侧再"长" 1–4 px
4. **warp**：沿位移方向分层步进（steps ≤ 28），近处先命中、遮住后面；命中处深度跳变 > 0.08 判为原本被遮住的洞，用背景方向 9×3 采样补上

和上游的差别只有两处：**存储模型**（storage buffer → 单通道纹理）和**准备分辨率**（按卡片实际显示像素准备，1 texel = 1 device pixel，避免缩小采样产生的横向毛刺）。

## 许可

- 本仓库代码：[MIT](LICENSE)
- 权重：Depth Anything V2 Small **Apache-2.0**、FastDepth **MIT**（原样取自上游）
- 照片：**Unsplash License**，逐张署名见 [CREDITS.md](CREDITS.md)
- shader 数学来自 [antfu/img-auto-parallax](https://github.com/antfu/img-auto-parallax)（MIT）
