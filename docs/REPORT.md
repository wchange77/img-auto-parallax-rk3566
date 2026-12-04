# img-auto-parallax 拆解 + RK3566 可行性评估

- 日期：2026-12-03
- 目标仓库：https://github.com/antfu/img-auto-parallax （v0.3.2）
- 板卡：`rk3566_berlin_sy`（Android 11 / SDK 30，4×Cortex-A55，3.9 GB RAM，adbd serial `PBC0225B14000091`）
- 本机：macOS arm64（只做本地复现与图分析）
- 交付物：本文 + [PORT-RK3566.md](PORT-RK3566.md)（移植手册）+ `tools/`（可复现脚本）+ `docs/data/board-probe.txt`、`docs/data/bench-board.txt`（板上原始输出）

---

## 0. 结论先行

| 问题 | 结论 |
|---|---|
| 有没有"保护"要破 | 没有。两个深度权重是**明文 ONNX**，直接打包在仓库/npm 包里；Depth-Anything-V2-Small = Apache-2.0，FastDepth = MIT（见仓库 `models/NOTICE.md`）。所谓"破解"= 把浏览器 + WebGPU 那层壳剥掉，还原前后处理，让权重能在任意 runtime 里跑 |
| 破解/还原是否成功 | 成功。本机 ONNX Runtime CPU 直接吃 `depth-anything-v2-small-q4f16.onnx`，自写预处理/归一化，输出与官方预计算图 `tokyo-street.depth.png` **Pearson 0.9982 / MAE 3.21/255**；权重 sha256 与官方 NOTICE 完全一致 |
| RK3566 能否"跑起来" | **能跑，但要分清跑哪一段**：<br>① 预计算深度图 + 板上只做 warp 渲染 → 完全可行，**实测 1920×1080 稳 50–53 fps**（见 §9.5）<br>② 板上实时逐帧跑这两个模型 → DA-V2-S 518×350 ≈ 31 GMAC（单线程 7 s 量级，不行）；**FastDepth 320×256 只有 0.598 GMAC（单线程 ≈0.14 s，约 7 fps）**，和本项目在用的 MNv3-L 学生同级<br>③ 要 30 fps 实时，得 0.1–0.2 GMAC 级别的模型（30–50 ms） |
| NPU 能不能帮忙 | 这块板的固件**没有 NPU 驱动**：设备树里有 `npu@fde40000`，但没有 `/dev/rknpu`、没有 npu devfreq，随包 `librknnrt.so` 是 **1.1.0 (2021-08-19)** 的老 RKNPU1 版本，对不上 RK3566 的 RKNPU2。要用得换固件/内核 + 新 runtime，不是应用层能解决的 |

一句话：**模型能拆、能跑、能复现；在这块 3566 上正确用法是"深度离线算、视差实时渲"，实时深度学习得换 0.1 GMAC 级别的小模型。**

---

## 1. 拆解对象：这个"模型"到底是什么

仓库本身是个 Web Component（`<img-auto-parallax>`），技术栈 = ONNX Runtime Web（wasm/webgpu）+ 自研 WebGPU 管线（`vgpu`）。深度模型有两个，都在 `packages/img-auto-parallax/models/` 里：

| | Depth Anything V2 Small | FastDepth |
|---|---|---|
| 文件 | `depth-anything-v2-small-q4f16.onnx` | `fastdepth-320x256.onnx` |
| 大小 | 19.1 MB（q4f16，4bit 权重 + fp16 计算） | 5.42 MB（fp32） |
| sha256（实测=官方 NOTICE） | `eca72971…4a73f9bf1e` | `dfc532a0…ec8dc23c9` |
| 输入名 / 形状 | `pixel_values` `[1,3,H,W]`，H、W 必须是 **14 的倍数**（ViT patch 14），长边默认 **518**，跟随图片宽高比 | `input.1` `[1,3,256,320]` 固定 |
| 归一化 | ImageNet：mean `[0.485,0.456,0.406]`、std `[0.229,0.224,0.225]` | 直接 `/255` |
| 输出名 / 形状 | `predicted_depth` `[1,H,W]` **与输入同分辨率**（导出图内部已做上采样） | `424` `[1,1,256,320]`，米制 |
| 输出语义 | 相对逆深度，值大 = 近 | 米，`near 0.6 m / far 8 m` 对数映射 |
| 参数量 | ≈24.8 M（q4 量化后落盘 19 MB） | **1.35 M**（实测 onnx 统计） |
| 计算量 | **31.1 GMAC @518×350**（ViT-S/14，n=926 token，12 层，d=384，MLP 1536） | **0.598 GMAC @320×256**（38 个 Conv，其中 **18 个分组/深度可分离**，须按每组通道数计；旧表 9.89 GMAC 是乘了总通道数，见 §10 勘误） |
| 许可 | Apache-2.0（Base/Large 是 CC-BY-NC，未打包） | MIT |
| 额外要求 | 浏览器里需要 WebGPU `shader-f16`，否则回落到 HF 上 27 MB 的 q4 版本 | 无 |

权重来源链条很清楚（`models/NOTICE.md`）：
`depth-anything/Depth-Anything-V2-Small`（原始权重）→ `onnx-community/depth-anything-v2-small`（q4f16 ONNX 导出）。
所以**没有任何许可校验、没有加密、没有服务端接口**——连"破"这个动作都不需要，需要的是**还原算法**。

### 1.1 真正需要还原的部分：前后处理

`src/models.ts`、`src/preprocess.ts`、`src/depth-processor.ts`、`src/depth-map.ts`、`src/shaders/*.wgsl` 合起来定义了完整链路：

1. **取模型输入尺寸**：长边缩放到 `resolution`（默认 518），宽高各自对齐到 `multiple`(=14) 的倍数；FastDepth 固定 320×256（[preprocess.ts:16](src/preprocess.ts#L16)）。
2. **颜色上限**：显示用彩色图最长边 2048（`MAX_COLOUR_SIDE`，[preprocess.ts:10](src/preprocess.ts#L10)）。
3. **转 NCHW float32** + ImageNet 归一化（DA）/ 0–1（FastDepth）（[preprocess.ts:36](src/preprocess.ts#L36)）。
4. **跑 ONNX**，拿 `predicted_depth`。
5. **范围归一化**：
   - 相对模型：全图 min/max → `(v-lo)/(hi-lo)`，NaN 置 0（[depth-map.ts:7](src/depth-map.ts#L7)、[normalize-depth.wgsl](src/shaders/normalize-depth.wgsl)）
   - 米制模型：`1 - log(clamp(d)/near)/log(far/near)`（near 0.6、far 8）
6. **量化成 8bit 灰度 PNG**：默认 128 级，`近 = 亮`（[depth-map.ts:91](src/depth-map.ts#L91)）。这就是仓库里所有 `*.depth.png` 的格式，也是 `src-depth` 属性吃的格式。
7. **GPU 侧细化**（实时路径，`src-depth` 预计算路径同样生效）：
   - 颜色引导联合双边上采样（JBU，radius 2、σspace 1.0、σrange 0.08）把低分辨率深度对齐到彩色图分辨率，边缘跟着照片走（[depth-map.ts:117](src/depth-map.ts#L117)、`shaders/upsample-depth.wgsl`）
   - 形态学**闭运算**（先膨胀后腐蚀，radius = `max(1, 长边/512)`）+ **边缘吸附锐化**（grow = `min(4, max(1, 长边/768))`）（[depth-processor.ts:144](src/depth-processor.ts#L144)、`shaders/close-depth.wgsl`、`shaders/sharpen-depth.wgsl`）
   - 上传成 `r16float` 纹理，交给 `parallax.wgsl` 做**两层**平移 + `fill-background.wgsl` 补洞

这段算法比权重更值钱：换任何深度模型，只要按 5–7 步对齐，产物就能直接喂这套渲染管线。我们在 [PORT-RK3566.md](PORT-RK3566.md) 里给了 GLSL ES 移植要点。

---

## 2. 复现（怎么"跑起来"的）

脚本：`tools/run_depth.mjs`（Node + `onnxruntime-node`，完全脱离浏览器）。

```bash
node tools/run_depth.mjs --image samples/tokyo-street.jpg --out out/tokyo-street.depth.png
# {"input":"518x350","inputName":"pixel_values","outputName":"predicted_depth",
#  "outputDims":[1,350,518],"loadMs":165.3,"runMs":158.5,
#  "rawRange":[0,4.1992],"out":"out/tokyo-street.depth.png"}

# FastDepth（固定尺寸 + 米制映射）
node tools/run_depth.mjs --model models/fastdepth-320x256.onnx --image samples/tokyo-street.jpg \
  --out out/tokyo-street.fastdepth.png --fixed 320x256 --norm unit --metric 0.6,8
# {"input":"320x256","outputDims":[1,1,256,320],"loadMs":24.2,"runMs":6.7,"rawRange":[0,14.9672]}
```

对齐验证（与仓库自带的预计算图逐像素比）：

```
mine (350, 518)  ref (350, 518)
pearson 0.9982   MAE 3.21/255   max 115   （差异全部落在极少数深度边缘上）
```

即：**预处理、归一化、量化级别、输出尺寸全部还原正确**，剩 0.2% 噪声来自浏览器 canvas 与我的双线性缩放插值差异 + 128 级量化。

权重完整性：

```
eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e  depth-anything-v2-small-q4f16.onnx
dfc532a08f0ee34283d890d845e3824973f17240ad1d7eb617d9959ec8dc23c9  fastdepth-320x256.onnx
```

与 `models/NOTICE.md` 里的 sha256 一致 → 拿到的就是官方权重，没被改过。

本机 CPU 参考（不作为板上依据，只看随分辨率的变化趋势）：

| 输入 | token n | runMs |
|---|---|---|
| 224×154 | 177 | 31.4 |
| 322×210 | 346 | 55.0 |
| 518×350 | 926 | 139–158 |

耗时基本随 token 数线性（attention 的 n² 项在 518 以下还没占主导），这对估算板上性能很有用。

---

## 3. RK3566 板上实测

### 3.1 硬件/系统事实（`docs/data/board-probe.txt` 原文）

```
Linux localhost 4.19.232-ab48 aarch64        # Android 11 / SDK 30，无 root（su 不存在，adb shell 可 push+执行）
Features: ... asimddp (int8 dot product)     # 有 dotprod，int8 内核可用
4 核  Cortex-A55 @1.8 GHz（scaling_max_freq=1800000）
MemTotal 3.98 GB（MemAvailable 2.7 GB）
GPU: Mali-G52（/dev/dri/card0 + renderD128 都在）
thermal: soc-thermal，空载 40–41 °C
compatible: rockchip,rk3566-rk817-tablet
```

### 3.2 NPU：硅在、驱动不在

```
/proc/device-tree: npu@fde40000, bus-npu, npu-opp-table   ← 设备树有节点
ls /dev/rknpu*  → No such file or directory               ← 没有字符设备
/sys/class/devfreq 里没有 npu                             ← 没有调频节点
/vendor/lib64/librknnrt.so → "librknnrt version: 1.1.0 (8a9d6f66@2021-08-19)"
```

结论：厂商固件没带 RKNPU2 驱动（`librknnrt 1.1.0` 是 RKNPU1 时代库，RK3566 不认），所以本项目在 `rk3566-2d3d` 里记的"3566 无 NPU"是对的，而且这次找到了原因。要用 NPU 得：换带 `rknpu.ko` 的内核 + `librknnrt ≥ 1.4`，属于刷机范畴。

### 3.3 CPU 微基准（自己写的 NEON 内核，adb push 跑，`docs/data/bench-board.txt`）

| 项目 | 1 线程 | 2 线程 | 4 线程 |
|---|---|---|---|
| fp32 GEMM 256³（结果已对拍） | **1.7–2.4 GFLOPS** | 2.5–4.1 | **3.9–6.8** |
| fp32 GEMM 512³（无分块，暴露带宽墙） | 0.42 | 0.81 | 1.51 |
| int8 sdot GEMM（dotprod） | **8.8 GMAC/s（17.6 GOPS）** | — | — |
| memcpy 带宽 | **5.5–6.0 GB/s** | — | — |

读法：
- A55 的 fp32 峰值理论值 ≈ 4×16 FLOP/cycle×1.8 GHz ≈ 115 GFLOPS，实测 3.9–6.8 GFLOPS ≈ 5%，**说明这块板的瓶颈是带宽/缓存而不是 FMA**（512³ 掉到 1.5 GFLOPS 就是证据：无 K 分块时每个输出要重复读 2 KB 行）。
- int8 dotprod 单线程 8.8 GMAC/s（已用标量参考校验结果），约为 fp32 GEMM 的 4–7 倍——量化仍是杠杆，但远没有旧内核"27–32 GMAC/s"那么夸张（那个内核把 4 个部分和当成了 4 个输出列）。
- 5.5–6.0 GB/s 的拷贝带宽仍然不高；512³ 掉速说明**分块（K 方向 + 打包）比指令选择更重要**，ncnn 那类直算 + 分块缓存的内核是必需的。

### 3.4 与本项目已有实测对齐（重要校准）

`rk-2d3d-research/reference.md` 在这块板上量过：**ncnn 深度学生 MNv3-Large、384×384 = 单线程 ~150 ms**（≈0.645 GMAC → **4.3 GMAC/s**）。
这和微基准的 3.9–6.8 GFLOPS（1.9–3.4 GMAC/s fp32）同量级（ncnn 用 fp16 存储再快一点），互相印证。所以下面一律用 **4.3 GMAC/s（1 线程）/ 7 GMAC/s（4 线程，乐观）/ 8.8 GMAC/s（int8，实测 sdot）** 做换算。

同页记录还说明：这块板上 深度/平移图多线程、GPU(ncnn Vulkan)、int8 都试过**没有收益**（层碎 + 带宽受限），所以 4 线程那一列只能当上限看。

---

## 4. 可行性评估

`tools/latency_estimate.py` 可直接复算（MAC：FastDepth 取自 ONNX 图统计；DA-V2 用 ViT-S/14 解析式，因为导出图的 transformer 部分是动态 shape，shape inference 数不出来）。

| 模型 / 输入 | GMAC | 1T fp16 (4.3) | 4T 乐观 (7.0) | int8 折后 (20) |
|---|---|---|---|---|
| **FastDepth 320×256** | 0.598 | **0.14 s** | 0.09 s | 0.07 s |
| DA-V2-S 140×140 (n=101) | 2.53 | 0.59 s | 0.36 s | 0.13 s |
| DA-V2-S 224×154 (n=177) | 4.57 | **1.06 s** | 0.65 s | 0.23 s |
| DA-V2-S 322×210 (n=346) | 9.54 | 2.2 s | 1.4 s | 0.48 s |
| DA-V2-S 518×350 (n=926, 默认) | **31.1** | **7.2 s** | 4.4 s | 3.5 s |
| DA-V2-S 448×448 (n=1025) | 35.5 | 8.2 s | 5.1 s | 1.8 s |
| 参考：本项目 MNv3-L 384（已在用） | 0.65 | **0.15 s（实测）** | 0.09 s | 0.03 s |

判定：

- **实时（≥15 fps，≤66 ms/帧）**：两个内置模型都差 1–2 个数量级；能进这个门槛的是 **≤0.2 GMAC** 的模型（例如 160×96–224×128 输入的 MobileNetV3 小深度学生）。
- **交互（≤300 ms）**：DA-V2 只有在 ~140×140 + int8 + 4 线程才勉强摸到；FastDepth 在 int8 下 ~0.5 s，也不够。
- **一次性/静态图（秒级可接受）**：**完全可行**。DA-V2 518 长边 ≈ 7 s/张，FastDepth ≈ 0.14 s/张，后台任务 + 缓存（仓库自带 `--force`/cache 机制）就够用。
- **渲染侧（真正每帧都要跑的）**：2 层平移 + JBU 上采样 + 闭运算/锐化，1080p 在 Mali-G52（GLES 3.2，支持 compute shader）上是几十毫秒以内的事；本项目已经在这块板上把同类管线跑到实时了。

---

## 5. 三条落地路线

### 路线 A（推荐）：深度离线算，板上只渲染

仓库早就为这条路准备好了：`<img-auto-parallax src="a.jpg" src-depth="a.depth.png">`，以及 CLI 预计算器。

```bash
# 在开发机/服务器上批量生成（Node，CPU 即可；DA-V2 518≈0.14 s/张 on M 系列，x86 同量级）
npx img-auto-parallax-build precompute "photos/**/*.{jpg,png}" \
  --model depth-anything --resolution 518 --levels 128
# 产物：photos/x.depth.png（模型输出尺寸、8bit、近=亮、128 级）
```

板上：只需实现 ① 读 8bit 灰度图 → ② 颜色引导 JBU 上采样到显示分辨率 → ③ 闭运算+边缘吸附 → ④ 2 层 warp（GLSL ES）。**模型完全不上板**，帧率只受 GPU 限制。这条路连"破解"都不需要——预计算图是仓库自带的公开格式。

### 路线 B（要板上实时深度）：换小模型，别硬刚 DA-V2

- 直接复用本项目已跑通的蒸馏深度学生（MNv3 骨干）：384×384 = 0.645 GMAC / 150 ms（≈6.6 fps）；若换成 224×128 输入、砍通道，可到 0.1–0.13 GMAC → **30–45 ms（22–33 fps）**，深度精度掉一些，但这个项目的结论本来就是"边缘质量靠平移图补洞，不靠深度精度"。
- 训练/蒸馏脚本与对照方法按 `rk-2d3d-research` skill：先在板上测候选骨干速度（随机权重导出 → ncnn），再上训练。
- 深度图不要求每帧更新：本项目实测 2.6 Hz 的深度更新也够用（配合平移量逐帧插值），所以 **0.1 GMAC / 200 ms 一次** 也能接受，把省下来的算力给平移图网络。

### 路线 C（NPU）：先解决"有没有驱动"，再谈模型

现状：无 `/dev/rknpu` + `librknnrt 1.1.0` → **不可用**。真要走：
1. 固件侧：内核带 RKNPU2 驱动、`librknnrt ≥ 1.4.x`（RK3566 是 0.8 TOPS INT8）。
2. 模型侧：`q4f16` 里的 `MatMulNBits` RKNN 不认，必须用 fp32 导出（HF `onnx/model.onnx`，~99 MB）→ 固定输入尺寸（不能保留 14 倍数动态 shape）→ `rknn-toolkit2` 量化。ViT 量化掉点明显，且 attention 的 MatMul/Softmax 在 RKNPU2 上效率差；FastDepth（纯 Conv）才是 NPU 的菜。
3. 即便打通：0.8 TOPS 理论下 FastDepth 0.598 GMAC ≈ 1.5 ms、DA-V2 31 GMAC ≈ 78 ms——纸面看 FastDepth 极快，实际按 20–30% 利用率仍是 5–20 ms（FastDepth）/ 260–390 ms（DA-V2）。
> 结论：**这条路的性价比低于路线 B**，除非固件本来就带驱动。

---

## 6. 移植 checklist（细节见 PORT-RK3566.md）

1. 固定 shape：DA 的 14 倍数动态尺寸必须收敛成 1–2 个固定分辨率（板上 pipeline 不欢迎动态重分配）。
2. WGSL → GLSL ES 3.20：`reduce-range`/`normalize-depth`/`upsample`/`close`/`sharpen` 逐个从 compute 移植；storage buffer 换 texture + image load/store。
3. `r16float` 在 Android 上要 `GL_EXT_color_buffer_half_float`；或直接 `GL_R16F` 纹理 + `texture()`。
4. 1080p 的 JBU 是 5×5 窗口 × 双线性 4 采样，别在 fragment 里做全屏多遍；用 compute 一遍出图更省。
5. 输入颜色：Android 侧拿 NV12（摄像头/解码器），要么先转 RGBA 再进 GL，要么写 YUV→RGB 的采样函数省一次拷贝。
6. 内存：DA-V2 fp32 展开后权重 ~100 MB、峰值 activations 200–400 MB（518 输入）；4 GB 板可用 2.7 GB，能塞但别常驻多份。
7. 缓存策略：深度图按图片 hash + 参数（分辨率/级数/模型）做 key，和仓库 `build` 的 cache 思路一致。

---

## 7. 复现步骤

```bash
# 0) 依赖
npm i onnxruntime-node pngjs jpeg-js            # 已装在本目录 node_modules

# 1) 取权重（明文，直接 raw 下载即可）
curl -L -O https://raw.githubusercontent.com/antfu/img-auto-parallax/main/packages/img-auto-parallax/models/depth-anything-v2-small-q4f16.onnx
curl -L -O https://raw.githubusercontent.com/antfu/img-auto-parallax/main/packages/img-auto-parallax/models/fastdepth-320x256.onnx

# 2) 本地复现深度图
node tools/run_depth.mjs --image samples/tokyo-street.jpg --out out/x.depth.png

# 3) 与官方图对比
python3 - <<'EOF'
from PIL import Image; import numpy as np
a=np.asarray(Image.open('out/x.depth.png').convert('L'),float); b=np.asarray(Image.open('samples/tokyo-street.depth.png').convert('L'),float)
print(np.corrcoef(a.ravel(),b.ravel())[0,1])
EOF

# 4) 板上算力实测
NDK=~/Library/Android/sdk/ndk/28.2.13676358/toolchains/llvm/prebuilt/darwin-x86_64/bin
$NDK/aarch64-linux-android30-clang -O3 -march=armv8.2-a+dotprod -pthread -o out/bench tools/bench.c
adb -s PBC0225B14000091 push out/bench /data/local/tmp/bench
adb -s PBC0225B14000091 shell 'chmod 755 /data/local/tmp/bench; /data/local/tmp/bench 256 5'

# 5) 延迟估算
python3 tools/latency_estimate.py
```

## 8. 未验证项（别当结论用）

- 板上没有真正的 ncnn/ONNX 推理实测（本机没有现成 aarch64 Android 的 ncnn 预编译库，仓库克隆在这台机器的网络下太慢，没等）。表中"1T/4T/int8"列是 **微基准 + 已有 150 ms 实测** 换算，误差按 ±2× 看。
- DA-V2 的 DPT head MAC 用 ORT profile 估的 12%（CPU 时间占比），不是图统计值（导出图动态 shape 数不出来）。
- JBU/闭运算/锐化在 Mali-G52 上的实际耗时没量；按同类管线在 1080p 的常识估计 <30 ms，需要真机验证。
- NPU 路线没做转换实验（驱动都没有，转了也没法跑）。


---

## 9. 落地执行：无限画布 demo（路线 A 已跑通）

评估之后按路线 A 做了实物：[`gallery/`](../gallery) —— 40 张照片、左右键环形滑动的视差画布。

![无限画布](images/gallery-slide.gif)

### 9.1 做了什么

| 步骤 | 实现 | 结果 |
|---|---|---|
| 取 40 张照片 | 上游示例集 24 张 + Lorem Picsum 16 张（都是 Unsplash 授权），统一长边 1600 | `gallery/photos/` 19 MB |
| 批量生成深度图 | `tools/batch_depth.mjs`：DA-V2-S q4f16，518 长边，256 级量化 | 40 张 **9.6 s**（0.24 s/张），`gallery/depths/` 1.6 MB |
| 渲染管线 | 上游 5 个 WebGPU shader 逐行移植成 GLSL ES 3.00（JBU → 闭运算 → 边缘吸附 → warp + 补洞） | `gallery/src/shaders.js` |
| 交互 | 浮点相机 + 环形索引（无限）、指数缓动、指针视差、键盘/滚轮 | `gallery/src/app.js` |

### 9.2 实测（M 系列 / Chrome，1600×1000）

- 准备一张（4 个全屏 pass，1080×720）：**3–6 ms**，只做一次，之后缓存在显存（LRU 12 张，≈4.7 MB/张）。
- 每帧 3 张可见卡片的 warp：**稳 60 fps**（steps ≤ 28）。
- 全屏扫描 40 张：任意方向滑动不卡，切换瞬间只做一次资料加载（≈30 ms）。

### 9.3 调参结论（都是量出来的，不是拍的）

| 参数 | 取值 | 依据 |
|---|---|---|
| `strength`（位移/片高） | **3%** | 5.5% 时中景会出现明显的折皱与拉伸；2% 又太平 |
| `focus`（不动的深度） | **0.35** | 0.55 时折皱线穿过画面中部（草地），0.2–0.35 时只留前景反向动 |
| `jump`（遮挡洞阈值） | **0.08** | 0.12 时鹰翅/人像边缘会被"拖着走"（smear），0.08 触发补洞更干净 |
| 近景图精度 | **256 级** | 128 级时 8bit 量化噪声经 warp 放大成横向细纹 |
| 准备分辨率 | **= 卡片显示像素** | 按 1240 准备再缩小会因无 mipmap 缩小采样产生横条纹；1:1 后干净 |

![深度视图](images/gallery-depth.jpg)

### 9.4 对 RK3566 的意义

这套 demo 就是板上要走的形态：**深度离线算、板上只跑 4 个准备 pass + 1 个 warp pass**。

- M 系列上"准备 3–6 ms + warp 28 步稳 60 fps"；按 [PORT-RK3566.md](PORT-RK3566.md) 的预算表，Mali-G52 把 warp 步数降到 12–16、或内部半分辨率渲染，1080p 落在 **20–35 ms（30–50 fps）**。
- 40 张深度图在板上自己算也只要 **40 × 7 s ≈ 5 分钟**（一次性），再进缓存后就只剩渲染。
- 如果要板上实时算深度，仍按路线 B 换 0.1–0.2 GMAC 小模型；这条路本文没做实验，别当成结论。


---

## 9.5 板上真实渲染实测（issues #7）

这台板（`rk3566_berlin_sy`，Android 11，Mali-G52，1920×1080 / DPR 2）上跑同一份 WebGL2 代码：

- 载体：`android/` 里的 12 KB WebView 壳（`adb reverse tcp:8787 tcp:8787` + 指向 `127.0.0.1:8787/gallery/`），页面与浏览器版完全一致；
- 渲染路径：`WebGL 2.0 (OpenGL ES 3.0 Chromium)`，近景图 **R16F** 帧缓冲可用（`EXT_color_buffer_float`）；画布 1920×1080、dpr 2；
- 负载：3 张可见卡片同屏，warp `MAX_STEPS = 28`，自动播放持续翻页，GPU 同时做 JBU/闭运算准备；
- **结果：HUD 稳定 50–53 fps**（`?bench=18` 的 p50/p95 采样见 `docs/data/`），比移植手册里 20–35 ms/帧的估算更乐观 —— 说明 Mali-G52 扛这套管线没问题，板上预算主要该花在 FPS 与发热的取舍上，而不是"能不能跑"。

![RK3566 上的实际画面](images/board-rk3566.jpg)

同一次会话里还观察到：**画廊开着（50 fps）时 CPU 侧 fp32 GEMM 从 2.4 GFLOPS 掉到 0.5 GFLOPS**（约 1/5），所以本文所有 CPU 微基准都在 `am force-stop` 之后测，并记录 governor（interactive）与 SoC 温度（49 °C）。

## 10 勘误（issues #10 / #11 复核后修正）

| 项 | 旧值 | 现值 | 原因 |
|---|---|---|---|
| FastDepth 320×256 计算量 | 9.89 GMAC | **0.598 GMAC** | 逐算子统计把**分组卷积**乘成了总输入通道数；38 个 Conv 里 18 个是分组/深度可分离，应按每组通道（权重 `dims[1]`）计。#10 的复算一致：`598,193,280 MAC` |
| int8 sdot 吞吐 | 27–32 GMAC/s | **8.8 GMAC/s** | 旧内核把 `vdotq_s32` 的 4 个**部分和**直接当成 4 个输出列写入，只做了 1/4 的乘加却按全量计时。#11 |
| fp32 GEMM | 1.65–1.86 / 4.17–4.64 GFLOPS | **1.7–2.4 / 3.9–6.8 GFLOPS**（结果已与标量参考对拍） | 旧内核读 4 个 float 只用 lane 0，末行越界；FP32 输出从未被读取，编译器可做死代码消除 |
| memcpy 带宽 | 1.8–1.9 GB/s | **5.5–6.0 GB/s** | 旧的拷贝循环目标从未被读，可能被消除 |

两处修正带来的判断变化：

1. **FastDepth 从"跑不动"变成"能跑"**：0.598 GMAC → 单线程约 0.14 s（≈7 fps），与项目里在用的 MNv3-L 深度学生同级。它的差距在精度（室内 NYU 训练、分辨率 320×256），不在速度。
2. **int8 的杠杆变小**：8.8 GMAC/s 只是 fp32 GEMM 的 4–7 倍，不是 15 倍；再叠加 ncnn int8 在这块板上实测无收益的经验，量化不该被当成主要指望。

统计脚本现在是 `tools/onnx_conv_stats.py`（不依赖 onnx 包，直接读 protobuf，按 `group` 属性计），微基准 `tools/bench.c` 里每个内核都先和标量参考对拍再计时。


---

## 11. 用舰桥那套 ZipDepth 换深度模型：实测结论（2026-12-03）

### 11.1 拿到了什么

- 上游 [fabiotosi92/ZipDepth](https://github.com/fabiotosi92/ZipDepth)（ECCV 2026，MIT，6.1 M 参数，从 **Depth Anything V2 Large** 蒸馏），官方 checkpoint 两个：`zipdepth_base.pth`（convex/unfold 上采样，画质档）与 `zipdepth_base_npu.pth`（unfold-free，板上档）。
- 用官方 `scripts/export.py` 在 ubuntu 上导出 ONNX（torch 2.11 + onnxscript），两个规格：
  - `zipdepth_448x256.onnx`（npu 权重，SDK 的 balanced 档）
  - `zipdepth_unfold_512x288.onnx`（base 权重，SDK 的 best 档）
  - 导出时权重被写成外部数据（`.onnx.data`），`convert_model_from_external_data()` 合并成单文件后拷回本机。
- 预处理：**只除 255**（`unit`），输入名 `image`，输出名 `depth`，固定 448×256 / 512×288（H×W 必须 32 的倍数）。
- 40 张照片各出一套：`gallery/depths-zip/`、`gallery/depths-zip-unfold/`（各 40 张，3.7 s / 4.0 s 出完，本机 CPU）。

### 11.2 画质对比（同一批照片）

![深度图 A/B](images/depth-ab.jpg)

*左＝原图，中＝DA-V2-S @518，右＝ZipDepth npu @448×256*

| 指标（与 DA-V2-S 的相关系数） | ZipDepth npu 448×256 | ZipDepth unfold 512×288 |
|---|---|---|
| bench | 0.910 | 0.908 |
| tokyo-street | 0.912 | 0.849 |
| chair-window | 0.826 | 0.882 |
| sheep | 0.990 | 0.992 |

相关系数不低，但**看细节差得很明显**：建筑立面的窗格、椅子的靠背轮廓、树枝，DA-V2-S 是清楚的台阶，ZipDepth 是糊成一片的团块（448×256 只有 11.5 万像素，且 6.1 M 参数要压过 V2-Large 的信息）。unfold 档比 npu 档略好，但都在同一个档位。

### 11.3 放进 warp 里看（同图同指针同强度）

![warp A/B](images/warp-ab.png)

*上＝DA-V2-S，中＝ZipDepth 448×256，下＝ZipDepth 512×288*

**几乎看不出区别。** 这次对比刚好印证了 `rk-2d3d-research` 里那条根因结论：**最终观感由"视差大小 + 露出区补洞"决定，深度图只是提供层次**。深度更准（DA-V2-S）在交界处反而更容易撕开（边缘更硬，补洞要更准），深度更糊（ZipDepth）则容易"融化"。

### 11.4 结论

1. **离线预计算这条路不换**：造 40 张图时 DA-V2-S @518 更好，而且它只要 0.14–0.24 s/张（本机），没有任何理由用更差的图。
2. **ZipDepth 的价值是速度**：SDK 里 448×256 ≈6.5 Hz、320×192 ≈10 Hz、512×288 ≈5 Hz，DA-V2-S 在这块板上要 7 s。它只该出现在**板上实时**那条路径上（`docs/PORT-RK3566.md` 路线 B）。
3. **要"效果更好"，该动的是补洞，不是深度**：把 `mlbw_dfix_a_192x108` 这类**学习式平移图**接进来替换现在启发式的 ray-march + 邻域平均补洞 —— **已完成，见 §12**。它的契约：
   - 输入 `x [1,3,108,192]`（图片，缩到 192×108），输出 `delta [1,4,108,192]`；
   - 4 通道 = **2 层平移 + 2 层权重 logits**（`rk2d3d_pipe.cpp` 里 `layers = 2` 的注释："输出 2 层平移 + 2 层权重 logits"）；
   - 应用侧：平移量按 `max_ratio`（3566 横屏 dfix = 3.8%）与斜率限制（0.20）缩放，权重做 softmax 后两层合成；
   - 模型只有 1.2 MB（ONNX），在浏览器里用 onnxruntime-web 跑 192×108 完全够快，可以真正做到"每帧学出来的位移 + 补洞"。
   这份 ONNX 就在 ubuntu 的 `/home/data_0/chimeta-rknn-2dto3d/训练与蒸馏/mlbw_dfix/final/`（同名 `.ncnn.param/.bin` 也在）。


---

## 12. 接上 mlbw 学习式平移图：拉丝/重影被压下去了（2026-12-03 晚）

### 12.1 做法：把网络烘成贴图，而不是在板上跑推理

模型只有 1.2 MB（18 Conv / 3 ConvTranspose / 20 Relu / 6 Add / 1 Concat），一开始想直接在页面里用 onnxruntime-web 跑。**板上失败**：这块板的 WebView 是 Chromium 83，`WebAssembly SIMD is not supported`，ORT 1.31 的 wasm 后端只提供 SIMD 构建。可选方案有降级到老版 ORT、或换 WebGL 手写卷积——都不划算。

关键观察：mlbw 的输出**只和照片有关**（2 层水平位移，单位是 px @192 宽 + 2 个混合 logit），和指针/位移方向无关（方向由运行时乘一个符号）。所以它和深度图一样可以**离线烘成贴图**：

- `tools/bake_shifts.mjs`：每张照片 → 缩到 192×108 → 推理 → 写 `gallery/shifts/<name>.png`；
- 编码（RGBA8，线性映射，可安全双线性采样）：`R,G = 两层位移 ±64 px`，`B,A = 两个 logit ±64`；
- 页面里就是一次普通纹理采样，**不需要任何推理运行时**（onnxruntime-web 与 15 MB wasm 已从仓库移除）；
- 板上因此从"跑不了"变成"零成本"：`warp mlbw · baked shift yes`，1920×1080 稳 45–50 fps。

### 12.2 效果（同图、同指针 1.0、同为 3% 强度）

![warp A/B：ray march vs mlbw](images/warp-mlbw-ab.jpg)

*左＝原来的 ray-march + 邻域平均补洞，右＝mlbw 两层位移混合*

原来最扎眼的问题——**人像左侧会拖出一个"第二个人"的虚影**（左边树干也被拉出重影）——在 mlbw 版本里消失了：背景是被网络"学出来"的拉伸，而不是把前景颜色往空洞里抹。代价是主体边缘略软一点点（网络在 192×108 上工作），在 3% 强度下基本看不出来。

### 12.3 板上：现在是自包含 APK

- `android/build.sh` 会把整个 `gallery/`（照片、三套深度图、烘好的平移图、页面）打进 assets，`file:///android_asset/gallery/index.html` 直接加载；页面为此加了 XHR 兜底（`file://` 下没有 `fetch`）。
- **不再需要 Mac 起服务、也不需要 `adb reverse`**：`adb shell am start -n com.wchange.parallax/.MainActivity` 就能看。
- APK 23 MB，`warp mlbw · baked shift yes`，1920×1080 / DPR 2 / R16F 帧缓冲，**45–50 fps**。

![板上画面](images/board-mlbw.jpg)

### 12.4 参数（页面 URL / 常量）

| 项 | 默认 | 说明 |
|---|---|---|
| `warp` | `mlbw` | `march` 回到 ray-march；模型缺失时也自动回退 |
| `mscale` | 0.35 | 把模型位移（px @192）换算到我们的位移；0.30–0.45 之间画质/位移匹配最好 |
| `uShiftRange` / `uLogitRange` | 64 / 64 | 必须和 `bake_shifts.mjs` 里的常量一致，否则位移被缩放 |
| `strength` | 0.03 | 片高比例；mlbw 路径下 6% 会出现两层错位（超出网络训练范围） |


### 12.5 勘误：深度图与照片曾经上下颠倒

用户报的现象"深度图和原始图像上下颠倒"是真 bug，原因是**两条纹理路径各翻了一次、次数不一样**：

| 纹理 | 解码 | 上传前 | 净行序 | 着色器再翻一次后 |
|---|---|---|---|---|
| 照片 | `createImageBitmap(..., flipY)` 翻一次 | 画进 canvas 后又 `createImageBitmap(canvas, flipY)` **再翻一次** | top-down | 正确 |
| 深度 / 位移图 | `flipY` 翻一次 | 直接上传 | bottom-up | **180° 反了** |

修法（提交 `Fix: 统一纹理行序`）：**全链路只保留一次翻转**，放在着色器里。

1. `loadBitmap()` 不再翻（`imageOrientation` 缺省 = 按文件顺序）；
2. 照片缩放的 canvas 直接上传，不再二次 `createImageBitmap`；
3. 深度图、位移贴图同样原样上传；
4. 着色器里 `uv = vec2(vUV.x, 1.0 - vUV.y)` 统一做那一次 GL 坐标翻转。

修完的效果：照片与 `D` 深度视图上下一致（板上实拍 `docs/images/board-depth.jpg`），
而且 **mlbw 的位移贴图此前也是反的**（它和深度图走同一条路径），等于把"按行错位"的位移用在了照片上——修正后 mlbw 的 A/B 才真正成立（`docs/images/warp-mlbw-ab.jpg` 已重拍）。


---

## 13. 把 mlbw 的角色摆正：位移来自深度，mlbw 只补洞（用户指出的"整幅拉伸"）

### 13.1 现象与诊断

用户看完扫视 GIF 直接指出："根本不是根据物体移动，而是整个画面横向拉伸"。用**逐块模板匹配**量了一下渲染色移（1080×720 卡片，指针 −0.95 → +0.95），再和近景图做相关：

| 配置 | corr(位移, 近景) | 近处中位位移 | 远处中位位移 |
|---|---|---|---|
| 旧：把 mlbw 输出**当成位移** | **−0.499** | 26.5 px | **53.0 px** |
| 新：位移来自深度 + mlbw 只补洞 | **+0.857** | **43.0 px** | 12.0 px |

旧版本的相关是**负的**——越远的东西动得越多，近处反而少动，观感自然就是"整幅在滑/在拉"，而不是"物体在动"。原因是我把 mlbw 放错了位置。

### 13.2 上游/原项目是怎么分工的

- `parallax.wgsl`：逐像素位移量 = `o * (nearness - focus)`，沿位移方向做分层 ray-march，命中即停；`focus` 是"不动的那个深度"。
- `fill-background.wgsl`（以及我方 rk2d3d 管线里的 row_flow / mlbw 学生）：只负责**运动露出来的那些像素**（disocclusion），把背景"接着画"出来。

也就是说：**深度决定怎么动，学习式网络决定露出来的地方长什么样**。我把这两件事都交给了 mlbw，于是位移场变成了一个近似均匀的横向平移，正是"整幅拉伸"。

### 13.3 改法与结果

- 位移：回到 `o * (n - focus)` 的 ray-march（`o = pointer × strength`）；
- 补洞：命中处若 `n - prevN > uJump`（判为原本被遮住），填 `learnedFill()` —— mlbw 两层位移 + softmax 混合；没有位移贴图时退回原来的邻域平均；
- 参数：`focus` 默认 **0**（最远处基本不动）、`strength` 默认 **4%** 片高；`?fill=march` 可切回启发式补洞做对照。

![角色修正前后](images/warp-role-fix.jpg)
*上：mlbw 当位移（−1.0 / +1.0）；下：深度位移 + mlbw 补洞（−1.0 / +1.0）*

![扫视](images/depth-sweep-bench.gif)

### 13.4 现在的口径

- 位移是**深度驱动**的，近处动得多、远处几乎不动（corr 0.857）；
- 露出的背景由 mlbw 的"背景延续层"补，人像旁边不再拖出第二个人；
- 板上的 APK 还是旧版本（用户要求暂不动 3566），下次装机才会用上这一版。
