# 把 img-auto-parallax 搬到 RK3566（Android 11 / GLES 3.2）移植手册

配套：[REPORT.md](REPORT.md)（评估结论）。这里的代码是**形状正确、可直接照着写的骨架**，不是最终产品代码。

---

## 0. 先决定"深度在哪算"

| 方案 | 板上每帧成本 | 是否可行 | 用途 |
|---|---|---|---|
| **A. 预计算 `x.depth.png`，板上只渲染** | 纯 GPU（JBU + 闭运算 + 锐化 + warp） | ✅ 实时 | 相册/壁纸/静态图展示（推荐） |
| **B. 板上 ncnn 跑 0.1–0.2 GMAC 小模型** | 30–50 ms 深度 + GPU 渲染 | ✅ 交互级 | 摄像头/视频，需要重训小模型 |
| **C. 板上跑 DA-V2 / FastDepth 原模型** | 2–7 s/帧 | ❌ | 只能当"拍完等几秒"的一次性生成 |
| **D. RKNPU** | — | ❌ 固件无驱动 | 除非换内核 + 新 librknnrt |

下面 A / B / D 三条都给可执行步骤。

---

## 1. 方案 A：预计算 + 板上纯渲染

### 1.1 生成深度图（开发机或服务器）

官方 CLI（仓库 `img-auto-parallax-build`）：

```bash
npx img-auto-parallax-build precompute "photos/**/*.{jpg,png}" \
  --model depth-anything --resolution 518 --map-size model --levels 128
# photos/a.jpg → photos/a.depth.png（模型输出尺寸、8bit 灰度、近=亮、128 级）
# 参数变了一样会重算；--force 强制；cache 记在 node_modules/.cache/img-auto-parallax.json
```

不想装整套工具链，用本目录的等价脚本（只依赖 `onnxruntime-node` + `pngjs`）：

```bash
node tools/run_depth.mjs --image photos/a.jpg --out assets/a.depth.png
# 想要"照片 1:1"的图（已经做过 JBU）：把 tools/run_depth.mjs 的 normalizeDepth 之后接
# depth-map.ts 里面的 jointBilateralUpsample()，或直接用官方 CLI 的 --map-size full
```

深度图放在 APK assets 里，文件名 `<photo>.depth.png`；Web 侧用 `src-depth` 即可（原生侧同理，只要把 8bit 灰度解释成 nearness）。

### 1.2 板上推理管线（GLES 3.20 compute）

输入：`colourTex`（RGBA8，显示分辨率）、`depthTexLow`（R8，模型输出尺寸，8bit 灰度）。
输出：`nearnessTex`（显示分辨率），交给 warp。

> GLSL ES 3.20 的 `image2D` 没有 `r16f` 这个格式：可写的 image 格式只有 `rgba32f / rgba16f / r32f / rgba8 …`。
> 所以近景图统一用 **`rgba16f`**（只写 `.r`），或者 `r32f`；尺寸一律用普通 `uniform uvec2` 传，
> `layout(binding=…)` 只对 sampler / image 这类不透明类型有效。

**(1) 8bit 灰度 → 0..1 nearness（等价 `normalize-depth.wgsl` 的自动范围分支已在上游做完，这里只反量化）**

```glsl
#version 320 es
precision highp float;
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform highp image2D uOut;   // ES 3.20 没有 r16f image 格式
layout(binding = 1) uniform sampler2D uLow;   // R8, near = bright
layout(binding = 2) uniform uvec2 uLowSize;

void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(p, ivec2(uLowSize)))) return;
  float v = texelFetch(uLow, p, 0).r;          // 已量化到 128 级，1.0 = 近
  imageStore(uOut, p, vec4(v, 0.0, 0.0, 0.0));
}
```

**(2) 颜色引导联合双边上采样（`upsample-depth.wgsl` 1:1）**

```glsl
#version 320 es
precision highp float;
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform highp image2D uHigh;   // 只写 .r
layout(binding = 1) readonly uniform highp image2D uLow;   // rgba16f nearness（读 .r）
layout(binding = 2) readonly uniform highp image2D uColour; // rgba8 guide
uniform uvec2 uLowSize, uHighSize;   // 普通 uniform，不能带 layout(binding)

const int   RADIUS = 2;
const float SIGMA_SPACE = 1.0;
const float SIGMA_RANGE = 0.08;

vec3 colourAt(ivec2 p) {
  p = clamp(p, ivec2(0), ivec2(uHighSize) - 1);
  return imageLoad(uColour, p).rgb;
}

void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  if (any(greaterThanEqual(id, ivec2(uHighSize)))) return;
  vec2 scale = vec2(uHighSize) / vec2(uLowSize);
  vec2 q = (vec2(id) + 0.5) / scale - 0.5;
  ivec2 base = ivec2(floor(q));
  vec3 centre = colourAt(id);
  float sum = 0.0, weight = 0.0;
  for (int dy = -RADIUS; dy <= RADIUS + 1; ++dy) {
    for (int dx = -RADIUS; dx <= RADIUS + 1; ++dx) {
      ivec2 j = clamp(base + ivec2(dx, dy), ivec2(0), ivec2(uLowSize) - 1);
      vec2 d = vec2(j) - q;
      float ws = exp(-dot(d, d) / (2.0 * SIGMA_SPACE * SIGMA_SPACE));
      vec3 guide = colourAt(ivec2((vec2(j) + 0.5) * scale));
      vec3 diff = guide - centre;
      float wr = exp(-dot(diff, diff) / (2.0 * SIGMA_RANGE * SIGMA_RANGE));
      float w = ws * wr + 1e-6;
      sum += imageLoad(uLow, j).r * w;
      weight += w;
    }
  }
  imageStore(uHigh, id, vec4(sum / weight, 0.0, 0.0, 0.0));
}
```

**(3) 形态学闭运算 + 边缘吸附**（`close-depth.wgsl` 跑两遍 + `sharpen-depth.wgsl`）

```glsl
// close_pass.comp：mode 0 = 膨胀(max)，mode 1 = 腐蚀(min)，radius = max(1, 长边/512)
value = source[i];
for (dy=-r..r) for (dx=-r..r)
  if (dx*dx+dy*dy <= r*r) value = (mode==0) ? max(value, src(p)) : min(value, src(p));

// sharpen_pass.comp：十字窗口 ±4 找局部 lo/hi；
//   if (hi - lo < 0.15) 不动；
//   n >= lo + (hi-lo)*0.3 → 取 hi；否则在 grow（=min(4,max(1,长边/768))）邻域里
//   存在 >= 该阈值 的像素 → 取 hi；否则取 lo。
```

> 这三个 shader 的语义和 Android 无关，只是 `storage buffer` → `image2D` 的替换；尺寸参数从 `uniform` 传。

**(4) warp：`parallax.wgsl` 是最贵的一段**

它的做法（[parallax.wgsl](src/shaders/parallax.wgsl)）不是简单的"按深度平移"，而是**沿位移方向做分层射线步进**：

```
表面点 s 在 u 处出现：u = s + o * (n - focus)
从近层到远层 march，steps = clamp(ceil(|o * depth_size|), 4, 64)
命中条件 n(s) >= 层深度；命中时按 secant 插值平滑；
若命中处深度相对上一步跳变 > 0.12（遮挡边），判定"原图这里是洞"，
用 hole_colour() 沿运动方向的垂直方向取 9×3 个背景样本补洞。
```

移植到 RK3566 时**必须降步数**：

| 版本 | steps | 1080p 纹理采样次数/帧 | Mali-G52 预估 |
|---|---|---|---|
| 原版 | 64 | ≈1.2 亿 | 太重（≤10 fps） |
| 建议 | 12–16 + 命中即停 | ≈2000–3000 万 | 30–60 fps |
| 保守 | 8 + 半分辨率内部渲染再上采 | ≈800 万 | 稳 60 fps |

半分辨率内部渲染（`o` 与 `depth_size` 同比缩小）+ 最终一次双线性放大，是这块板最划算的降本手段；本项目 `rk3566-2d3d` 的 rowflow 做法就是这个思路。

---

## 2. 方案 B：板上实时深度（换小模型 + ncnn）

### 2.1 目标算力预算

板上实测（见 REPORT 第 3 节）：ncnn fp16 conv ≈ **4.3 GMAC/s 单线程**。要 30 fps → 每帧 33 ms → **≤0.14 GMAC**。

| 输入 | 骨干 | 参数量级 | MACs | 预估 |
|---|---|---|---|---|
| 224×128 | MNv3-Small (width 0.5) | ~0.3 M | ~0.03 G | 7 ms ✅ |
| 224×128 | MNv3-Small | ~0.9 M | ~0.10 G | 23 ms ✅ |
| 320×192 | MNv3-Small | ~0.9 M | ~0.21 G | 49 ms ⚠️ |
| 384×384 | MNv3-Large（本项目现用） | 1.5 M | 0.645 G | 150 ms（实测） ❌ 实时 |

### 2.2 转换链

```bash
# 方式 1：pnnx（推荐，能吃掉 DA/FastDepth 常见的 Resize/Clip/Add 组合）
pip install pnnx            # linux/mac x86 有轮子；arm mac 需自己编
pnnx student.onnx inputshape=[1,3,128,224]
# → student.ncnn.param / student.ncnn.bin

# 方式 2：ncnn 自带 onnx2ncnn（需要 protobuf）
cmake -S ncnn -B build-host -DNCNN_BUILD_TOOLS=ON -DNCNN_VULKAN=OFF
cmake --build build-host --target onnx2ncnn -j
build-host/tools/onnx/onnx2ncnn student.onnx student.param student.bin
```

注意：
- **先固定 shape**（RK3566 上动态 shape 会反复 alloc，直接吃掉 10–20 ms）。
- 显式 `-DNCNN_VULKAN=OFF`：这块板 Vulkan/ncnn 实测没有收益（见 `rk-2d3d-research/reference.md`）。
- int8：重新校验后的微基准是 int8 sdot **8.8 GMAC/s**（fp32 GEMM 1.7–2.4 GFLOPS 的 4–7 倍），而 ncnn int8 在这块板上实测没赚到（层太碎、带宽受限）。要试就在 **224×128 输入 + 全 conv 的小学生** 上试，别在 ViT 上试。

### 2.3 板上调用骨架（与现有 `rk3566-2d3d` 管线一致的写法）

```cpp
#include <net.h>
#include <opencv2/core.hpp>

ncnn::Net net;
net.opt.num_threads = 2;          // 4 线程在 3566 上实测无收益，2 线程更省电
net.opt.use_vulkan_compute = false;
net.opt.use_fp16_packed = true;
net.opt.use_fp16_storage = true;
net.load_param("depth_student.ncnn.param");
net.load_bin("depth_student.ncnn.bin");

// NV12 → RGB → ncnn::Mat（224×128），ImageNet 归一化按学生模型训练时的口径
ncnn::Mat in = ncnn::Mat::from_pixels_resize(rgb888, ncnn::Mat::PIXEL_RGB, w, h, 224, 128);
const float mean[3] = {0.485f * 255, 0.456f * 255, 0.406f * 255};
const float norm[3] = {1 / (0.229f * 255), 1 / (0.224f * 255), 1 / (0.225f * 255)};
in.substract_mean_normalize(mean, norm);

ncnn::Extractor ex = net.create_extractor();
ex.input("in0", in);
ncnn::Mat out;
ex.extract("out0", out);          // 1×128×224 相对深度

// 之后：min/max 归一化 → JBU（GLES）→ warp。别在 CPU 上做 JBU，1080p 的 5×5 双线性在 A55 要 20 ms+。
```

---

## 3. 方案 D：RKNPU（前提是先有驱动）

**现状（实测）**：设备树有 `npu@fde40000`，但 `/dev/rknpu` 不存在，`/sys/class/devfreq` 无 npu，`librknnrt.so` 是 `1.1.0 (2021-08-19)`（RKNPU1 时代）→ **现在跑不了任何 rknn 模型**。

真要走这条路，顺序是：

1. **固件**：内核带 `rknpu`（RK3566 用 RKNPU2 驱动，内核树里 `drivers/rknpu`），`/dev/rknpu` 出现，`librknnrt ≥ 1.4.x`（最好 2.x）。
2. **模型**：
   ```python
   # 注意：仓库自带的 q4f16 里有 MatMulNBits，RKNN 不认，必须换 fp32 导出
   # https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx （~99 MB）
   from rknn.api import RKNN
   rknn = RKNN()
   rknn.config(
       target_platform='rk3566',
       mean_values=[[123.675, 116.28, 103.53]],   # ImageNet mean
       std_values=[[58.395, 57.12, 57.375]],
       optimization_level=3,
       quantized_dtype='asymmetric_quantized-8',
   )
   rknn.load_onnx(model='model.onnx',
                  inputs=['pixel_values'],
                  input_size_list=[[1, 3, 350, 518]])   # 必须固定，不能留 14 倍数动态
   rknn.build(do_quantization=True, dataset='calib.txt')  # 200–500 张同域图
   rknn.export_rknn('da_v2_small_518x350_rk3566.rknn')
   ```
3. **预期**：0.8 TOPS INT8 纸面下 FastDepth（0.598 GMAC）≈1.5 ms、DA-V2（31 GMAC）≈78 ms；实际按 20–30% 利用率 → **5–20 ms（FastDepth）/ 260–390 ms（DA-V2）**，且 ViT 量化掉点明显（LayerNorm/Softmax/attention 在 RKNPU2 上效率差）。
4. 结论：**不值得**。同样的工程投入放到方案 B 的小模型蒸馏上，收益更确定。

---

## 4. 时间预算（1080p，方案 A）

| 阶段 | 实现 | 预估 |
|---|---|---|
| 深度图读取 + 反量化 | compute，低分辨率（如 518×350） | <1 ms |
| JBU 上采样到 1080p | 5×5 窗口 × 双线性权重 | 4–8 ms |
| 闭运算（膨胀+腐蚀，r=2） | 可分离成两遍 1D | 2–4 ms |
| 边缘吸附 | 十字 ±4 + grow 圆盘 | 3–6 ms |
| warp 步进（steps 12 + 命中即停） | 每像素 1–12 次纹理采样 | 8–15 ms |
| 补洞（仅洞像素） | 27 次采样 | 1–3 ms |
| **合计** | | **≈20–35 ms → 30–50 fps** |

（这是按 Mali-G52 2EE @ 1080p 的常规量化估计，需要在板上用 `glQueryCounter`/`EXT_disjoint_timer_query` 复核。）

---

## 5. 踩坑清单

1. `R16F` 可渲染要 `GL_EXT_color_buffer_half_float`；Mali-G52 支持，但要在 EGL 配置里显式要 `EGL_COLOR_BUFFER_TYPE`。
2. Android 上首选 `GLES 3.2` + compute（G52 支持），不要退回 fragment pass 链——每多一遍全屏读写着色器就多 3–5 ms。
3. 摄像头/解码器给的是 NV12：**在 GL 里做 YUV→RGB 采样**，不要 CPU 转 RGBA（1080p 一次转换 ≈ 3–5 ms + 一次全图拷贝）。
4. 深度图的 8bit 反量化要和生成侧一致（128 级 → `v/255`，不要 `round` 两次）。
5. `focus` 与 `strength` 是观感参数：本项目（`rk3566-2d3d`）结论是入屏视差无效、只有出屏有效，汇聚 0；用到 AR 眼镜上要单独调。
6. 洞（disocclusion）必须按背景方向补：原 shader 里 `HOLE_TAPS=4`（9 个横向样本 × 3 层深度）。省掉这一步会看到"拉丝"——本项目踩过的坑。
7. 千万别用 `MAX_STEPS=64`：这是桌面 GPU 的预算。
8. 深度模型换新版后，`near = 亮` 的约定不能变；变了要同步改反量化和 warp 的符号。
