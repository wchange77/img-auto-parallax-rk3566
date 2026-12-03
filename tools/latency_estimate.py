#!/usr/bin/env python3
"""Latency estimates for the img-auto-parallax depth models on RK3566.

MAC counts:
  * FastDepth   : counted from the ONNX graph (onnx shape inference), 320x256 -> 9.89 GMAC
  * DepthAnything: analytic ViT-S/14 formula (the exported graph's transformer part is dynamic,
    so shape inference cannot count it):
        n   = 1 + (W/14)*(H/14)                      # 1 cls token + patch tokens
        MAC_layer = n*384*(1152 + 384 + 1536 + 1536) + 2*n*n*384
        MAC_total = 12*MAC_layer + n*3*14*14*384     # + patch-embed conv, + DPT head (small)
Measured throughput anchors (this RK3566 board, Android 11, 4x A55 @1.8 GHz):
  fp32 GEMM 1 thread  1.86 GFLOPS = 0.93 GMAC/s
  fp32 GEMM 4 threads 4.17 GFLOPS = 2.08 GMAC/s
  int8 sdot 1 thread 31.8 GMAC/s
  reference: this project's ncnn depth student (MNv3-L, 384x384, 0.645 GMAC) = 150 ms single thread
             -> 4.3 GMAC/s effective for a small conv net with ncnn fp16 storage
"""
FASTDEPTH_MAC = 9.89e9


def da_v2_mac(W, H):
    n = 1 + (W // 14) * (H // 14)
    per_layer = n * 384 * (1152 + 384 + 1536 + 1536) + 2 * n * n * 384
    patch = n * 3 * 14 * 14 * 384
    head = 0.12 * (12 * per_layer)          # DPT head ~12% of transformer cost (ORT profile, CPU)
    return 12 * per_layer + patch + head, n


def fmt(mac, gmacs):
    return mac / gmacs


rows = [
    ('FastDepth 320x256', FASTDEPTH_MAC),
    ('DA-V2-S 140x140 (n=101)', da_v2_mac(140, 140)[0]),
    ('DA-V2-S 224x224 (n=257)', da_v2_mac(224, 224)[0]),
    ('DA-V2-S 322x322 (n=530)', da_v2_mac(322, 322)[0]),
    ('DA-V2-S 448x448 (n=1025)', da_v2_mac(448, 448)[0]),
    ('DA-V2-S 518x350 (n=926)', da_v2_mac(518, 350)[0]),
    ('参考: MNv3-L 384 (本项目已用, 实测 150 ms)', 0.645e9),
]

print(f"{'model / input':44s} {'GMAC':>8s} {'1T fp16':>10s} {'4T fp16':>10s} {'1T int8':>10s}")
for name, mac in rows:
    print(f'{name:44s} {mac/1e9:8.2f} {mac/4.3e9:9.2f}s {mac/7.0e9:9.2f}s {mac/20e9:9.2f}s')

print('\nanchors: fp32 GEMM 0.93 GMAC/s 1T, 2.08 GMAC/s 4T; int8 sdot 31.8 GMAC/s 1T (measured on board)')
print('assumed ncnn-like kernels: fp16 4.3 GMAC/s 1T / 7.0 GMAC/s 4T; int8 quantized ~20 GMAC/s')
