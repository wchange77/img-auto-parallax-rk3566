// RK3566 CPU capability probe: fp32 GEMM, int8 sdot GEMM, memcpy bandwidth.
// Every kernel is checked against a scalar reference before it is timed.
//
//   aarch64-linux-android30-clang -O3 -march=armv8.2-a+dotprod -pthread bench.c -o bench
//   adb push bench /data/local/tmp/bench && adb shell '/data/local/tmp/bench 256 5'
#include <arm_neon.h>
#include <pthread.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ---------------------------------------------------------------- fp32 GEMM */

// C[MxN] = A[MxK] * B[KxN], row major. 4x8 register tile, k step 4, outer-product
// accumulation: 32 FMAs per k-block with only 6 vector loads.
static void gemm_f32(const float *A, const float *B, float *C, int M, int N, int K) {
  for (int i = 0; i < M; i += 4) {
    for (int j = 0; j < N; j += 8) {
      float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), c2 = vdupq_n_f32(0), c3 = vdupq_n_f32(0);
      float32x4_t c4 = vdupq_n_f32(0), c5 = vdupq_n_f32(0), c6 = vdupq_n_f32(0), c7 = vdupq_n_f32(0);
      int k = 0;
      for (; k + 4 <= K; k += 4) {
        float32x4_t a0 = vld1q_f32(A + (size_t)i * K + k);
        float32x4_t a1 = vld1q_f32(A + (size_t)(i + 1) * K + k);
        float32x4_t a2 = vld1q_f32(A + (size_t)(i + 2) * K + k);
        float32x4_t a3 = vld1q_f32(A + (size_t)(i + 3) * K + k);
        float32x4_t bl0 = vld1q_f32(B + (size_t)(k + 0) * N + j);
        float32x4_t bl1 = vld1q_f32(B + (size_t)(k + 1) * N + j);
        float32x4_t bl2 = vld1q_f32(B + (size_t)(k + 2) * N + j);
        float32x4_t bl3 = vld1q_f32(B + (size_t)(k + 3) * N + j);
        float32x4_t bh0 = vld1q_f32(B + (size_t)(k + 0) * N + j + 4);
        float32x4_t bh1 = vld1q_f32(B + (size_t)(k + 1) * N + j + 4);
        float32x4_t bh2 = vld1q_f32(B + (size_t)(k + 2) * N + j + 4);
        float32x4_t bh3 = vld1q_f32(B + (size_t)(k + 3) * N + j + 4);
        // 32 FMAs, 12 loads, all accumulators in named registers (no pointer arrays: they
        // force spills and cost ~5x throughput, which is what a naive port looks like)
        c0 = vfmaq_laneq_f32(c0, bl0, a0, 0); c1 = vfmaq_laneq_f32(c1, bh0, a0, 0);
        c0 = vfmaq_laneq_f32(c0, bl1, a0, 1); c1 = vfmaq_laneq_f32(c1, bh1, a0, 1);
        c0 = vfmaq_laneq_f32(c0, bl2, a0, 2); c1 = vfmaq_laneq_f32(c1, bh2, a0, 2);
        c0 = vfmaq_laneq_f32(c0, bl3, a0, 3); c1 = vfmaq_laneq_f32(c1, bh3, a0, 3);
        c2 = vfmaq_laneq_f32(c2, bl0, a1, 0); c3 = vfmaq_laneq_f32(c3, bh0, a1, 0);
        c2 = vfmaq_laneq_f32(c2, bl1, a1, 1); c3 = vfmaq_laneq_f32(c3, bh1, a1, 1);
        c2 = vfmaq_laneq_f32(c2, bl2, a1, 2); c3 = vfmaq_laneq_f32(c3, bh2, a1, 2);
        c2 = vfmaq_laneq_f32(c2, bl3, a1, 3); c3 = vfmaq_laneq_f32(c3, bh3, a1, 3);
        c4 = vfmaq_laneq_f32(c4, bl0, a2, 0); c5 = vfmaq_laneq_f32(c5, bh0, a2, 0);
        c4 = vfmaq_laneq_f32(c4, bl1, a2, 1); c5 = vfmaq_laneq_f32(c5, bh1, a2, 1);
        c4 = vfmaq_laneq_f32(c4, bl2, a2, 2); c5 = vfmaq_laneq_f32(c5, bh2, a2, 2);
        c4 = vfmaq_laneq_f32(c4, bl3, a2, 3); c5 = vfmaq_laneq_f32(c5, bh3, a2, 3);
        c6 = vfmaq_laneq_f32(c6, bl0, a3, 0); c7 = vfmaq_laneq_f32(c7, bh0, a3, 0);
        c6 = vfmaq_laneq_f32(c6, bl1, a3, 1); c7 = vfmaq_laneq_f32(c7, bh1, a3, 1);
        c6 = vfmaq_laneq_f32(c6, bl2, a3, 2); c7 = vfmaq_laneq_f32(c7, bh2, a3, 2);
        c6 = vfmaq_laneq_f32(c6, bl3, a3, 3); c7 = vfmaq_laneq_f32(c7, bh3, a3, 3);
      }
      for (; k < K; k++) {
        float32x4_t a0 = vdupq_n_f32(A[(size_t)i * K + k]);
        float32x4_t a1 = vdupq_n_f32(A[(size_t)(i + 1) * K + k]);
        float32x4_t a2 = vdupq_n_f32(A[(size_t)(i + 2) * K + k]);
        float32x4_t a3 = vdupq_n_f32(A[(size_t)(i + 3) * K + k]);
        float32x4_t b0 = vld1q_f32(B + (size_t)k * N + j);
        float32x4_t b1 = vld1q_f32(B + (size_t)k * N + j + 4);
        c0 = vfmaq_laneq_f32(c0, b0, a0, 0); c1 = vfmaq_laneq_f32(c1, b1, a0, 0);
        c2 = vfmaq_laneq_f32(c2, b0, a1, 0); c3 = vfmaq_laneq_f32(c3, b1, a1, 0);
        c4 = vfmaq_laneq_f32(c4, b0, a2, 0); c5 = vfmaq_laneq_f32(c5, b1, a2, 0);
        c6 = vfmaq_laneq_f32(c6, b0, a3, 0); c7 = vfmaq_laneq_f32(c7, b1, a3, 0);
      }
      vst1q_f32(C + (size_t)i * N + j, c0); vst1q_f32(C + (size_t)i * N + j + 4, c1);
      vst1q_f32(C + (size_t)(i + 1) * N + j, c2); vst1q_f32(C + (size_t)(i + 1) * N + j + 4, c3);
      vst1q_f32(C + (size_t)(i + 2) * N + j, c4); vst1q_f32(C + (size_t)(i + 2) * N + j + 4, c5);
      vst1q_f32(C + (size_t)(i + 3) * N + j, c6); vst1q_f32(C + (size_t)(i + 3) * N + j + 4, c7);
    }
  }
}

/* ----------------------------------------------------------------- int8 GEMM */

// C[MxN] = A[MxK] * Bt[NxK]^T with sdot: one vdotq_s32 accumulates 4 partial dot products
// of 16 int8 pairs, so each output needs the 4 lanes summed after the K loop.
// (The previous version stored the 4 partial lanes as 4 different output columns, which
// measured one quarter of the multiply-adds it reported.)
#define TILE_M 4
#define TILE_N 4

static void gemm_i8(const int8_t *A, const int8_t *Bt, int32_t *C, int M, int N, int K) {
  for (int i = 0; i < M; i += TILE_M) {
    for (int j = 0; j < N; j += TILE_N) {
      int32x4_t acc[TILE_M][TILE_N];
      for (int r = 0; r < TILE_M; r++)
        for (int c = 0; c < TILE_N; c++)
          acc[r][c] = vdupq_n_s32(0);
      for (int k = 0; k < K; k += 16) {
        int8x16_t a[TILE_M];
        for (int r = 0; r < TILE_M; r++)
          a[r] = vld1q_s8(A + (size_t)(i + r) * K + k);
        for (int c = 0; c < TILE_N; c++) {
          int8x16_t b = vld1q_s8(Bt + (size_t)(j + c) * K + k);
          for (int r = 0; r < TILE_M; r++)
            acc[r][c] = vdotq_s32(acc[r][c], a[r], b);
        }
      }
      for (int r = 0; r < TILE_M; r++)
        for (int c = 0; c < TILE_N; c++)
          C[(size_t)(i + r) * N + j + c] = vaddvq_s32(acc[r][c]);
    }
  }
}

/* ------------------------------------------------------------------ threads */

typedef struct {
  const float *A, *B;
  float *C;
  int M, N, K, id, nth;
  double ms;
} Job;

static void *worker(void *arg) {
  Job *j = (Job *)arg;
  int rows = ((j->M / j->nth) + 3) & ~3;
  int off = rows * j->id;
  if (off >= j->M) { j->ms = 0; return NULL; }
  if (j->id == j->nth - 1) rows = j->M - off;
  double t0 = now_ms();
  gemm_f32(j->A + (size_t)off * j->K, j->B, j->C + (size_t)off * j->N, rows, j->N, j->K);
  j->ms = now_ms() - t0;
  return NULL;
}

/* -------------------------------------------------------------------- main */

static int check_f32(const float *A, const float *B, const float *C, int M, int N, int K) {
  for (int i = 0; i < M; i += 3) {
    for (int j = 0; j < N; j += 3) {
      double ref = 0;
      for (int k = 0; k < K; k++)
        ref += (double)A[(size_t)i * K + k] * B[(size_t)k * N + j];
      if (fabs(ref - C[(size_t)i * N + j]) > 1e-3 * (1 + fabs(ref))) {
        printf("  fp32 mismatch at %d,%d: %f vs %f\n", i, j, ref, C[(size_t)i * N + j]);
        return 0;
      }
    }
  }
  return 1;
}

static int check_i8(const int8_t *A, const int8_t *Bt, const int32_t *C, int M, int N, int K) {
  for (int i = 0; i < M; i += 2) {
    for (int j = 0; j < N; j += 2) {
      int ref = 0;
      for (int k = 0; k < K; k++)
        ref += (int)A[(size_t)i * K + k] * (int)Bt[(size_t)j * K + k];
      if (ref != C[(size_t)i * N + j]) {
        printf("  int8 mismatch at %d,%d: %d vs %d\n", i, j, ref, C[(size_t)i * N + j]);
        return 0;
      }
    }
  }
  return 1;
}

int main(int argc, char **argv) {
  int N = argc > 1 ? atoi(argv[1]) : 256;
  int reps = argc > 2 ? atoi(argv[2]) : 5;
  if (N < 8) N = 8;
  if (reps < 1) reps = 1;
  const double flops = 2.0 * N * N * (double)N;
  printf("gemm %dx%d reps=%d cpus=%ld\n", N, N, reps, sysconf(_SC_NPROCESSORS_ONLN));

  float *A = (float *)aligned_alloc(64, sizeof(float) * (size_t)N * N);
  float *B = (float *)aligned_alloc(64, sizeof(float) * (size_t)N * N);
  float *C = (float *)aligned_alloc(64, sizeof(float) * (size_t)N * N);
  for (size_t i = 0; i < (size_t)N * N; i++) {
    A[i] = (float)((int)(i % 7) - 3) * 0.25f;
    B[i] = (float)((int)(i % 5) - 2) * 0.5f;
  }

  gemm_f32(A, B, C, N, N, N);
  printf("fp32 result check: %s\n", check_f32(A, B, C, N, N, N) ? "ok" : "MISMATCH");

  double best = 1e9;
  for (int r = 0; r < reps; r++) {
    double t0 = now_ms();
    gemm_f32(A, B, C, N, N, N);
    double ms = now_ms() - t0;
    if (ms < best) best = ms;
  }
  printf("fp32 1T : %8.1f ms  %6.2f GFLOPS\n", best, flops / best / 1e6);

  for (int nt = 2; nt <= 4; nt *= 2) {
    pthread_t th[8];
    Job jobs[8];
    double bestwall = 1e9;
    double bestinner = 1e9;
    for (int r = 0; r < 3; r++) {
      double t0 = now_ms();
      for (int i = 0; i < nt; i++) {
        jobs[i] = (Job){A, B, C, N, N, N, i, nt, 0};
        pthread_create(&th[i], NULL, worker, &jobs[i]);
      }
      for (int i = 0; i < nt; i++)
        pthread_join(th[i], NULL);
      double wall = now_ms() - t0;
      double inner = 0;
      for (int i = 0; i < nt; i++)
        if (jobs[i].ms > inner) inner = jobs[i].ms;
      if (wall < bestwall) bestwall = wall;
      if (inner < bestinner) bestinner = inner;
    }
    printf("fp32 %dT : %8.1f ms  %6.2f GFLOPS  (worker max %.1f ms, spawn+join included in wall)\n",
           nt, bestwall, flops / bestwall / 1e6, bestinner);
  }

  int8_t *Ai = (int8_t *)aligned_alloc(64, (size_t)N * N);
  int8_t *Bt = (int8_t *)aligned_alloc(64, (size_t)N * N);
  int32_t *Ci = (int32_t *)aligned_alloc(64, sizeof(int32_t) * (size_t)N * N);
  for (int i = 0; i < N; i++)
    for (int k = 0; k < N; k++)
      Ai[(size_t)i * N + k] = (int8_t)(((i * 7 + k * 3) % 11) - 5);
  for (int j = 0; j < N; j++)
    for (int k = 0; k < N; k++)
      Bt[(size_t)j * N + k] = (int8_t)(((j * 5 + k * 2) % 9) - 4);

  gemm_i8(Ai, Bt, Ci, N, N, N);
  printf("int8 result check: %s\n", check_i8(Ai, Bt, Ci, N, N, N) ? "ok" : "MISMATCH");

  double bi = 1e9;
  for (int r = 0; r < reps; r++) {
    double t0 = now_ms();
    gemm_i8(Ai, Bt, Ci, N, N, N);
    double ms = now_ms() - t0;
    if (ms < bi) bi = ms;
  }
  const double macs = (double)N * N * (double)N;
  printf("int8 sdot 1T : %8.2f ms  %6.2f GMAC/s (%6.2f GOPS)  [%.2f GMAC]\n",
         bi, macs / bi / 1e6, 2 * macs / bi / 1e6, macs / 1e9);

  char *src = (char *)malloc(64 << 20);
  char *dst = (char *)malloc(64 << 20);
  memset(src, 1, 64 << 20);
  memset(dst, 0, 64 << 20);
  double bm = 1e9;
  volatile int sink = 0;
  for (int r = 0; r < 3; r++) {
    double t0 = now_ms();
    memcpy(dst, src, 64 << 20);
    sink += dst[4096 * (r + 1)];   // force the copy to stay live
    double ms = now_ms() - t0;
    if (ms < bm) bm = ms;
  }
  printf("memcpy  : %6.2f GB/s [sink %d]\n", (64.0 / 1024) / (bm / 1000.0), (int)sink);
  return 0;
}
