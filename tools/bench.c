// On-board CPU capability probe for RK3566 (4x Cortex-A55).
// Measures fp32 GEMM (conv inner loop), int8 sdot GEMM, memcpy bandwidth.
// Build: aarch64-linux-android21-clang -O3 -march=armv8.2-a+dotprod -pthread bench.c -o bench
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <arm_neon.h>
#include <unistd.h>

static double now_ms(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// C[MxN] = A[MxK] * B[KxN] (row-major, B not transposed), 4x8 fp32 register tile
static void gemm_f32(const float *A, const float *B, float *C, int M, int N, int K) {
  for (int i = 0; i < M; i += 4) {
    for (int j = 0; j < N; j += 8) {
      float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), c2 = vdupq_n_f32(0), c3 = vdupq_n_f32(0);
      float32x4_t c4 = vdupq_n_f32(0), c5 = vdupq_n_f32(0), c6 = vdupq_n_f32(0), c7 = vdupq_n_f32(0);
      for (int k = 0; k < K; k++) {
        float32x4_t a0 = vld1q_f32(A + (size_t)i * K + k);
        float32x4_t a1 = vld1q_f32(A + (size_t)(i + 1) * K + k);
        float32x4_t a2 = vld1q_f32(A + (size_t)(i + 2) * K + k);
        float32x4_t a3 = vld1q_f32(A + (size_t)(i + 3) * K + k);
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

// int8 GEMM with sdot, transposed operands (both rows contiguous), 4x16 tile
static void gemm_i8(const int8_t *A, const int8_t *Bt, int32_t *C, int M, int N, int K) {
  for (int i = 0; i < M; i += 4) {
    for (int j = 0; j < N; j += 16) {
      int32x4_t c[4][4];
      for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) c[a][b] = vdupq_n_s32(0);
      for (int k = 0; k < K; k += 16) {
        int8x16_t a0 = vld1q_s8(A + (size_t)i * K + k);
        int8x16_t a1 = vld1q_s8(A + (size_t)(i + 1) * K + k);
        int8x16_t a2 = vld1q_s8(A + (size_t)(i + 2) * K + k);
        int8x16_t a3 = vld1q_s8(A + (size_t)(i + 3) * K + k);
        for (int b = 0; b < 4; b++) {
          int8x16_t bb = vld1q_s8(Bt + (size_t)(j + b * 4) * K + k);
          c[0][b] = vdotq_s32(c[0][b], a0, bb);
          c[1][b] = vdotq_s32(c[1][b], a1, bb);
          c[2][b] = vdotq_s32(c[2][b], a2, bb);
          c[3][b] = vdotq_s32(c[3][b], a3, bb);
        }
      }
      for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) vst1q_s32(C + (size_t)(i + a) * N + j + b * 4, c[a][b]);
    }
  }
}

typedef struct { const float *A, *B; float *C; int M, N, K, id, nth; } Job;
static void *worker(void *arg) {
  Job *j = (Job *)arg;
  int rows = (j->M / j->nth) & ~3;
  if (rows <= 0) rows = 4;
  int off = rows * j->id;
  if (j->id == j->nth - 1) rows = j->M - off;
  gemm_f32(j->A + (size_t)off * j->K, j->B, j->C + (size_t)off * j->N, rows, j->N, j->K);
  return NULL;
}

int main(int argc, char **argv) {
  int N = argc > 1 ? atoi(argv[1]) : 256;
  int reps = argc > 2 ? atoi(argv[2]) : 5;
  double flops = 2.0 * N * N * (double)N;
  printf("gemm %dx%d reps=%d  cpus=%ld\n", N, N, reps, sysconf(_SC_NPROCESSORS_ONLN));

  float *A = (float *)aligned_alloc(64, sizeof(float) * (size_t)N * N);
  float *B = (float *)aligned_alloc(64, sizeof(float) * (size_t)N * N);
  float *C = (float *)aligned_alloc(64, sizeof(float) * (size_t)N * N);
  for (size_t i = 0; i < (size_t)N * N; i++) { A[i] = (float)(i % 7) * 0.1f; B[i] = (float)(i % 5) * 0.2f; }

  double best = 1e9;
  for (int r = 0; r < reps; r++) { double t0 = now_ms(); gemm_f32(A, B, C, N, N, N); double ms = now_ms() - t0; if (ms < best) best = ms; }
  printf("fp32 1T : %8.1f ms  %6.2f GFLOPS\n", best, flops / best / 1e6);

  for (int nt = 2; nt <= 4; nt *= 2) {
    pthread_t th[8]; Job jobs[8];
    double t0 = now_ms();
    for (int i = 0; i < nt; i++) { jobs[i] = (Job){A, B, C, N, N, N, i, nt}; pthread_create(&th[i], NULL, worker, &jobs[i]); }
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    double ms = now_ms() - t0;
    printf("fp32 %dT : %8.1f ms  %6.2f GFLOPS\n", nt, ms, flops / ms / 1e6);
  }

  // int8 path: A row-major, B transposed to [N][K]
  int8_t *Ai = (int8_t *)aligned_alloc(64, (size_t)N * N);
  int8_t *Bt = (int8_t *)aligned_alloc(64, (size_t)N * N);
  int32_t *Ci = (int32_t *)aligned_alloc(64, sizeof(int32_t) * (size_t)N * N);
  for (size_t i = 0; i < (size_t)N * N; i++) { Ai[i] = (int8_t)(i % 7); }
  for (int k = 0; k < N; k++) for (int j = 0; j < N; j++) Bt[(size_t)j * N + k] = (int8_t)((k + j) % 5);
  double bi = 1e9;
  for (int r = 0; r < reps; r++) { double t0 = now_ms(); gemm_i8(Ai, Bt, Ci, N, N, N); double ms = now_ms() - t0; if (ms < bi) bi = ms; }
  volatile int64_t sink = 0;
  for (int i = 0; i < N; i++) sink += Ci[(size_t)i * N + (i % N)];
  printf("int8 sdot 1T : %8.1f ms  %6.2f GMAC/s (%5.2f GOPS)  [sink %lld]\n", bi, (double)N * N * N / bi / 1e6, 2.0 * N * N * (double)N / bi / 1e6, (long long)sink);

  char *src = (char *)malloc(64 << 20), *dst = (char *)malloc(64 << 20);
  memset(src, 1, 64 << 20);
  double t0 = now_ms();
  for (int r = 0; r < 4; r++) { memcpy(dst, src, 64 << 20); __sync_synchronize(); }
  double ms = now_ms() - t0;
  volatile char cs = 0;
  for (int i = 0; i < (64 << 20); i += 4096) cs ^= dst[i];
  printf("memcpy  : %6.2f GB/s [sink %d]\n", (4.0 * 64 / 1024) / (ms / 1000.0), (int)cs);
  return 0;
}
