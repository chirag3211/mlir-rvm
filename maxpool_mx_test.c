/* Host test: matrix-only maxpool+BN+ReLU vs the repo's scalar reference (rvm_maxpool_bn_relu_nhwc, HOST branch). */
#define RVM_NHWC 1
#define RVM_MAX_A 1
#define RVM_MAX_B 4096
#define RVM_MAX_C 1
#include <stdio.h>
#include <stdlib.h>
#include "rvm_runtime.h"
static long n_mlc, n_mfmax, n_mfmul, n_mfadd, n_msc;
#define mlc_m(p, s) (n_mlc++, (mlc_m)(p, s))
#define mfmax_mm(a, b) (n_mfmax++, (mfmax_mm)(a, b))
#define mfmul_mm(a, b) (n_mfmul++, (mfmul_mm)(a, b))
#define mfadd_mm(a, b) (n_mfadd++, (mfadd_mm)(a, b))
#define msc_m(t, p, s) (n_msc++, (msc_m)(t, p, s))
#include "rvm_maxpool_mx.h"

static unsigned rng = 4242u;
static float rnd(void) { rng = rng * 1664525u + 1013904223u; return ((int)((rng >> 16) & 0xff) - 128) / 32.0f; }  /* [-4,4): many negatives */
#define MAXE 900000
static f16 g_in[MAXE], g_ref[MAXE], g_mx[MAXE];
static rvm_w16 g_a[1024], g_b[1024];

static int run(const char *name, int C, int H, int W, int K, int S, int PT, int PL, int OH, int OW) {
  for (long i = 0; i < (long)H * W * C; i++) g_in[i] = (f16)(float)(_Float16)rnd();
  for (int c = 0; c < C; c++) { g_a[c] = (_Float16)((rnd() + 4.5f) / 4.0f - 1.2f); g_b[c] = (_Float16)(rnd() * 0.25f); }  /* alpha of both signs */
  for (long i = 0; i < (long)OH * OW * C; i++) g_ref[i] = g_mx[i] = 12345.0f;
  rvm_maxpool_bn_relu_nhwc(g_in, g_ref, g_a, g_b, C, H, W, OH, OW, K, K, S, S, PT, PL);
  n_mlc = n_mfmax = n_mfmul = n_mfadd = n_msc = 0;
  rvm_maxpool_bn_relu_nhwc_mx(g_in, g_mx, g_a, g_b, C, H, W, OH, OW, K, K, S, S, PT, PL);
  long bad = 0, untouched = 0, zeros = 0;
  for (long i = 0; i < (long)OH * OW * C; i++) { if (g_ref[i] != g_mx[i]) bad++; if (g_mx[i] == 12345.0f) untouched++; if (g_mx[i] == 0.f) zeros++; }
  long mx = n_mlc + n_mfmax + n_mfmul + n_mfadd + n_msc;
  printf("%-26s C=%-3d %3dx%-3d K%d S%d pad(t%d,l%d) -> %2dx%-2d : %s  bad=%ld untouched=%ld relu-zeros=%ld/%ld  matrix ops=%ld (mlc %ld, mfmax %ld, mfmul %ld, mfadd %ld, msc %ld)\n",
         name, C, H, W, K, S, PT, PL, OH, OW, (bad || untouched) ? "FAIL" : "ok  ", bad, untouched, zeros, (long)OH * OW * C, mx, n_mlc, n_mfmax, n_mfmul, n_mfadd, n_msc);
  return bad || untouched;
}
int main(void) {
  int f = 0;
  f |= run("tiny", 3, 6, 6, 3, 2, 1, 1, 3, 3);
  f |= run("odd channels", 5, 9, 11, 3, 2, 1, 1, 5, 6);
  f |= run("no pad", 17, 8, 8, 3, 1, 0, 0, 6, 6);
  f |= run("2x2 s2", 12, 10, 10, 2, 2, 0, 0, 5, 5);
  f |= run("SAME bottom/right (dnn)", 16, 14, 14, 3, 2, 0, 0, 7, 7);
  f |= run("resnet stem, pad 1", 64, 112, 112, 3, 2, 1, 1, 56, 56);
  f |= run("resnet stem, SAME 0/1", 64, 112, 112, 3, 2, 0, 0, 56, 56);
  printf(f ? "SUMMARY: FAIL\n" : "SUMMARY: ALL PASS\n");
  return f;
}
