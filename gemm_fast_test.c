/* host unit test of rvm_gemm_f16_t against a naive reference, via the functional model emu_matrix.h */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
typedef float f16;
#define RVM_GEMM_ATTR
#define RVM_BARRIER() ((void)0)
#include "emu_matrix.h"
#include "rvm_gemm_fast.h"
int main() {
  int Ms[] = {1, 3, 8, 9, 17, 64, 197}, Ns[] = {1, 7, 8, 15, 16, 17, 33, 64, 100, 768}, Ks[] = {1, 5, 8, 9, 31, 64, 197};
  int bad = 0, n = 0;
  for (int a = 0; a < 7; a++) for (int b = 0; b < 10; b++) for (int c = 0; c < 7; c++) {
    int M = Ms[a], N = Ns[b], K = Ks[c];
    float *A = malloc(M * K * 4), *B = malloc(K * N * 4), *C = malloc(M * N * 4), *R = malloc(M * N * 4);
    for (int i = 0; i < M * K; i++) A[i] = (float)((rand() % 17) - 8) / 8;
    for (int i = 0; i < K * N; i++) B[i] = (float)((rand() % 13) - 6) / 4;
    for (int i = 0; i < M * N; i++) C[i] = -77;
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) { float s = 0; for (int k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j]; R[i * N + j] = s; }
    rvm_gemm_f16_t(A, B, C, M, N, K);
    for (int i = 0; i < M * N; i++) if (fabsf(C[i] - R[i]) > 2e-3f * (1 + fabsf(R[i]))) { bad++; if (bad < 5) printf("BAD M%d N%d K%d idx %d got %f want %f\n", M, N, K, i, C[i], R[i]); break; }
    n++; free(A); free(B); free(C); free(R);
  }
  printf("%d shapes, %d bad (MROWS=%d MCOLS=%d)\n", n, bad, EMU_MROWS, EMU_MCOLS);
  return bad != 0;
}
