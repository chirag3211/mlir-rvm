#ifndef RVM_GEMM_FAST_H
#define RVM_GEMM_FAST_H
/* rvm_gemm_f16_t : C[MxN] = A[MxK] * B[KxN]   (fp16 in / fp32 accumulate / fp16 out, same maths as rvm_gemm_f16)
 *
 * Opt-in (-DRVM_GEMM_FAST, set by run_model.sh for the transformer models only; ResNet builds never see this file's code).
 * Differences from rvm_gemm_f16:
 *   - two C tiles side by side (j, j+tn) share one A tile per k step:  3 tile loads + 2 mfwma instead of 4 + 2, and the
 *     mode switches (msettypei/hi) are paid once per TWO mfwma instead of once per mfwma.
 *     Only used while both tiles are full width (N - j >= 2*tnmax), so tilen is identical for both and needs no re-set.
 *   - all address arithmetic is strength-reduced to pointer increments (no per-iteration i*K+k / k*N+j multiplies).
 * The remaining (narrow) column tile and everything else follows the original sequence exactly.
 * Needs: f16, RVM_BARRIER, the SET_MBA0_* macros and mla_m / mlb_m / mfwma_mm / mfncvt_f_fw_m / msc_m / mfsub_mm /
 *        msettile{m,n,k}, i.e. matrix_intrinsic.h on the target or emu_matrix.h on the host (used by the unit test).   */
static RVM_GEMM_ATTR void rvm_gemm_f16_t(f16 *A, f16 *B, f16 *C, int M, int N, int K) {
  const long ds = sizeof(f16);
  const long sA = (long)K * ds, sB = (long)N * ds, sC = (long)N * ds;
  int tm = 0, tn = 0, tk = 0;
  RVM_BARRIER();
  /* Widest C tile.  Measured on spike (tile_probe): msettilen grants 8 under FP16 / FP16_FP32 but only 4 under FP32, and the
   * original kernel's tiles are evidently 8 wide (its instruction counts), i.e. ask under the 16-bit mode, as the loads and
   * the widening mfwma run in it.  (Asking under FP32 gave half-width tiles: 2x the mfwma/msce count, no gain.) */
  SET_MBA0_FP16();
  const int tnmax = msettilen(N);
  for (int i = 0; i < M; i += tm) {
    SET_MBA0_FP16();
    tm = msettilem(M - i);
    const f16 *Ai = A + (long)i * K;
    f16 *Ci = C + (long)i * N;
    int j = 0;
    for (; j + 2 * tnmax <= N; j += 2 * tnmax) {
      SET_MBA0_FP16();
      tn = msettilen(N - j);                       /* == tnmax */
      mfloat32_t acc0, acc1;
      acc0 = mfsub_mm(acc0, acc0);
      acc1 = mfsub_mm(acc1, acc1);
      const f16 *pa = Ai;
      const f16 *pb0 = B + j;
      const f16 *pb1 = B + j + tn;
      /* full-size k tiles: tilek is set ONCE (it survives the mode switches, like tilem / tilen do), the loop has a fixed
       * trip count and fixed pointer strides; only the ragged last step (K % tk) re-issues msettilek. */
      SET_MBA0_FP16();
      tk = msettilek(K);
      const int nk = K / tk, rem = K - nk * tk;
      const long dB = (long)tk * N;                /* elements */
      for (int q = nk; q > 0; q--) {
        SET_MBA0_FP16();
        mfloat16_t a = mla_m(pa, sA);
        mfloat16_t b0 = mlb_m(pb0, sB);
        mfloat16_t b1 = mlb_m(pb1, sB);
        SET_MBA0_FP16_FP32();
        acc0 = mfwma_mm(acc0, a, b0);
        acc1 = mfwma_mm(acc1, a, b1);
        pa += tk;
        pb0 += dB;
        pb1 += dB;
      }
      if (rem) {
        SET_MBA0_FP16();
        tk = msettilek(rem);
        mfloat16_t a = mla_m(pa, sA);
        mfloat16_t b0 = mlb_m(pb0, sB);
        mfloat16_t b1 = mlb_m(pb1, sB);
        SET_MBA0_FP16_FP32();
        acc0 = mfwma_mm(acc0, a, b0);
        acc1 = mfwma_mm(acc1, a, b1);
      }
      SET_MBA0_FP32_FP16();
      mfloat16_t d0 = mfncvt_f_fw_m(acc0);
      mfloat16_t d1 = mfncvt_f_fw_m(acc1);
      SET_MBA0_FP16();
      msc_m(d0, Ci + j, sC);
      msc_m(d1, Ci + j + tn, sC);
      __asm__ volatile("" ::: "memory");
    }
    for (; j < N; j += tn) {                       /* remaining tile(s): original sequence */
      SET_MBA0_FP32();
      tn = msettilen(N - j);
      mfloat32_t acc;
      acc = mfsub_mm(acc, acc);
      const f16 *pa = Ai;
      const f16 *pb = B + j;
      for (int k = 0; k < K; k += tk) {
        SET_MBA0_FP16();
        tk = msettilek(K - k);
        mfloat16_t a = mla_m(pa, sA);
        mfloat16_t b = mlb_m(pb, sB);
        SET_MBA0_FP16_FP32();
        acc = mfwma_mm(acc, a, b);
        pa += tk;
        pb += (long)tk * N;
      }
      SET_MBA0_FP32_FP16();
      mfloat16_t d = mfncvt_f_fw_m(acc);
      SET_MBA0_FP16();
      msc_m(d, Ci + j, sC);
      __asm__ volatile("" ::: "memory");
    }
  }
  RVM_BARRIER();
}
#endif
