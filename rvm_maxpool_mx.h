#ifndef RVM_MAXPOOL_MX_H
#define RVM_MAXPOOL_MX_H
/* Matrix-unit-only maxpool + folded BN + ReLU on fp16 NHWC data: NO RVV, NO scalar fp16 math.
 * Drop-in replacement for rvm_maxpool_bn_relu_nhwc (same arguments). Uses only operations that
 * rvm_conv_unfold_epi already uses: mlc (strided tile load), mfmax, mfmul, mfadd, msc.
 *
 * A tile = tm consecutive output pixels of ONE output row x tn channels. For tap (r,s) the tile rows are input
 * pixels SW apart, so one mlc with row stride SW*C*2 bytes fetches the whole tap; mfmax folds the taps.
 * Border handling (replaces the -inf pad): windows are clamped. Interior output columns (all KW taps in range)
 * are tiled together; the few border columns are done one pixel per tile with the tap range clamped.
 * The first valid tap initialises the running max, so no -inf / -65500 constant is needed. */

static void rvm_mx_pool_seg(const f16 *in, f16 *out, const f16 *alpha, const f16 *beta, int C, int W, int OW,
                            int SW, int PL, int h0, int r0, int r1, int s0, int s1, int oh, int ow_a, int ow_b) {
  const long ds = sizeof(f16), rs = (long)SW * C * ds, os = (long)C * ds;
  int tm = 0, tn = 0;
  for (int ow = ow_a; ow < ow_b; ow += tm) {
    SET_MBA0_FP16();
    tm = msettilem(ow_b - ow);
    for (int c = 0; c < C; c += tn) {
      tn = msettilen(C - c);
      mfloat16_t malpha = mlc_m(alpha + c, 0);          /* row stride 0: first row replicated by the load */
      mfloat16_t mbeta = mlc_m(beta + c, 0);
      mfloat16_t zero = mlc_m(rvm_zero_row, 0);
      mfloat16_t m = mlc_m(in + ((long)(h0 + r0) * W + (long)ow * SW - PL + s0) * C + c, rs);   /* first valid tap */
      for (int r = r0; r < r1; r++)
        for (int s = s0; s < s1; s++) {
          if (r == r0 && s == s0) continue;
          mfloat16_t t = mlc_m(in + ((long)(h0 + r) * W + (long)ow * SW - PL + s) * C + c, rs);
          m = mfmax_mm(m, t);
        }
      m = mfmul_mm(m, malpha);
      m = mfadd_mm(m, mbeta);
      m = mfmax_mm(m, zero);
      msc_m(m, out + ((long)oh * OW + ow) * C + c, os);
    }
  }
}

static void rvm_mx_pool_core(const f16 *in, f16 *out, const f16 *alpha, const f16 *beta, int C, int H, int W,
                             int OH, int OW, int KH, int KW, int SH, int SW, int PT, int PL) {
  int owlo = (PL + SW - 1) / SW;                                        /* first column with all KW taps in range */
  int owhi = (W + PL - KW) >= 0 ? (W + PL - KW) / SW + 1 : 0;           /* one past the last such column */
  if (owhi > OW) owhi = OW;
  if (owlo > owhi) owlo = owhi;
  for (int oh = 0; oh < OH; oh++) {
    const int h0 = oh * SH - PT;
    const int r0 = h0 < 0 ? -h0 : 0, r1 = (H - h0 < KH) ? H - h0 : KH;
    rvm_mx_pool_seg(in, out, alpha, beta, C, W, OW, SW, PL, h0, r0, r1, 0, KW, oh, owlo, owhi);
    for (int pass = 0; pass < 2; pass++)
      for (int ow = pass ? owhi : 0; ow < (pass ? OW : owlo); ow++) {
        const int w0 = ow * SW - PL, s0 = w0 < 0 ? -w0 : 0, s1 = (W - w0 < KW) ? W - w0 : KW;
        rvm_mx_pool_seg(in, out, alpha, beta, C, W, OW, SW, PL, h0, r0, r1, s0, s1, oh, ow, ow + 1);
      }
  }
}

static void rvm_maxpool_bn_relu_nhwc_mx(const f16 *in, f16 *out, const rvm_w16 *alpha, const rvm_w16 *beta,
                                        int C, int H, int W, int OH, int OW, int KH, int KW, int SH, int SW,
                                        int PT, int PL) {
#ifdef HOST
  for (int c = 0; c < C; c++) { rvm_tmpB[c] = (f16)(float)alpha[c]; rvm_tmpB[C + c] = (f16)(float)beta[c]; }
  rvm_mx_pool_core(in, out, rvm_tmpB, rvm_tmpB + C, C, H, W, OH, OW, KH, KW, SH, SW, PT, PL);
#else
  rvm_mx_pool_core(in, out, (const f16 *)alpha, (const f16 *)beta, C, H, W, OH, OW, KH, KW, SH, SW, PT, PL);
#endif
}
#endif
