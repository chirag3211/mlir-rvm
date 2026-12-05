#ifndef RVM_VMATH_H
#define RVM_VMATH_H
/* RVV (f32, LMUL=1) building blocks for the vectorized elementwise/reduction loops that lower_to_c.py --vectorize emits.
 *
 * Intrinsic spelling: the riscv-stc LLVM (the one that also knows the matrix extension) takes the plain 1.0-style names
 * (vle32_v_f32m1, ...), exactly like the max-pool kernel in rvm_runtime.h.  clang >= 17 only has the __riscv_ prefixed
 * ones; -DRVM_RVV_PREFIXED maps the plain names onto them (used to test the generated code under qemu).
 * Deliberately NOT used: mask intrinsics and reduction intrinsics (their names / argument order changed between the
 * v0.10 and v1.0 intrinsic specs).  select is expressed as vfmax/vfmin/vfsgnj, reductions are done lane-wise.        */
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>

#ifdef RVM_RVV_PREFIXED
#define vsetvl_e32m1 __riscv_vsetvl_e32m1
#define vsetvlmax_e32m1 __riscv_vsetvlmax_e32m1
#define vle32_v_f32m1 __riscv_vle32_v_f32m1
#define vse32_v_f32m1 __riscv_vse32_v_f32m1
#define vlse32_v_f32m1 __riscv_vlse32_v_f32m1
#define vsse32_v_f32m1 __riscv_vsse32_v_f32m1
#define vle16_v_f16mf2 __riscv_vle16_v_f16mf2
#define vse16_v_f16mf2 __riscv_vse16_v_f16mf2
#define vlse16_v_f16mf2 __riscv_vlse16_v_f16mf2
#define vsse16_v_f16mf2 __riscv_vsse16_v_f16mf2
#define vfwcvt_f_f_v_f32m1 __riscv_vfwcvt_f_f_v_f32m1
#define vfncvt_f_f_w_f16mf2 __riscv_vfncvt_f_f_w_f16mf2
#define vfmv_v_f_f32m1 __riscv_vfmv_v_f_f32m1
#define vfmv_f_s_f32m1_f32 __riscv_vfmv_f_s_f32m1_f32
#define vfadd_vv_f32m1 __riscv_vfadd_vv_f32m1
#define vfadd_vf_f32m1 __riscv_vfadd_vf_f32m1
#define vfsub_vv_f32m1 __riscv_vfsub_vv_f32m1
#define vfsub_vf_f32m1 __riscv_vfsub_vf_f32m1
#define vfrsub_vf_f32m1 __riscv_vfrsub_vf_f32m1
#define vfmul_vv_f32m1 __riscv_vfmul_vv_f32m1
#define vfmul_vf_f32m1 __riscv_vfmul_vf_f32m1
#define vfdiv_vv_f32m1 __riscv_vfdiv_vv_f32m1
#define vfdiv_vf_f32m1 __riscv_vfdiv_vf_f32m1
#define vfrdiv_vf_f32m1 __riscv_vfrdiv_vf_f32m1
#define vfmax_vv_f32m1 __riscv_vfmax_vv_f32m1
#define vfmax_vf_f32m1 __riscv_vfmax_vf_f32m1
#define vfmin_vv_f32m1 __riscv_vfmin_vv_f32m1
#define vfmin_vf_f32m1 __riscv_vfmin_vf_f32m1
#define vfsqrt_v_f32m1 __riscv_vfsqrt_v_f32m1
#define vfneg_v_f32m1 __riscv_vfneg_v_f32m1
#define vfabs_v_f32m1 __riscv_vfabs_v_f32m1
#define vfsgnj_vv_f32m1 __riscv_vfsgnj_vv_f32m1
#define vfmacc_vv_f32m1 __riscv_vfmacc_vv_f32m1
#define vfmacc_vf_f32m1 __riscv_vfmacc_vf_f32m1
#define vfnmsac_vf_f32m1 __riscv_vfnmsac_vf_f32m1
#define vfmadd_vv_f32m1 __riscv_vfmadd_vv_f32m1
#define vfcvt_x_f_v_i32m1 __riscv_vfcvt_x_f_v_i32m1
#define vfcvt_f_x_v_f32m1 __riscv_vfcvt_f_x_v_f32m1
#define vsll_vx_i32m1 __riscv_vsll_vx_i32m1
#define vadd_vx_i32m1 __riscv_vadd_vx_i32m1
#define vreinterpret_v_i32m1_f32m1 __riscv_vreinterpret_v_i32m1_f32m1
#endif

typedef vfloat32m1_t rvm_vf;
#define RVM_VLMAX_MAX 512     /* >= VLEN/32 for VLEN <= 16384 */

/* ---- helpers -------------------------------------------------------------------------------------------------- */
static inline rvm_vf rvm_vsplat(float c, size_t vl) { return vfmv_v_f_f32m1(c, vl); }
/* p*r + c  (Horner step) */
static inline rvm_vf rvm_vfma_c(rvm_vf p, rvm_vf r, float c, size_t vl) {
    return vfmadd_vv_f32m1(p, r, vfmv_v_f_f32m1(c, vl), vl);
}

/* ---- exp: same algorithm and constants as rvm_expf (rvm_math.h) ------------------------------------------------- */
static inline rvm_vf rvm_vexp(rvm_vf x, size_t vl) {
    x = vfmax_vf_f32m1(x, -87.0f, vl);
    x = vfmin_vf_f32m1(x, 88.0f, vl);
    rvm_vf t = vfmul_vf_f32m1(x, 1.44269504089f, vl);
    vint32m1_t n = vfcvt_x_f_v_i32m1(t, vl);                    /* round to nearest even */
    rvm_vf nf = vfcvt_f_x_v_f32m1(n, vl);
    rvm_vf r = vfnmsac_vf_f32m1(x, 0.693145751953125f, nf, vl);  /* x - n*ln2_hi */
    r = vfnmsac_vf_f32m1(r, 1.428606765330187e-6f, nf, vl);      /*   - n*ln2_lo */
    rvm_vf p = rvm_vsplat(1.0f / 5040, vl);
    p = rvm_vfma_c(p, r, 1.0f / 720, vl);
    p = rvm_vfma_c(p, r, 1.0f / 120, vl);
    p = rvm_vfma_c(p, r, 1.0f / 24, vl);
    p = rvm_vfma_c(p, r, 1.0f / 6, vl);
    p = rvm_vfma_c(p, r, 0.5f, vl);
    p = rvm_vfma_c(p, r, 1.0f, vl);
    p = rvm_vfma_c(p, r, 1.0f, vl);
    vint32m1_t e = vsll_vx_i32m1(vadd_vx_i32m1(n, 127, vl), 23, vl);   /* 2^n */
    return vfmul_vv_f32m1(p, vreinterpret_v_i32m1_f32m1(e), vl);
}

/* ---- erf: Abramowitz-Stegun 7.1.26 (|err| ~ 1.5e-7), sign restored with vfsgnj (no masks) --------------------------- */
static inline rvm_vf rvm_verf(rvm_vf x, size_t vl) {
    rvm_vf a = vfabs_v_f32m1(x, vl);
    rvm_vf t = vfrdiv_vf_f32m1(vfadd_vf_f32m1(vfmul_vf_f32m1(a, 0.3275911f, vl), 1.0f, vl), 1.0f, vl);
    rvm_vf p = rvm_vsplat(1.061405429f, vl);
    p = rvm_vfma_c(p, t, -1.453152027f, vl);
    p = rvm_vfma_c(p, t, 1.421413741f, vl);
    p = rvm_vfma_c(p, t, -0.284496736f, vl);
    p = rvm_vfma_c(p, t, 0.254829592f, vl);
    p = vfmul_vv_f32m1(p, t, vl);
    rvm_vf ex = rvm_vexp(vfneg_v_f32m1(vfmul_vv_f32m1(a, a, vl), vl), vl);
    rvm_vf y = vfrsub_vf_f32m1(vfmul_vv_f32m1(p, ex, vl), 1.0f, vl);   /* 1 - p*exp(-a^2) */
    return vfsgnj_vv_f32m1(y, x, vl);
}

/* ---- tanh = sign(x) * (1 - 2/(exp(2|x|)+1)) ---------------------------------------------------------------------- */
static inline rvm_vf rvm_vtanh(rvm_vf x, size_t vl) {
    rvm_vf a = vfmin_vf_f32m1(vfabs_v_f32m1(x, vl), 9.0f, vl);
    rvm_vf e = rvm_vexp(vfmul_vf_f32m1(a, 2.0f, vl), vl);
    rvm_vf y = vfrsub_vf_f32m1(vfrdiv_vf_f32m1(vfadd_vf_f32m1(e, 1.0f, vl), 2.0f, vl), 1.0f, vl);
    return vfsgnj_vv_f32m1(y, x, vl);
}

static inline rvm_vf rvm_vrsqrt(rvm_vf x, size_t vl) { return vfrdiv_vf_f32m1(vfsqrt_v_f32m1(x, vl), 1.0f, vl); }
#endif
