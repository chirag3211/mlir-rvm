/* tile_probe.c -- prints the tile sizes the matrix unit grants in the call orders used by rvm_gemm_f16 and rvm_gemm_f16_t.
 * Diagnostic for "the fast kernel executed twice as many (half-width) tiles". Output is plain integers. */
#define RVM_MAX_A 2359296
#define RVM_MAX_B 2048000
#define RVM_MAX_C 802816
#include "rvm_runtime.h"

int main(void) {
  int a, b, c, d, e, f, g, h, i2, j2;
  /* 1: very first call, whatever the reset state is */
  a = msettilen(1000);
  /* 2: old kernel order: FP16 -> tilem, FP32 -> tilen, FP16 -> tilek */
  SET_MBA0_FP16(); b = msettilem(1000);
  SET_MBA0_FP32(); c = msettilen(1000);
  SET_MBA0_FP16(); d = msettilek(1000);
  /* 3: tilen under each mode */
  SET_MBA0_FP16(); e = msettilen(1000);
  SET_MBA0_FP32(); f = msettilen(1000);
  SET_MBA0_FP16_FP32(); g = msettilen(1000);
  SET_MBA0_FP32_FP16(); h = msettilen(1000);
  /* 4: does tilen depend on tilem / tilek? */
  SET_MBA0_FP16(); i2 = msettilem(3);
  SET_MBA0_FP32(); j2 = msettilen(1000);
  printf("first msettilen(1000)            = %d\n", a);
  printf("FP16 tilem=%d  FP32 tilen=%d  FP16 tilek=%d\n", b, c, d);
  printf("tilen under FP16=%d FP32=%d FP16_FP32=%d FP32_FP16=%d\n", e, f, g, h);
  printf("after tilem(3)->%d : FP32 tilen=%d\n", i2, j2);
  /* 5: tilen after a different tilek, and tilek after tilen */
  SET_MBA0_FP16(); int k1 = msettilek(2);
  SET_MBA0_FP32(); int k2 = msettilen(1000);
  printf("after tilek(2)->%d : FP32 tilen=%d\n", k1, k2);
  /* 6: is the granted tile kept across mode switches? issue tilen=1000 under FP32, switch, ask for 1000 under FP32 again */
  SET_MBA0_FP32(); int n1 = msettilen(5);
  SET_MBA0_FP16(); SET_MBA0_FP16_FP32(); SET_MBA0_FP32_FP16(); SET_MBA0_FP16();
  SET_MBA0_FP32(); int n2 = msettilen(1000);
  printf("tilen(5)->%d, mode churn, tilen(1000)->%d\n", n1, n2);
  return 0;
}
