#include <stdint.h>

uint32_t __triton_riscv_extendhfsf2_bits(uint16_t hbits) {
  uint32_t sign = ((uint32_t)(hbits & 0x8000u)) << 16;
  uint32_t exp = (hbits >> 10) & 0x1fu;
  uint32_t frac = hbits & 0x03ffu;

  if (exp == 0) {
    if (frac == 0) {
      return sign;
    }
    exp = 1;
    while ((frac & 0x0400u) == 0) {
      frac <<= 1;
      exp -= 1;
    }
    frac &= 0x03ffu;
    return sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
  }
  if (exp == 0x1fu) {
    return sign | 0x7f800000u | (frac << 13);
  }
  return sign | ((exp + (127u - 15u)) << 23) | (frac << 13);
}
