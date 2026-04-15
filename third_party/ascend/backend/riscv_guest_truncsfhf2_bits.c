#include <stdint.h>

static uint32_t round_shift_right(uint32_t value, unsigned shift) {
  if (shift == 0) {
    return value;
  }
  uint32_t result = value >> shift;
  uint32_t remainder = value & ((1u << shift) - 1u);
  uint32_t halfway = 1u << (shift - 1u);
  if (remainder > halfway || (remainder == halfway && (result & 1u))) {
    result += 1u;
  }
  return result;
}

uint32_t __triton_riscv_truncsfhf2_bits(uint32_t fbits) {
  uint32_t sign = (fbits >> 16) & 0x8000u;
  uint32_t exp = (fbits >> 23) & 0xffu;
  uint32_t frac = fbits & 0x7fffffu;

  if (exp == 0xffu) {
    if (frac == 0) {
      return sign | 0x7c00u;
    }
    uint32_t payload = frac >> 13;
    if (payload == 0) {
      payload = 1;
    }
    return sign | 0x7c00u | payload;
  }

  int32_t half_exp = (int32_t)exp - 127 + 15;
  if (half_exp >= 31) {
    return sign | 0x7c00u;
  }
  if (half_exp <= 0) {
    if (half_exp < -10) {
      return sign;
    }
    uint32_t mant = frac | 0x800000u;
    uint32_t rounded = round_shift_right(mant, (unsigned)(14 - half_exp));
    return sign | rounded;
  }

  uint32_t rounded = round_shift_right(frac, 13);
  if (rounded == 0x400u) {
    half_exp += 1;
    rounded = 0;
    if (half_exp >= 31) {
      return sign | 0x7c00u;
    }
  }
  return sign | ((uint32_t)half_exp << 10) | (rounded & 0x03ffu);
}
