#ifndef _COMMON_H_
#define _COMMON_H_

#ifndef TYPE
#define TYPE float
#endif

// One layer: C (M x N) = A (M x K) x B (K x N), all row-major.
typedef struct {
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
