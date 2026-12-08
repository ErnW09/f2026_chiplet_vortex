#ifndef _COMMON_H_
#define _COMMON_H_

#ifndef TYPE
#define TYPE float
#endif

// Triangular product C (n x n) = A x B. by_col = 0: A is lower triangular, so
// output row r sums over r + 1 terms. by_col = 1: B is upper triangular, so
// output column c sums over c + 1 terms.
typedef struct {
  uint32_t size;
  uint32_t by_col;
  uint64_t A_addr;
  uint64_t B_addr;
  uint64_t C_addr;
} kernel_arg_t;

#endif
