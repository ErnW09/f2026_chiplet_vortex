#ifndef _COMMON_H_
#define _COMMON_H_

#ifndef TYPE
#define TYPE float
#endif

// Grouped GEMM, one launch: for each expert e, Y_e (T_e x N) = X_e (T_e x K) x
// W_e (K x N), where X_e gathers the T_e tokens routed to e. Rows of Y are in
// expert order: expert e owns rows [offsets[e], offsets[e+1]), and row r reads
// token tokens[r]. W is packed by tile: the K x tile_n block of (expert e,
// N-tile t) is contiguous, at ((e * num_tiles + t) * K) * tile_n.
//
// CTA (x, y, z) handles expert z * gridDim.x + x and N-tile y for every one of
// the expert's tokens, so its work grows with the expert's token count.
typedef struct {
  uint32_t K;
  uint32_t N;
  uint32_t tile_n;
  uint32_t pad;
  uint64_t offsets_addr;
  uint64_t tokens_addr;
  uint64_t X_addr;
  uint64_t W_addr;
  uint64_t Y_addr;
} kernel_arg_t;

#endif
