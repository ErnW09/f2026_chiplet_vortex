// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstdint>
#include <deque>
#include <vector>
#include "types.h"
#include "VX_types.h"

namespace vortex {

class DispatchTable;

struct kmu_req_t {
  uint64_t PC;
  uint64_t entry;
  uint64_t param;
  uint32_t cta_id;
  uint32_t block_idx[3];
  uint32_t block_dim[3];
  uint32_t grid_dim[3];
  uint32_t lmem_size;
  uint32_t block_size;
  uint32_t warp_step[3];
  uint32_t cluster_dim[3];
  bool     is_first_of_cluster;
  // Launch identity: bumped on every start(), so consecutive launches of the
  // same kernel are still distinct contexts.
  uint8_t  ctx_id;
};

// Kernel Management Unit. Holds the in-flight kernel descriptor, walks the
// grid, and pushes one CTA per cycle onto a ready core's launch lane.
class Kmu : public SimObject<Kmu> {
public:
  // Per-core launch lanes. Each lane is bound to a registered boundary stage
  // feeding the core dispatcher's endpoint; readiness is the lane's local
  // full() view — the KMU never reads a consumer's state.
  std::vector<SimChannel<kmu_req_t>> bus_out;

  // Per-core credit returns: the dispatcher sends one message per admitted
  // CTA. Dispatch is additionally gated on the in-flight count so pacing
  // rests on explicit slot accounting, not on transport back-pressure.
  std::vector<SimChannel<uint8_t>> credit_in;

  // Per-core completion returns (VX_CFG_KERNEL_BOUNDARY): one message per CTA
  // whose last warp has retired, separate from the admission credit. The
  // payload is the retire cycle, kept for reporting only.
  std::vector<SimChannel<uint64_t>> done_in;

  // Each core's launch buffer holds VX_CFG_KMU_LAUNCH_CREDITS CTAs it has not
  // yet admitted (2 in stock Vortex). A deeper buffer hides a longer control
  // link (VX_CFG_KMU_LINK_LATENCY), but commits work to a busy core early and
  // keeps it from a core that frees a slot sooner.
  static constexpr uint32_t LAUNCH_CREDITS = VX_CFG_KMU_LAUNCH_CREDITS;
  static_assert(LAUNCH_CREDITS >= 1, "a core needs at least one launch credit");

  // chiplet_id / num_chiplets matter only when VX_CFG_CHIPLET_DISPATCH != 0.
  // Modes 1 and 2: the KMU walks the whole grid but issues only the CTA
  // groups its chiplet owns. Mode 4: it issues its chiplet's entries of the
  // dispatch table. Mode 3: the one central KMU's lanes are split evenly
  // among num_chiplets, in order (see VX_config.toml).
  Kmu(const SimContext& ctx, const char* name, uint32_t num_cores,
      uint32_t chiplet_id = 0, uint32_t num_chiplets = 1);

  void dcr_write(uint32_t addr, uint32_t value);

  // The dispatch table for the next start(), and that launch's index (mode 4,
  // and mode 3 with VX_CFG_REBALANCE_BASE=2). Host context, like dcr_write.
  void set_table(DispatchTable* table, uint32_t launch) {
    table_  = table;
    launch_ = launch;
  }

  // Called by ProcessorImpl::run() to arm a kernel launch (host context,
  // between cycles).
  void start();

  // True while CTAs remain to be issued.
  bool running() const { return running_; }

  // A grid-less launch is a delegated draw launch: the KMU walks no CTAs and
  // the processor forwards the frame kick to the raster engines.
  bool launch_delegated() const {
    return !(grid_dim_[0] && grid_dim_[1] && grid_dim_[2]);
  }

  // Program image base PC (KMU STARTUP_ADDR) — where every warp begins
  // executing (__vx_cta_entry). Persists across reset; the Fragment Work
  // Distributor reuses it as the launch PC for injected fragment warps.
  uint64_t startup_pc() const { return PC_; }

  // CTAs this KMU issued in the current launch (per-chiplet check).
  uint64_t issued() const { return issued_; }

  // Mode 3, current launch: CTAs issued to each chiplet's cores, and how many
  // of those came from another chiplet's share.
  const std::vector<uint64_t>& chiplet_ctas() const { return chiplet_ctas_; }
  const std::vector<uint64_t>& chiplet_stolen() const { return chiplet_stolen_; }
  // Table modes, current launch: the section's entries and how many of them
  // name a core (all chiplets).
  uint32_t table_entries() const { return table_entries_; }
  uint32_t table_pinned() const { return table_pinned_; }
  // Kernel-boundary accounting for the current launch, counted only with
  // VX_CFG_KERNEL_BOUNDARY: credits and completions received (in total and
  // per lane), the latest retire cycle reported, and whether, and from which
  // cycle, this KMU has finished: its share of the grid issued and every CTA
  // it issued reported complete.
  uint64_t credits_received() const { return credits_rcvd_; }
  uint64_t completed() const { return completed_; }
  uint64_t completed(uint32_t lane) const { return completed_lane_.at(lane); }
  uint64_t last_retire() const { return last_retire_; }
  bool finished() const { return finished_; }
  uint64_t finish_cycle() const { return finish_cycle_; }

protected:
  void on_reset();
  void on_tick();

private:
  // Fill *req with the next CTA for `core_id`; false when the grid is
  // exhausted. The caller steers: a locked cluster's members all target the
  // owning core.
  bool next_cta(kmu_req_t* req, uint32_t core_id);

  // Step the grid walk past one CTA. Returns true when that CTA completed a
  // cluster group (group_idx_ has then moved on). Clears running_ at the end
  // of the grid.
  bool advance();

  // Does this chiplet own CTA group `g`? Always true outside modes 1 and 2.
  bool owns(uint32_t g) const;

  // Mode 3: choose the target lane and the CTA group, and issue one CTA.
  void tick_rebalance();

  // Mode 3: take the next CTA group for lane `lane` of chiplet k (its own
  // share first, else the end of the fullest pool). False when there is none.
  bool take_group(uint32_t k, uint32_t lane, uint32_t* g, uint32_t* owner);

  // Mode 4: issue the next table entry to a ready lane of this chiplet.
  void tick_table();

  // Build this launch's shares (mode 3) or queues (mode 4).
  void load_shares();

  // Point the walk at the start of CTA group g (random access).
  void seek_group(uint32_t g);
  void clear_boundary_stats();

  uint64_t PC_;
  uint64_t entry_;
  uint64_t param_;
  uint32_t block_dim_[3];
  uint32_t grid_dim_[3];
  uint32_t lmem_size_;
  uint32_t block_size_;
  uint32_t warp_step_[3];
  uint32_t cluster_dim_[3];
  bool     running_;
  uint32_t cta_id_;
  // Round-robin pointer over launch lanes; advances past the granted core
  // when a message (cluster or standalone CTA) completes.
  uint32_t rr_ptr_;
  uint8_t  ctx_id_;
  uint32_t chiplet_id_;
  uint32_t num_chiplets_;
  // Index of the CTA group (cluster) the walk is on, and the grid's total.
  uint32_t group_idx_;
  uint32_t total_groups_;
  uint64_t issued_;
  // Nested counter: group_origin advances by cluster_dim per axis;
  // intra_offset walks within the cluster.
  uint32_t group_origin_[3];
  uint32_t intra_offset_[3];
  // Cluster ownership: a cluster's members are reserved for whichever core took
  // its first CTA, so they cannot be distributed apart.
  bool     cluster_locked_;
  uint32_t cluster_core_;
  // CTAs sent but not yet admitted by each core's dispatcher.
  std::vector<uint32_t> inflight_;
  // Mode 3. Chiplet k's share is the list share_[k] of CTA groups in issue
  // order; its last pool_size entries may be stolen. The owner takes its own
  // entries from the front, a lane its pinned entries first (own_pin_[k][lane]
  // and own_any_[k] hold positions in issue order); thieves take from the end,
  // below steal_end. An entry is issued once (share_done_).
  std::vector<std::vector<uint32_t>> share_;
  std::vector<std::vector<uint8_t>> share_done_;
  std::vector<std::vector<std::deque<uint32_t>>> own_pin_;
  std::vector<std::deque<uint32_t>> own_any_;
  std::vector<uint32_t> share_left_;
  std::vector<uint32_t> pool_size_;
  std::vector<uint32_t> steal_end_;
  // Two-level round-robin: over chiplets, then over each chiplet's lanes.
  uint32_t rr_chiplet_;
  std::vector<uint32_t> rr_lane_;
  // Owner of the group being issued, and the groups issued so far.
  uint32_t group_owner_;
  uint32_t groups_issued_;
  std::vector<uint64_t> chiplet_ctas_;
  std::vector<uint64_t> chiplet_stolen_;
  // Table modes: the table and this launch's index; mode 4's per-lane queues
  // of pinned groups and its queue of groups for any core, in table order.
  DispatchTable* table_;
  uint32_t launch_;
  uint32_t table_entries_;
  uint32_t table_pinned_;
  std::vector<std::deque<uint32_t>> pin_q_;
  std::deque<uint32_t> any_q_;
  uint32_t table_groups_;
  uint64_t credits_rcvd_;
  uint64_t completed_;
  std::vector<uint64_t> completed_lane_;
  uint64_t last_retire_;
  bool     finished_;
  uint64_t finish_cycle_;

  friend class SimObject<Kmu>;
};

} // namespace vortex
