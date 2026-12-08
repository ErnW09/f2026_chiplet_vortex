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

#include "kmu.h"
#include "dispatch_table.h"
#include <cassert>
#include <algorithm>

using namespace vortex;

static_assert(VX_CFG_CHIPLET_DISPATCH >= 0 && VX_CFG_CHIPLET_DISPATCH <= 4,
              "VX_CFG_CHIPLET_DISPATCH must be 0, 1, 2, 3 or 4");
static_assert(VX_CFG_REBALANCE_BASE >= 0 && VX_CFG_REBALANCE_BASE <= 2,
              "VX_CFG_REBALANCE_BASE must be 0, 1 or 2");
static_assert(VX_CFG_REBALANCE_POOL >= 0 && VX_CFG_REBALANCE_POOL <= 100,
              "VX_CFG_REBALANCE_POOL is a percentage");

// Balanced contiguous split: chiplet k of C owns groups
// [floor(k*G/C), floor((k+1)*G/C)), so share sizes differ by at most one.
static uint32_t contiguous_begin(uint32_t k, uint32_t num_groups, uint32_t num_chiplets) {
  return uint32_t((uint64_t(k) * num_groups) / num_chiplets);
}

Kmu::Kmu(const SimContext& ctx, const char* name, uint32_t num_cores,
         uint32_t chiplet_id, uint32_t num_chiplets)
  : SimObject<Kmu>(ctx, name)
  , bus_out(num_cores, this)
  // Room for every outstanding credit, so a long control link never holds a
  // credit back on the core side.
  , credit_in(num_cores, SimChannel<uint8_t>(this, LAUNCH_CREDITS))
  , done_in(num_cores, SimChannel<uint64_t>(this))
  , PC_(0)
  , entry_(0)
  , param_(0)
  , lmem_size_(0)
  , block_size_(0)
  , running_(false)
  , cta_id_(0)
  , rr_ptr_(0)
  , ctx_id_(0)
  , chiplet_id_(chiplet_id)
  , num_chiplets_(num_chiplets)
  , group_idx_(0)
  , total_groups_(0)
  , issued_(0)
  , cluster_locked_(false)
  , cluster_core_(0)
  , inflight_(num_cores, 0)
  , share_(num_chiplets)
  , share_done_(num_chiplets)
  , own_pin_(num_chiplets)
  , own_any_(num_chiplets)
  , share_left_(num_chiplets, 0)
  , pool_size_(num_chiplets, 0)
  , steal_end_(num_chiplets, 0)
  , rr_chiplet_(0)
  , rr_lane_(num_chiplets, 0)
  , group_owner_(0)
  , groups_issued_(0)
  , chiplet_ctas_(num_chiplets, 0)
  , chiplet_stolen_(num_chiplets, 0)
  , table_(nullptr)
  , launch_(0)
  , table_entries_(0)
  , table_pinned_(0)
  , pin_q_(num_cores)
  , table_groups_(0)
  , credits_rcvd_(0)
  , completed_(0)
  , completed_lane_(num_cores, 0)
  , last_retire_(0)
  , finished_(false)
  , finish_cycle_(0)
{
  assert(num_chiplets != 0);
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 3) {
    // Mode 3 splits the central KMU's lanes evenly among the chiplets. A
    // local-view KMU (modes 1 and 2) has only its own cluster's lanes, and
    // mode 0 does not split them, so the rule does not apply there.
    assert((num_cores % num_chiplets) == 0);
  }
  block_dim_[0]    = block_dim_[1]    = block_dim_[2]    = 1;
  grid_dim_[0]     = grid_dim_[1]     = grid_dim_[2]     = 1;
  cluster_dim_[0]  = cluster_dim_[1]  = cluster_dim_[2]  = 1;
  warp_step_[0]    = warp_step_[1]    = warp_step_[2]    = 1;
  group_origin_[0] = group_origin_[1] = group_origin_[2] = 0;
  intra_offset_[0] = intra_offset_[1] = intra_offset_[2] = 0;
}

void Kmu::on_reset() {
  // Reset only the per-run progression state. The kernel descriptor (PC,
  // param, dims, block_size, lmem_size, warp_step, cluster_dim) is set
  // by dcr_write() before run() and must persist across
  // SimPlatform::on_reset().
  // ctx_id_ is excluded: it is what distinguishes one launch from the next, so
  // re-zeroing it here would pin it to the same value on every launch and
  // destroy the distinction. It is free-running from device reset, and
  // zero-initialized at construction.
  running_         = false;
  cta_id_          = 0;
  group_idx_       = 0;
  issued_          = 0;
  rr_ptr_          = 0;
  cluster_locked_  = false;
  cluster_core_    = 0;
  group_origin_[0] = group_origin_[1] = group_origin_[2] = 0;
  intra_offset_[0] = intra_offset_[1] = intra_offset_[2] = 0;
  inflight_.assign(inflight_.size(), 0);
  share_left_.assign(share_left_.size(), 0);
  steal_end_.assign(steal_end_.size(), 0);
  rr_chiplet_      = 0;
  rr_lane_.assign(rr_lane_.size(), 0);
  group_owner_     = 0;
  groups_issued_   = 0;
  this->clear_boundary_stats();
}

void Kmu::clear_boundary_stats() {
  credits_rcvd_ = 0;
  completed_    = 0;
  completed_lane_.assign(completed_lane_.size(), 0);
  last_retire_  = 0;
  finished_     = false;
  finish_cycle_ = 0;
}

void Kmu::dcr_write(uint32_t addr, uint32_t value) {
  switch (addr) {
  case VX_DCR_KMU_STARTUP_ADDR0: PC_    = (PC_    & ~uint64_t(0xFFFFFFFF)) | value; break;
  case VX_DCR_KMU_STARTUP_ADDR1: PC_    = (PC_    &  uint64_t(0xFFFFFFFF)) | (uint64_t(value) << 32); break;
  case VX_DCR_KMU_KERNEL_ENTRY0: entry_ = (entry_ & ~uint64_t(0xFFFFFFFF)) | value; break;
  case VX_DCR_KMU_KERNEL_ENTRY1: entry_ = (entry_ &  uint64_t(0xFFFFFFFF)) | (uint64_t(value) << 32); break;
  case VX_DCR_KMU_STARTUP_ARG0:  param_ = (param_ & ~uint64_t(0xFFFFFFFF)) | value; break;
  case VX_DCR_KMU_STARTUP_ARG1:  param_ = (param_ &  uint64_t(0xFFFFFFFF)) | (uint64_t(value) << 32); break;
  case VX_DCR_KMU_BLOCK_DIM_X:   block_dim_[0] = value; break;
  case VX_DCR_KMU_BLOCK_DIM_Y:   block_dim_[1] = value; break;
  case VX_DCR_KMU_BLOCK_DIM_Z:   block_dim_[2] = value; break;
  case VX_DCR_KMU_GRID_DIM_X:    grid_dim_[0]  = value; break;
  case VX_DCR_KMU_GRID_DIM_Y:    grid_dim_[1]  = value; break;
  case VX_DCR_KMU_GRID_DIM_Z:    grid_dim_[2]  = value; break;
  case VX_DCR_KMU_LMEM_SIZE:     lmem_size_    = value; break;
  case VX_DCR_KMU_BLOCK_SIZE:    block_size_   = value; break;
  case VX_DCR_KMU_WARP_STEP_X:   warp_step_[0] = value; break;
  case VX_DCR_KMU_WARP_STEP_Y:   warp_step_[1] = value; break;
  case VX_DCR_KMU_WARP_STEP_Z:   warp_step_[2] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_X: cluster_dim_[0] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_Y: cluster_dim_[1] = value; break;
  case VX_DCR_KMU_CLUSTER_DIM_Z: cluster_dim_[2] = value; break;
  default: break;
  }
}

void Kmu::start() {
  running_ = (block_size_ > 0)
           && (grid_dim_[0] > 0)
           && (grid_dim_[1] > 0)
           && (grid_dim_[2] > 0)
           && (cluster_dim_[0] > 0)
           && (cluster_dim_[1] > 0)
           && (cluster_dim_[2] > 0);
  ctx_id_ += 1;
  cluster_locked_ = false;
  this->clear_boundary_stats();
  if (running_) {
    cta_id_          = 0;
    group_idx_       = 0;
    issued_          = 0;
    total_groups_    = (grid_dim_[0] / cluster_dim_[0])
                     * (grid_dim_[1] / cluster_dim_[1])
                     * (grid_dim_[2] / cluster_dim_[2]);
    group_origin_[0] = group_origin_[1] = group_origin_[2] = 0;
    intra_offset_[0] = intra_offset_[1] = intra_offset_[2] = 0;
    if constexpr (VX_CFG_CHIPLET_DISPATCH == 3 || VX_CFG_CHIPLET_DISPATCH == 4) {
      this->load_shares();
    }
    if (running_)
      this->tick_wake();
  }
  if constexpr (VX_CFG_KERNEL_BOUNDARY != 0) {
    // A launch with nothing to issue has nothing to complete. Decided after
    // mode 3 has counted its groups: a grid with no whole group leaves the
    // KMU asleep, so it could not mark itself finished later.
    if (!running_) {
      finished_     = true;
      finish_cycle_ = SimPlatform::instance().cycles();
    }
  }
}

void Kmu::on_tick() {
  // Collect credits returned by dispatcher admissions.
  uint32_t num_cores = bus_out.size();
  for (uint32_t c = 0; c < num_cores; ++c) {
    auto& credits = credit_in.at(c);
    while (!credits.empty()) {
      credits.pop();
      assert(inflight_[c] != 0);
      --inflight_[c];
      ++credits_rcvd_;
    }
  }
  if constexpr (VX_CFG_KERNEL_BOUNDARY != 0) {
    for (uint32_t c = 0; c < num_cores; ++c) {
      auto& done = done_in.at(c);
      while (!done.empty()) {
        last_retire_ = std::max(last_retire_, done.peek());
        done.pop();
        ++completed_lane_[c];
        ++completed_;
      }
    }
    // Finished from the cycle the last completion is taken in. A share left
    // empty by the static split finishes once its walk has passed the grid.
    if (!finished_ && !running_ && completed_ == issued_) {
      finished_     = true;
      finish_cycle_ = SimPlatform::instance().cycles();
    }
  }
  if (!running_) {
    this->tick_sleep();
    return;
  }
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 3) {
    this->tick_rebalance();
    return;
  }
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 4) {
    this->tick_table();
    return;
  }
  // Steering: a locked cluster's remaining members stay with the owning core;
  // otherwise the next cluster goes to the nearest ready lane from the
  // round-robin pointer, so a core that drains its work sooner takes the next
  // cluster instead of the launch waiting on a busy neighbour. One CTA per
  // cycle — the launch bus carries a single beat. A lane is ready when its
  // transport has room and the core holds fewer than LAUNCH_CREDITS CTAs it
  // has not yet admitted.
  // Local view: pass over the CTA groups another chiplet owns. The static
  // rule is evaluated here with no message to anyone, so skipping costs no
  // cycles and no link traffic.
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 1 || VX_CFG_CHIPLET_DISPATCH == 2) {
    if (!cluster_locked_) {
      while (running_ && !this->owns(group_idx_)) {
        while (running_ && !this->advance()) {}
      }
      if (!running_)
        return;
    }
  }
  auto lane_ready = [&](uint32_t c) {
    return !bus_out.at(c).full() && inflight_[c] < LAUNCH_CREDITS;
  };
  uint32_t target = num_cores;
  if (cluster_locked_) {
    if (lane_ready(cluster_core_)) {
      target = cluster_core_;
    }
  } else {
    for (uint32_t k = 0; k < num_cores; ++k) {
      uint32_t c = (rr_ptr_ + k) % num_cores;
      if (lane_ready(c)) {
        target = c;
        break;
      }
    }
  }
  if (target == num_cores)
    return; // no ready lane this cycle
  kmu_req_t req{};
  if (!this->next_cta(&req, target))
    return;
  // the lane slice ticks after the KMU and registers the CTA into the core
  bus_out.at(target).send(req, 0);
  ++inflight_[target];
  if (!cluster_locked_) {
    // Message complete: advance past the granted core.
    rr_ptr_ = (target + 1) % num_cores;
  }
}

bool Kmu::owns(uint32_t g) const {
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 1) {
    return g >= contiguous_begin(chiplet_id_, total_groups_, num_chiplets_)
        && g <  contiguous_begin(chiplet_id_ + 1, total_groups_, num_chiplets_);
  } else if constexpr (VX_CFG_CHIPLET_DISPATCH == 2) {
    // interleaved: group g goes to chiplet g % C
    return (g % num_chiplets_) == chiplet_id_;
  } else {
    __unused (g);
    return true;
  }
}

void Kmu::tick_rebalance() {
  // One CTA per cycle over every lane, as in mode 0. The coordinator rotates
  // over chiplets, so each starts within a few cycles of the others, and over
  // each chiplet's ready lanes as a local KMU would. A chiplet with a ready
  // lane but nothing to take is passed over.
  uint32_t num_cores = bus_out.size();
  uint32_t lanes_per_chiplet = num_cores / num_chiplets_;
  auto lane_ready = [&](uint32_t c) {
    return !bus_out.at(c).full() && inflight_[c] < LAUNCH_CREDITS;
  };
  uint32_t target = num_cores;
  if (cluster_locked_) {
    if (lane_ready(cluster_core_)) {
      target = cluster_core_;
    }
  } else {
    // Without core pins every lane of a chiplet takes the same entry, so the
    // first ready lane decides; with pins the next ready lane may still have
    // one of its own.
    for (uint32_t i = 0; i < num_chiplets_ && target == num_cores; ++i) {
      uint32_t k = (rr_chiplet_ + i) % num_chiplets_;
      for (uint32_t j = 0; j < lanes_per_chiplet; ++j) {
        uint32_t lane = (rr_lane_[k] + j) % lanes_per_chiplet;
        uint32_t c = k * lanes_per_chiplet + lane;
        if (lane_ready(c)) {
          uint32_t g;
          if (this->take_group(k, lane, &g, &group_owner_)) {
            this->seek_group(g);
            target = c;
            break;
          }
          if (table_pinned_ == 0)
            break;
        }
      }
    }
  }
  if (target == num_cores)
    return;
  kmu_req_t req{};
  bool sent = this->next_cta(&req, target);
  assert(sent);
  __unused (sent);
  bus_out.at(target).send(req, 0);
  ++inflight_[target];
  uint32_t k = target / lanes_per_chiplet;
  ++chiplet_ctas_[k];
  if (group_owner_ != k) {
    ++chiplet_stolen_[k];
  }
  if (!cluster_locked_) {
    // Group complete. The walk's end-of-grid test does not hold for groups
    // issued out of walk order, so count them instead.
    ++groups_issued_;
    running_ = (groups_issued_ < total_groups_);
    rr_lane_[k] = (target % lanes_per_chiplet + 1) % lanes_per_chiplet;
    rr_chiplet_ = (k + 1) % num_chiplets_;
  }
}

bool Kmu::take_group(uint32_t k, uint32_t lane, uint32_t* g, uint32_t* owner) {
  if (share_left_[k] != 0) {
    // Own share: the lane's pinned entries first, then entries for any core.
    // Entries taken by a thief are skipped.
    for (auto* q : {&own_pin_[k][lane], &own_any_[k]}) {
      while (!q->empty() && share_done_[k][q->front()]) {
        q->pop_front();
      }
      if (!q->empty()) {
        uint32_t j = q->front();
        q->pop_front();
        share_done_[k][j] = 1;
        --share_left_[k];
        *owner = k;
        *g = share_[k][j];
        return true;
      }
    }
    // the rest of the chiplet's share is pinned to other lanes
    return false;
  }
  // Steal from the end of the pool with the most entries left (lowest id on a
  // tie), so its owner keeps walking its share in order. A stolen entry loses
  // its core pin.
  uint32_t victim = num_chiplets_;
  uint32_t most = 0;
  for (uint32_t v = 0; v < num_chiplets_; ++v) {
    uint32_t pool_begin = share_[v].size() - pool_size_[v];
    uint32_t left = 0;
    for (uint32_t j = pool_begin; j < steal_end_[v]; ++j) {
      left += share_done_[v][j] ? 0 : 1;
    }
    if (left > most) {
      most = left;
      victim = v;
    }
  }
  if (victim == num_chiplets_)
    return false;
  uint32_t j = steal_end_[victim];
  do {
    --j;
  } while (share_done_[victim][j]);
  steal_end_[victim] = j;
  share_done_[victim][j] = 1;
  --share_left_[victim];
  *owner = victim;
  *g = share_[victim][j];
  return true;
}

void Kmu::load_shares() {
  uint32_t lanes_per_chiplet = (VX_CFG_CHIPLET_DISPATCH == 3) ? bus_out.size() / num_chiplets_
                                                               : bus_out.size();
  const DispatchTable::Section* sec = nullptr;
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 4 || VX_CFG_REBALANCE_BASE == 2) {
    assert(table_ != nullptr);
    sec = &table_->section(launch_, grid_dim_, cluster_dim_, num_chiplets_, lanes_per_chiplet);
    table_entries_ = sec->entries.size();
    table_pinned_  = sec->pinned;
  }
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 4) {
    // This chiplet's entries, in table order: per-lane queues of pinned groups
    // and one queue of groups for any lane.
    for (auto& q : pin_q_) {
      q.clear();
    }
    any_q_.clear();
    table_groups_ = 0;
    for (auto& e : sec->entries) {
      if (e.chiplet != chiplet_id_)
        continue;
      if (e.core == DispatchTable::ANY_CORE) {
        any_q_.push_back(e.group);
      } else {
        pin_q_.at(e.core).push_back(e.group);
      }
      ++table_groups_;
    }
    groups_issued_ = 0;
    running_ = (table_groups_ != 0);
    return;
  }
  // Mode 3: each chiplet's share in issue order. A pool is its share times the
  // percentage, rounded to the nearest group (halves up).
  for (uint32_t k = 0; k < num_chiplets_; ++k) {
    share_[k].clear();
    own_pin_[k].assign(lanes_per_chiplet, std::deque<uint32_t>());
    own_any_[k].clear();
  }
  if constexpr (VX_CFG_REBALANCE_BASE == 2) {
    for (auto& e : sec->entries) {
      uint32_t j = share_[e.chiplet].size();
      share_[e.chiplet].push_back(e.group);
      if (e.core == DispatchTable::ANY_CORE) {
        own_any_[e.chiplet].push_back(j);
      } else {
        own_pin_[e.chiplet][e.core].push_back(j);
      }
    }
  } else {
    for (uint32_t k = 0; k < num_chiplets_; ++k) {
      if constexpr (VX_CFG_REBALANCE_BASE == 0) {
        for (uint32_t g = contiguous_begin(k, total_groups_, num_chiplets_);
             g < contiguous_begin(k + 1, total_groups_, num_chiplets_); ++g) {
          share_[k].push_back(g);
        }
      } else {
        for (uint32_t g = k; g < total_groups_; g += num_chiplets_) {
          share_[k].push_back(g);
        }
      }
      for (uint32_t j = 0; j < share_[k].size(); ++j) {
        own_any_[k].push_back(j);
      }
    }
  }
  for (uint32_t k = 0; k < num_chiplets_; ++k) {
    uint32_t n = share_[k].size();
    share_done_[k].assign(n, 0);
    share_left_[k] = n;
    pool_size_[k]  = uint32_t((uint64_t(n) * VX_CFG_REBALANCE_POOL + 50) / 100);
    steal_end_[k]  = n;
    rr_lane_[k]    = 0;
  }
  rr_chiplet_    = 0;
  groups_issued_ = 0;
  chiplet_ctas_.assign(num_chiplets_, 0);
  chiplet_stolen_.assign(num_chiplets_, 0);
  running_ = (total_groups_ != 0);
}

void Kmu::tick_table() {
  // As the local view's walk: the next group goes to the nearest ready lane
  // from the round-robin pointer, one CTA per cycle. A lane takes its own
  // pinned entries first, then an entry for any core; a ready lane with
  // neither passes, so a pinned entry never blocks another core's work.
  uint32_t num_cores = bus_out.size();
  auto lane_ready = [&](uint32_t c) {
    return !bus_out.at(c).full() && inflight_[c] < LAUNCH_CREDITS;
  };
  uint32_t target = num_cores;
  if (cluster_locked_) {
    if (lane_ready(cluster_core_)) {
      target = cluster_core_;
    }
  } else {
    for (uint32_t i = 0; i < num_cores && target == num_cores; ++i) {
      uint32_t c = (rr_ptr_ + i) % num_cores;
      if (!lane_ready(c))
        continue;
      for (auto* q : {&pin_q_[c], &any_q_}) {
        if (!q->empty()) {
          this->seek_group(q->front());
          q->pop_front();
          target = c;
          break;
        }
      }
    }
  }
  if (target == num_cores)
    return;
  kmu_req_t req{};
  bool sent = this->next_cta(&req, target);
  assert(sent);
  __unused (sent);
  bus_out.at(target).send(req, 0);
  ++inflight_[target];
  if (!cluster_locked_) {
    ++groups_issued_;
    running_ = (groups_issued_ < table_groups_);
    rr_ptr_ = (target + 1) % num_cores;
  }
}

void Kmu::seek_group(uint32_t g) {
  uint32_t groups_x = grid_dim_[0] / cluster_dim_[0];
  uint32_t groups_y = grid_dim_[1] / cluster_dim_[1];
  group_origin_[0] = (g % groups_x) * cluster_dim_[0];
  group_origin_[1] = ((g / groups_x) % groups_y) * cluster_dim_[1];
  group_origin_[2] = (g / (groups_x * groups_y)) * cluster_dim_[2];
  intra_offset_[0] = intra_offset_[1] = intra_offset_[2] = 0;
  group_idx_ = g;
  cta_id_    = g * cluster_dim_[0] * cluster_dim_[1] * cluster_dim_[2];
}

bool Kmu::next_cta(kmu_req_t* req, uint32_t core_id) {
  if (!running_) return false;

  // A cluster's CTAs must all land on one core: they address each other's local
  // memory by rank and rendezvous on a per-core barrier slot. So once a core
  // takes the first member, the rest of the cluster belongs to it.
  assert(!cluster_locked_ || (cluster_core_ == core_id));

  // Is the CTA being handed out now the last of its cluster?
  bool last_of_cluster = ((intra_offset_[0] + 1) == cluster_dim_[0])
                      && ((intra_offset_[1] + 1) == cluster_dim_[1])
                      && ((intra_offset_[2] + 1) == cluster_dim_[2]);
  cluster_locked_ = !last_of_cluster;
  cluster_core_   = core_id;

  // Effective block_idx = group_origin + intra_offset.
  uint32_t block_idx[3] = {
    group_origin_[0] + intra_offset_[0],
    group_origin_[1] + intra_offset_[1],
    group_origin_[2] + intra_offset_[2],
  };

  req->PC           = PC_;
  req->entry        = entry_;
  req->param        = param_;
  req->cta_id       = cta_id_;
  req->ctx_id       = ctx_id_;
  req->block_idx[0] = block_idx[0];
  req->block_idx[1] = block_idx[1];
  req->block_idx[2] = block_idx[2];
  req->block_dim[0] = block_dim_[0];
  req->block_dim[1] = block_dim_[1];
  req->block_dim[2] = block_dim_[2];
  req->grid_dim[0]  = grid_dim_[0];
  req->grid_dim[1]  = grid_dim_[1];
  req->grid_dim[2]  = grid_dim_[2];
  req->lmem_size    = lmem_size_;
  req->block_size   = block_size_;
  req->warp_step[0] = warp_step_[0];
  req->warp_step[1] = warp_step_[1];
  req->warp_step[2] = warp_step_[2];
  req->cluster_dim[0] = cluster_dim_[0];
  req->cluster_dim[1] = cluster_dim_[1];
  req->cluster_dim[2] = cluster_dim_[2];
  req->is_first_of_cluster = (intra_offset_[0] == 0)
                          && (intra_offset_[1] == 0)
                          && (intra_offset_[2] == 0);

  ++issued_;
  this->advance();

  return true;
}

bool Kmu::advance() {
  // Advance the intra-cluster offset first (fills the cluster), then the
  // group_origin in (X, Y, Z) order when the inner loop wraps.
  bool group_done = false;
  ++cta_id_;
  bool intra_x_wrap = (intra_offset_[0] + 1 == cluster_dim_[0]);
  if (!intra_x_wrap) {
    intra_offset_[0]++;
  } else {
    intra_offset_[0] = 0;
    bool intra_y_wrap = (intra_offset_[1] + 1 == cluster_dim_[1]);
    if (!intra_y_wrap) {
      intra_offset_[1]++;
    } else {
      intra_offset_[1] = 0;
      bool intra_z_wrap = (intra_offset_[2] + 1 == cluster_dim_[2]);
      if (!intra_z_wrap) {
        intra_offset_[2]++;
      } else {
        intra_offset_[2] = 0;
        // Cluster complete — advance group_origin in (X, Y, Z) order.
        group_done = true;
        ++group_idx_;
        uint32_t ox = group_origin_[0] + cluster_dim_[0];
        if (ox == grid_dim_[0]) {
          group_origin_[0] = 0;
          uint32_t oy = group_origin_[1] + cluster_dim_[1];
          if (oy == grid_dim_[1]) {
            group_origin_[1] = 0;
            uint32_t oz = group_origin_[2] + cluster_dim_[2];
            if (oz == grid_dim_[2]) {
              group_origin_[2] = 0;
              running_ = false;
            } else {
              group_origin_[2] = oz;
            }
          } else {
            group_origin_[1] = oy;
          }
        } else {
          group_origin_[0] = ox;
        }
      }
    }
  }
  return group_done;
}
