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
#include <cassert>
#include <algorithm>

using namespace vortex;

static_assert(VX_CFG_CHIPLET_DISPATCH >= 0 && VX_CFG_CHIPLET_DISPATCH <= 3,
              "VX_CFG_CHIPLET_DISPATCH must be 0, 1, 2 or 3");
static_assert(VX_CFG_REBALANCE_BASE == 0 || VX_CFG_REBALANCE_BASE == 1,
              "VX_CFG_REBALANCE_BASE must be 0 or 1");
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
  , share_size_(num_chiplets, 0)
  , pool_size_(num_chiplets, 0)
  , next_own_(num_chiplets, 0)
  , steal_end_(num_chiplets, 0)
  , rr_chiplet_(0)
  , rr_lane_(num_chiplets, 0)
  , group_owner_(0)
  , groups_issued_(0)
  , chiplet_ctas_(num_chiplets, 0)
  , chiplet_stolen_(num_chiplets, 0)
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
  next_own_.assign(next_own_.size(), 0);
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
    if constexpr (VX_CFG_CHIPLET_DISPATCH == 3) {
      // A pool is its chiplet's share times the percentage, rounded to the
      // nearest group (halves up).
      for (uint32_t k = 0; k < num_chiplets_; ++k) {
        uint32_t n;
        if constexpr (VX_CFG_REBALANCE_BASE == 0) {
          n = contiguous_begin(k + 1, total_groups_, num_chiplets_)
            - contiguous_begin(k, total_groups_, num_chiplets_);
        } else {
          n = (total_groups_ > k) ? (total_groups_ - k - 1) / num_chiplets_ + 1 : 0;
        }
        share_size_[k] = n;
        pool_size_[k]  = uint32_t((uint64_t(n) * VX_CFG_REBALANCE_POOL + 50) / 100);
        next_own_[k]   = 0;
        steal_end_[k]  = n;
        rr_lane_[k]    = 0;
      }
      rr_chiplet_    = 0;
      groups_issued_ = 0;
      chiplet_ctas_.assign(num_chiplets_, 0);
      chiplet_stolen_.assign(num_chiplets_, 0);
      running_ = (total_groups_ != 0);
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
    for (uint32_t i = 0; i < num_chiplets_ && target == num_cores; ++i) {
      uint32_t k = (rr_chiplet_ + i) % num_chiplets_;
      for (uint32_t j = 0; j < lanes_per_chiplet; ++j) {
        uint32_t c = k * lanes_per_chiplet + (rr_lane_[k] + j) % lanes_per_chiplet;
        if (lane_ready(c)) {
          uint32_t g;
          if (this->take_group(k, &g, &group_owner_)) {
            this->seek_group(g);
            target = c;
          }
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

bool Kmu::take_group(uint32_t k, uint32_t* g, uint32_t* owner) {
  if (next_own_[k] < steal_end_[k]) {
    *owner = k;
    *g = this->share_group(k, next_own_[k]++);
    return true;
  }
  // Steal from the end of the pool with the most groups left (lowest id on a
  // tie), so its owner keeps walking its share in order.
  uint32_t victim = num_chiplets_;
  uint32_t most = 0;
  for (uint32_t v = 0; v < num_chiplets_; ++v) {
    uint32_t pool_begin = std::max(next_own_[v], share_size_[v] - pool_size_[v]);
    uint32_t left = (steal_end_[v] > pool_begin) ? steal_end_[v] - pool_begin : 0;
    if (left > most) {
      most = left;
      victim = v;
    }
  }
  if (victim == num_chiplets_)
    return false;
  *owner = victim;
  *g = this->share_group(victim, --steal_end_[victim]);
  return true;
}

uint32_t Kmu::share_group(uint32_t k, uint32_t j) const {
  if constexpr (VX_CFG_REBALANCE_BASE == 0) {
    return contiguous_begin(k, total_groups_, num_chiplets_) + j;
  } else {
    return k + j * num_chiplets_;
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
