// Copyright © 2019-2026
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

// CS254A chiplet study: a die-to-die data link lane. One lane carries one
// direction of one L2 memory port's path to the L3 (requests out, or responses
// back). It adds a fixed latency, limits throughput to a byte rate, and counts
// the messages and bytes that cross it, by message type.

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include "types.h"

namespace vortex {

template <typename Type>
class BwLink : public SimObject<BwLink<Type>> {
public:
  using Ptr = std::shared_ptr<BwLink<Type>>;

  static constexpr uint32_t MAX_KINDS = 4;

  // Tells the link how large a packet is on the wire, which counter it
  // belongs to, and its real size: what it would take if its data were
  // charged by its byte mask, not as a full block. Only `bytes` is charged
  // against the bandwidth. `kind` must be below MAX_KINDS.
  using Classify = std::function<void(const Type&, uint32_t& bytes, uint32_t& real_bytes, uint32_t& kind)>;

  struct Stats {
    std::array<uint64_t, MAX_KINDS> msgs{};
    std::array<uint64_t, MAX_KINDS> bytes{};
    std::array<uint64_t, MAX_KINDS> real_bytes{};
    uint64_t bw_stall_cycles = 0; // cycles the head waited only on bandwidth
  };

  SimChannel<Type> In;
  SimChannel<Type> Out;

  // `latency` is the cycles a crossing adds over the stock wiring, at least 1:
  // a message spends at least the cycle it leaves on in the lane. The lane
  // carries `bytes_per_cycle` / `bw_share` bytes per cycle, kept as an exact
  // fraction, so `bw_share` lanes split one chiplet's bandwidth evenly.
  // `bytes_per_cycle` of 0 is unlimited.
  BwLink(const SimContext& ctx, const char* name, uint32_t latency,
         uint32_t bytes_per_cycle, uint32_t bw_share, Classify classify)
    : SimObject<BwLink<Type>>(ctx, name)
    , In(this, size_for(latency))
    , Out(this)
    , latency_(latency)
    , bpc_(bytes_per_cycle)
    , bw_share_(bw_share)
    , classify_(std::move(classify))
    , credit_(0)
    , last_cycle_(0) {
    __assert(latency >= 1, "a data link lane adds at least one cycle");
    __assert(bw_share >= 1, "a data link lane needs a bandwidth share");
    In.tx_callback([this](const Type&, uint64_t cycle) {
      arrivals_.push_back(cycle);
    });
  }

  static uint32_t size_for(uint32_t latency) {
    return ((latency > 1) ? (1u << log2ceil(latency)) : 0) + 2;
  }

  const Stats& stats() const { return stats_; }
  void clear_stats() { stats_ = Stats(); }

protected:
  void on_reset() {
    arrivals_.clear();
    credit_ = 0;
    last_cycle_ = 0;
    stats_ = Stats();
  }

  void on_tick() {
    uint64_t now = SimPlatform::instance().cycles();
    if (bpc_ != 0) {
      // Earn bytes for the cycles since the last tick, with a one-cycle burst.
      // The credit counts in units of 1 / bw_share_ bytes.
      credit_ += int64_t(now - last_cycle_) * bpc_;
      if (credit_ > int64_t(bpc_))
        credit_ = bpc_;
    }
    last_cycle_ = now;
    if (!In.empty() && arrivals_.front() + latency_ - 1 <= now) {
      if (bpc_ != 0 && credit_ <= 0) {
        ++stats_.bw_stall_cycles;
      } else if (Out.try_send(In.peek(), 1)) {
        uint32_t bytes = 0, real_bytes = 0, kind = 0;
        classify_(In.peek(), bytes, real_bytes, kind);
        stats_.msgs[kind] += 1;
        stats_.bytes[kind] += bytes;
        stats_.real_bytes[kind] += real_bytes;
        if (bpc_ != 0) // may go negative: the next packet waits it out
          credit_ -= int64_t(bytes) * bw_share_;
        In.pop();
        arrivals_.pop_front();
      }
    }
    if (In.size() == 0) {
      this->tick_sleep();
    }
  }

private:
  uint32_t latency_;
  uint32_t bpc_;
  uint32_t bw_share_;
  Classify classify_;
  int64_t  credit_;
  uint64_t last_cycle_;
  std::deque<uint64_t> arrivals_;
  Stats stats_;

  friend class SimObject<BwLink<Type>>;
};

} // namespace vortex
