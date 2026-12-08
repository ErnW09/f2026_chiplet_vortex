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

// CS254A chiplet study: per-chiplet memory. Each cluster (chiplet) owns a
// memory partition, an L3 in front of its own DRAM, and every page of the one
// global address space has a single home partition. MemHomeRouter takes every
// request bound for memory to its page's home; MemHomeReturn brings the
// partitions' responses back to the requesters.
//
// A requester lane is one cluster L2 memory port (cluster-major), then the
// command processor's DMA port when there is one. Partition h serves lane k on
// its input slot k, so a response finds its requester by its slot alone.

#include <algorithm>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>
#include "types.h"
#include "debug.h"

namespace vortex {

// Interleaved placement homes page p at partition p % N. A partition then
// holds every N-th page; it addresses them in a dense local space, as a memory
// controller that drops the partition-select bits does, so its cache sets and
// banks and its DRAM rows all stay in use.
struct PageInterleave {
  uint32_t partitions;
  uint32_t page_bits;

  uint32_t home(uint64_t addr) const {
    return uint32_t((addr >> page_bits) % partitions);
  }

  uint64_t to_local(uint64_t addr) const {
    uint64_t offset = addr & ((uint64_t(1) << page_bits) - 1);
    return (((addr >> page_bits) / partitions) << page_bits) | offset;
  }

  uint64_t to_global(uint64_t local, uint32_t partition) const {
    uint64_t offset = local & ((uint64_t(1) << page_bits) - 1);
    return ((((local >> page_bits) * partitions) + partition) << page_bits) | offset;
  }
};

// A request bound for a partition carries two bits below its tag, a fence
// token and a direct bit for a request that skipped the data link, and the
// partition answers with the tag unchanged: the return side tells a token's
// answer from a data response, and sends each answer back the way its request
// came, without state shared with the router.
inline uint32_t home_tag(uint32_t tag, bool token, bool direct) {
  __assert((tag >> 30) == 0, "home tag overflow");
  return (tag << 2) | (direct ? 2u : 0u) | (token ? 1u : 0u);
}

inline bool home_tag_token(uint64_t tag) {
  return (tag & 1) != 0;
}

inline bool home_tag_direct(uint64_t tag) {
  return (tag & 2) != 0;
}

inline uint64_t home_tag_strip(uint64_t tag) {
  return tag >> 2;
}

// Owns the page-home table: every request from a chiplet or the command
// processor passes through here on its way to memory. A fence token goes to
// every partition, behind the lane's earlier requests to each.
class MemHomeRouter : public SimObject<MemHomeRouter> {
public:
  using Ptr = std::shared_ptr<MemHomeRouter>;

  struct Config {
    uint32_t partitions;   // one per cluster
    uint32_t ports;        // L2 memory ports per cluster
    bool     cp_lane;      // the command processor's DMA lane follows the cluster lanes
    bool     first_touch;  // placement: first touch, else interleaved
    uint32_t page_bits;
    uint64_t remote_paths; // chiplets whose remote requests cross a data link, one bit each
    uint64_t tie_seed;    // first touch: picks among chiplets that reach a page together
    bool     code_local;   // instruction fetches never cross the data link
  };

  struct ChipletStats {
    uint64_t pages = 0;     // distinct pages referenced so far that are homed here
    uint64_t local_rd = 0;  // requests from this chiplet, by the home of their page
    uint64_t local_wr = 0;
    uint64_t remote_rd = 0;
    uint64_t remote_wr = 0;
  };

  std::vector<SimChannel<MemReq>> ReqIn;      // per lane
  std::vector<SimChannel<MemReq>> ReqOut;     // per partition and lane: partition * lanes + lane
  std::vector<SimChannel<MemReq>> RemoteOut;  // per cluster lane, into its remote path
  std::vector<SimChannel<MemReq>> RemoteIn;   // per cluster lane, out of its remote path

  MemHomeRouter(const SimContext& ctx, const char* name, const Config& config)
    : SimObject<MemHomeRouter>(ctx, name)
    // one entry: an L2 port finds the router full as soon as it holds a
    // request its partition cannot take yet, as it would find the partition
    , ReqIn(lanes_of(config), SimChannel<MemReq>(this, 1))
    , ReqOut(config.partitions * lanes_of(config), this)
    , RemoteOut(config.remote_paths != 0 ? config.partitions * config.ports : 0, this)
    , RemoteIn(config.remote_paths != 0 ? config.partitions * config.ports : 0, SimChannel<MemReq>(this, 1))
    , config_(config)
    , lanes_(lanes_of(config))
    , interleave_{config.partitions, config.page_bits}
    , remote_home_(RemoteIn.size())
    , token_sent_(lanes_, 0)
    , stats_(config.partitions) {
    __assert(config.partitions <= 64, "too many memory partitions");
  }

  static uint32_t lanes_of(const Config& config) {
    return config.partitions * config.ports + (config.cp_lane ? 1 : 0);
  }

  const std::vector<ChipletStats>& stats() const {
    return stats_;
  }

  // Page counts span the process; the request counts restart each launch.
  void clear_launch_stats() {
    for (auto& s : stats_) {
      s.local_rd = s.local_wr = s.remote_rd = s.remote_wr = 0;
    }
  }

protected:
  void on_reset() {
    // The home table outlives every reset: a page never moves.
    for (auto& q : remote_home_) {
      q.clear();
    }
    std::fill(token_sent_.begin(), token_sent_.end(), 0);
  }

  void on_tick() {
    // remote requests back from their data link, each to its home
    for (uint32_t k = 0; k < RemoteIn.size(); ++k) {
      auto& in = RemoteIn.at(k);
      if (in.empty()) {
        continue;
      }
      uint32_t h = remote_home_.at(k).front();
      if (ReqOut.at(h * lanes_ + k).try_send(in.peek(), 0)) {
        DT(3, this->name() << " remote-req" << k << "->" << h << ": " << in.peek());
        in.pop();
        remote_home_.at(k).pop_front();
      }
    }
    this->place_new_pages();
    for (uint32_t k = 0; k < lanes_; ++k) {
      auto& in = ReqIn.at(k);
      if (in.empty()) {
        continue;
      }
      const auto& req = in.peek();
      bool sent = req.flags.flush ? this->broadcast(k, req)
                : this->is_cp(k)  ? this->route_cp(req)
                                  : this->route(k, req);
      if (sent) {
        in.pop();
      }
    }
    bool idle = true;
    for (auto& in : ReqIn) {
      idle &= (in.size() == 0);
    }
    for (auto& in : RemoteIn) {
      idle &= (in.size() == 0);
    }
    if (idle) {
      this->tick_sleep();
    }
  }

private:
  bool is_cp(uint32_t lane) const {
    return config_.cp_lane && (lane + 1 == lanes_);
  }

  bool has_path(uint32_t lane) const {
    return lane < config_.partitions * config_.ports
        && ((config_.remote_paths >> (lane / config_.ports)) & 1) != 0;
  }

  uint64_t page_of(uint64_t addr) const {
    return addr >> config_.page_bits;
  }

  // Interleaved partitions see their dense local space; a first-touch page can
  // be homed anywhere, so its partition sees the global address.
  uint64_t home_addr(uint64_t addr) const {
    return config_.first_touch ? addr : interleave_.to_local(addr);
  }

  // A remote request with a data link leaves on its lane's remote path; every
  // other one goes straight to its home's slot for the lane.
  bool send(uint32_t lane, uint32_t home, bool remote, const MemReq& req) {
    if (remote && this->has_path(lane)) {
      if (!RemoteOut.at(lane).try_send(req, 0)) {
        return false;
      }
      remote_home_.at(lane).push_back(home);
    } else if (!ReqOut.at(home * lanes_ + lane).try_send(req, 0)) {
      return false;
    }
    DT(3, this->name() << " req" << lane << "->" << home << (remote ? " remote" : "") << ": " << req);
    return true;
  }

  static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  }

  // Rendezvous hashing: each contender scores the page and the highest score
  // wins, so the winner depends on the page, the seed and who contends, never
  // on the cycle or the order the lanes are visited in.
  uint32_t tie_winner(uint64_t page, uint64_t chiplets) const {
    uint64_t key = mix64(page ^ mix64(config_.tie_seed));
    uint32_t winner = 0;
    uint64_t best = 0;
    bool any = false;
    for (uint32_t c = 0; c < config_.partitions; ++c) {
      if ((chiplets >> c) & 1) {
        uint64_t score = mix64(key ^ c);
        if (!any || score > best) {
          winner = c;
          best = score;
          any = true;
        }
      }
    }
    return winner;
  }

  // Places every page first referenced by a chiplet request now at a lane head.
  // Under first touch the chiplets whose data requests reach the router
  // together contend for it; a page only instruction fetches reference so far
  // is interleaved, so code a chiplet fetched sooner gives it no head start.
  void place_new_pages() {
    contenders_.clear();
    for (uint32_t k = 0; k < config_.partitions * config_.ports; ++k) {
      auto& in = ReqIn.at(k);
      if (in.empty() || in.peek().flags.flush) {
        continue;
      }
      const auto& req = in.peek();
      uint64_t page = this->page_of(req.addr);
      if (home_.count(page) != 0) {
        continue;
      }
      auto it = std::find_if(contenders_.begin(), contenders_.end(),
                             [page](const Contention& c) { return c.page == page; });
      if (it == contenders_.end()) {
        it = contenders_.insert(contenders_.end(), Contention{page, 0});
      }
      if (!req.flags.fetch) {
        it->chiplets |= 1ull << (k / config_.ports);
      }
    }
    for (const auto& c : contenders_) {
      uint32_t home = (config_.first_touch && c.chiplets != 0)
                    ? this->tie_winner(c.page, c.chiplets)
                    : interleave_.home(c.page << config_.page_bits);
      home_.emplace(c.page, home);
      ++stats_.at(home).pages;
    }
  }

  // A chiplet's request, to the home its page was given on arrival. With local
  // code every chiplet holds the read-only program image: a fetch is served at
  // its page's home, with the timing of the chiplet's own copy.
  bool route(uint32_t lane, const MemReq& req) {
    uint32_t chiplet = lane / config_.ports;
    uint32_t home = home_.at(this->page_of(req.addr));
    bool direct = (home != chiplet) && config_.code_local && req.flags.fetch;
    bool remote = (home != chiplet) && !direct;
    MemReq out(req);
    out.addr = this->home_addr(req.addr);
    out.tag = home_tag(req.tag, false, direct);
    if (!this->send(lane, home, remote, out)) {
      return false;
    }
    auto& s = stats_.at(chiplet);
    if (req.op == MemOp::LD) {
      ++(remote ? s.remote_rd : s.local_rd);
    } else if (memop_is_write(req.op) || memop_is_atomic(req.op)) {
      ++(remote ? s.remote_wr : s.local_wr);
    }
    return true;
  }

  // DMA reaches a page's home at no link cost and never places a page. Before
  // first touch has placed one, its DMA goes around every cache: a line cached
  // now would sit in a partition that may not become the page's home.
  bool route_cp(const MemReq& req) {
    MemReq out(req);
    out.tag = home_tag(req.tag, false, false);
    uint32_t home;
    if (config_.first_touch) {
      auto it = home_.find(this->page_of(req.addr));
      if (it != home_.end()) {
        home = it->second;
      } else {
        home = interleave_.home(req.addr);
        out.flags.io = 1;
      }
    } else {
      home = interleave_.home(req.addr);
      out.addr = interleave_.to_local(req.addr);
    }
    return this->send(lanes_ - 1, home, false, out);
  }

  // A fence token: one copy per partition, at most one onto the lane's remote
  // path per cycle. The token holds the lane until every copy has left.
  bool broadcast(uint32_t lane, const MemReq& token) {
    bool from_cp = this->is_cp(lane);
    uint32_t chiplet = from_cp ? 0 : lane / config_.ports;
    uint64_t& sent = token_sent_.at(lane);
    bool path_used = false;
    for (uint32_t h = 0; h < config_.partitions; ++h) {
      if (sent & (1ull << h)) {
        continue;
      }
      bool remote = !from_cp && (h != chiplet);
      if (remote && this->has_path(lane) && path_used) {
        continue;
      }
      MemReq out(token);
      out.tag = home_tag(token.tag, true, false);
      if (this->send(lane, h, remote, out)) {
        sent |= 1ull << h;
        path_used |= remote && this->has_path(lane);
      }
    }
    uint64_t all = (config_.partitions < 64) ? ((1ull << config_.partitions) - 1) : ~0ull;
    if (sent != all) {
      return false;
    }
    sent = 0;
    return true;
  }

  struct Contention {
    uint64_t page;
    uint64_t chiplets;  // chiplets whose data requests for the page arrived together
  };

  Config config_;
  uint32_t lanes_;
  PageInterleave interleave_;
  std::unordered_map<uint64_t, uint32_t> home_;    // page -> home, once referenced by a chiplet
  std::vector<Contention> contenders_;             // this cycle's unplaced pages
  std::vector<std::deque<uint32_t>> remote_home_;  // per lane, the homes of its requests on the remote path
  std::vector<uint64_t> token_sent_;               // per lane, partitions holding a copy of its head token
  std::vector<ChipletStats> stats_;

  friend class SimObject<MemHomeRouter>;
};

// Returns each partition's responses to the lane of the slot they left on: a
// remote one over the lane's remote path first, unless its request was direct.
// A fence token is answered once, after its last partition answered. Built to
// tick ahead of the clusters, so a local or direct response reaches its L2 on
// the cycle it would from an L3 wired to it.
class MemHomeReturn : public SimObject<MemHomeReturn> {
public:
  using Ptr = std::shared_ptr<MemHomeReturn>;

  struct Config {
    uint32_t partitions;
    uint32_t ports;
    bool     cp_lane;
    uint64_t remote_paths; // chiplets whose remote responses cross a data link, one bit each
  };

  std::vector<SimChannel<MemRsp>> RspIn;      // per partition and lane: partition * lanes + lane
  std::vector<SimChannel<MemRsp>> RspOut;     // per lane
  std::vector<SimChannel<MemRsp>> RemoteOut;  // per cluster lane, into its remote path
  std::vector<SimChannel<MemRsp>> RemoteIn;   // per cluster lane, out of its remote path

  MemHomeReturn(const SimContext& ctx, const char* name, const Config& config)
    : SimObject<MemHomeReturn>(ctx, name)
    , RspIn(config.partitions * lanes_of(config), this)
    , RspOut(lanes_of(config), this)
    , RemoteOut(config.remote_paths != 0 ? config.partitions * config.ports : 0, this)
    , RemoteIn(config.remote_paths != 0 ? config.partitions * config.ports : 0, this)
    , config_(config)
    , lanes_(lanes_of(config))
    , answers_(lanes_, 0)
    , remote_rr_(RemoteOut.size(), 0)
    , deliver_rr_(lanes_, 0) {}

  static uint32_t lanes_of(const Config& config) {
    return config.partitions * config.ports + (config.cp_lane ? 1 : 0);
  }

protected:
  void on_reset() {
    std::fill(answers_.begin(), answers_.end(), 0);
    std::fill(remote_rr_.begin(), remote_rr_.end(), 0);
    std::fill(deliver_rr_.begin(), deliver_rr_.end(), 0);
  }

  void on_tick() {
    for (uint32_t k = 0; k < lanes_; ++k) {
      bool cluster_lane = (k < config_.partitions * config_.ports);
      uint32_t chiplet = cluster_lane ? k / config_.ports : 0;
      bool via_path = cluster_lane && ((config_.remote_paths >> chiplet) & 1) != 0;
      // the lane's sources: its local partition and its remote path's output,
      // or every partition when nothing crosses a remote path
      uint32_t num_sources = via_path ? 2 : config_.partitions;
      uint32_t first = deliver_rr_.at(k);
      for (uint32_t n = 0; n < num_sources; ++n) {
        uint32_t s = (first + n) % num_sources;
        auto& src = !via_path ? RspIn.at(s * lanes_ + k)
                  : (s == 0)  ? RspIn.at(chiplet * lanes_ + k)
                              : RemoteIn.at(k);
        bool delivered = false;
        while (!src.empty() && this->deliver(k, src)) {
          delivered = true;
        }
        if (delivered) {
          deliver_rr_.at(k) = (s + 1) % num_sources;
        }
      }
      // a direct answer leaves first, so a remote one behind it can take the
      // remote path this cycle
      if (via_path) {
        this->deliver_direct(k, chiplet);
        this->enter_remote_path(k, chiplet);
      }
    }
    bool idle = true;
    for (auto& in : RspIn) {
      idle &= (in.size() == 0);
    }
    for (auto& in : RemoteIn) {
      idle &= (in.size() == 0);
    }
    if (idle) {
      this->tick_sleep();
    }
  }

private:
  // One response a cycle onto the lane's remote path, round robin over the
  // remote partitions.
  void enter_remote_path(uint32_t lane, uint32_t chiplet) {
    uint32_t& rr = remote_rr_.at(lane);
    for (uint32_t n = 0; n < config_.partitions; ++n) {
      uint32_t h = (rr + n) % config_.partitions;
      auto& in = RspIn.at(h * lanes_ + lane);
      if (h == chiplet || in.empty() || home_tag_direct(in.peek().tag)) {
        continue;
      }
      if (RemoteOut.at(lane).try_send(in.peek(), 0)) {
        in.pop();
        rr = (h + 1) % config_.partitions;
      }
      return;
    }
  }

  // Answers to the lane's direct requests, straight from their remote partitions.
  void deliver_direct(uint32_t lane, uint32_t chiplet) {
    for (uint32_t h = 0; h < config_.partitions; ++h) {
      auto& in = RspIn.at(h * lanes_ + lane);
      if (h == chiplet) {
        continue;
      }
      while (!in.empty() && home_tag_direct(in.peek().tag) && this->deliver(lane, in)) {}
    }
  }

  bool deliver(uint32_t lane, SimChannel<MemRsp>& src) {
    const auto& rsp = src.peek();
    bool token = home_tag_token(rsp.tag);
    if (token && answers_.at(lane) + 1 < config_.partitions) {
      ++answers_.at(lane);
      src.pop();
      return true;
    }
    MemRsp out(rsp);
    out.tag = home_tag_strip(rsp.tag);
    if (!RspOut.at(lane).try_send(out, 0)) {
      return false;
    }
    DT(3, this->name() << " rsp" << lane << ": " << out);
    if (token) {
      answers_.at(lane) = 0;
    }
    src.pop();
    return true;
  }

  Config config_;
  uint32_t lanes_;
  std::vector<uint32_t> answers_;     // per lane, partitions that answered its token so far
  std::vector<uint32_t> remote_rr_;
  std::vector<uint32_t> deliver_rr_;

  friend class SimObject<MemHomeReturn>;
};

} // namespace vortex
