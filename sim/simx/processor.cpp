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

#include "processor.h"
#include "processor_impl.h"
#include "core.h"
#include "scheduler.h"
#include "delay_buffer.h"
#include <VX_types.h>
#ifdef VX_CFG_EXT_RTU_ENABLE
#include "rtu_raylog.h"
#endif

#include <cstdlib>
#include <execinfo.h>

using namespace vortex;

static void simx_print_backtrace() {
  void* addrs[64];
  int count = ::backtrace(addrs, int(std::size(addrs)));
  char** symbols = ::backtrace_symbols(addrs, count);
  if (symbols == nullptr)
    return;
  std::cerr << "Backtrace (" << count << " frames):" << std::endl;
  for (int i = 0; i < count; ++i) {
    std::cerr << "  " << symbols[i] << std::endl;
  }
  std::free(symbols);
}

// Data-link charging: every message carries a header, and a block of data
// rides with writes, atomics and read responses. A request's real size counts
// only the data bytes its byte mask enables. Request kinds: rd (LD), wr (ST),
// amo, other.
static void data_link_req_size(const MemReq& r, uint32_t& bytes, uint32_t& real_bytes, uint32_t& kind) {
  bool data = memop_is_write(r.op) || memop_is_atomic(r.op);
  bytes = VX_CFG_DATA_LINK_HEADER + (data ? VX_CFG_MEM_BLOCK_SIZE : 0);
  real_bytes = VX_CFG_DATA_LINK_HEADER + (data ? __builtin_popcountll(r.byteen) : 0);
  kind = (r.op == MemOp::LD) ? 0 : (r.op == MemOp::ST) ? 1 : memop_is_atomic(r.op) ? 2 : 3;
}

static void data_link_rsp_size(const MemRsp& r, uint32_t& bytes, uint32_t& real_bytes, uint32_t& kind) {
  bytes = VX_CFG_DATA_LINK_HEADER + (r.data ? VX_CFG_MEM_BLOCK_SIZE : 0);
  real_bytes = bytes;
  kind = 0;
}

ProcessorImpl::ProcessorImpl()
  : clusters_(VX_CFG_NUM_CLUSTERS)
{
  SimPlatform::instance().initialize();
  SimPlatform::instance().set_num_workers(SIMX_NUM_WORKERS);

	assert(VX_CFG_PLATFORM_MEMORY_DATA_SIZE == VX_CFG_MEM_BLOCK_SIZE);

  // create kernel management unit (SimObject)
  constexpr uint32_t total_cores = VX_CFG_NUM_CLUSTERS * NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  // Local view (VX_CFG_CHIPLET_DISPATCH 1, 2 and 4): a KMU per chiplet, each
  // feeding only its own cluster's cores. Otherwise (0 and 3) a single central
  // KMU, the coordinator; mode 3 needs to know which lanes belong to which
  // chiplet.
  char sname_kmu[32];
  constexpr bool static_dispatch = VX_CFG_CHIPLET_DISPATCH == 1 || VX_CFG_CHIPLET_DISPATCH == 2
                                || VX_CFG_CHIPLET_DISPATCH == 4;
  constexpr uint32_t num_kmus = static_dispatch ? VX_CFG_NUM_CLUSTERS : 1;
  constexpr uint32_t cores_per_kmu = total_cores / num_kmus;
  for (uint32_t k = 0; k < num_kmus; ++k) {
    snprintf(sname_kmu, sizeof(sname_kmu), "kmu%d", k);
    kmus_.push_back(Kmu::Create(sname_kmu, cores_per_kmu, k, VX_CFG_NUM_CLUSTERS));
  }
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 4
             || (VX_CFG_CHIPLET_DISPATCH == 3 && VX_CFG_REBALANCE_BASE == 2)) {
    // The table is simulator input, like the program: it stands for a mapping
    // that arrives with the kernel descriptor.
    const char* path = std::getenv("VORTEX_DISPATCH_TABLE");
    if (path == nullptr || *path == 0) {
      std::cerr << "Error: VX_CFG_CHIPLET_DISPATCH=" << VX_CFG_CHIPLET_DISPATCH
                << (VX_CFG_CHIPLET_DISPATCH == 3 ? " with VX_CFG_REBALANCE_BASE=2" : "")
                << " needs a dispatch table: set VORTEX_DISPATCH_TABLE to its file" << std::endl;
      std::exit(EXIT_FAILURE);
    }
    dispatch_table_ = std::make_unique<DispatchTable>(path);
  }

  char sname[100];

  constexpr bool chiplet_memory = (VX_CFG_CHIPLET_MEMORY != 0);
  constexpr bool first_touch = chiplet_memory && (VX_CFG_MEM_PLACEMENT == 1);
  // The slow chiplet's lanes take its own link settings, and it always has a
  // link; every other chiplet takes the global ones.
  constexpr bool slow_chiplet = (VX_CFG_SLOW_CHIPLET >= 0);
  constexpr bool global_link = (VX_CFG_DATA_LINK_LATENCY != 0 || VX_CFG_DATA_LINK_BW != 0);
  constexpr bool data_link = global_link || slow_chiplet;
  constexpr uint32_t mem_lanes = VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS;
  auto is_slow = [](uint32_t lane) {
    return slow_chiplet && (lane / VX_CFG_L2_MEM_PORTS) == uint32_t(VX_CFG_SLOW_CHIPLET);
  };
  auto lane_has_link = [&](uint32_t lane) {
    return is_slow(lane) || global_link;
  };
  uint64_t linked_chiplets = 0; // read only by per-chiplet memory, at most 64 partitions
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS && i < 64; ++i) {
    if (lane_has_link(i * VX_CFG_L2_MEM_PORTS)) {
      linked_chiplets |= 1ull << i;
    }
  }
  const PageInterleave interleave{MEM_PARTITIONS, log2ceil(VX_CFG_MEM_PAGE_SIZE)};

  // create memory simulator, one per memory partition; with the CP writing
  // into the last-level cache, the memory side carries a transfer's fills
  // across the launch reset
  auto dram_config = DramSim::platform_config();
  dram_config.block_size = VX_CFG_MEM_BLOCK_SIZE;
  {
    SimPlatform::LaunchKeepScope keep(CP_ON_L2 != 0 || CP_ON_L3 != 0);
    for (uint32_t h = 0; h < MEM_PARTITIONS; ++h) {
      Memory::Config mem_config{VX_CFG_L3_MEM_PORTS, dram_config, nullptr};
      if constexpr (chiplet_memory) {
        snprintf(sname, 100, "dram%d", h);
        if constexpr (!first_touch) {
          mem_config.ram_addr = [interleave, h](uint64_t addr) {
            return interleave.to_global(addr, h);
          };
        }
      } else {
        snprintf(sname, 100, "dram");
      }
      memsims_.push_back(Memory::Create(sname, mem_config));
    }
  }

  // The die-to-die link: a lane's request or response path is a series of
  // crossings, each the same link the hub build has. Each crossing ticks after
  // whatever feeds it, so it adds exactly its own latency. A chiplet's
  // bandwidth is split evenly over its L2 memory ports. A lane whose chiplet
  // has no link gets empty paths.
  constexpr uint32_t bw_share = VX_CFG_L2_MEM_PORTS;
  auto link_latency = [&](uint32_t lane) -> uint32_t {
    return is_slow(lane) ? VX_CFG_SLOW_CHIPLET_LINK_LATENCY : VX_CFG_DATA_LINK_LATENCY;
  };
  auto link_bw = [&](uint32_t lane) -> uint32_t {
    return is_slow(lane) ? VX_CFG_SLOW_CHIPLET_LINK_BW : VX_CFG_DATA_LINK_BW;
  };
  auto link_name = [&](const char* dir, uint32_t lane, uint32_t hop, uint32_t hops) {
    uint32_t cluster = lane / VX_CFG_L2_MEM_PORTS;
    uint32_t port = lane % VX_CFG_L2_MEM_PORTS;
    if (hops == 1) {
      snprintf(sname, 100, "data-link-%s%u-%u", dir, cluster, port);
    } else {
      snprintf(sname, 100, "data-link-%s%u-%u-hop%u", dir, cluster, port, hop);
    }
    return sname;
  };
  auto make_req_path = [&](uint32_t lane, uint32_t hops) {
    std::vector<BwLink<MemReq>::Ptr> path;
    for (uint32_t n = 0; lane_has_link(lane) && n < hops; ++n) {
      path.push_back(BwLink<MemReq>::Create(link_name("req", lane, n, hops), link_latency(lane),
                                            link_bw(lane), bw_share, data_link_req_size));
      if (n != 0) {
        path.at(n - 1)->Out.bind(&path.at(n)->In);
      }
    }
    return path;
  };
  auto make_rsp_path = [&](uint32_t lane, uint32_t hops) {
    std::vector<BwLink<MemRsp>::Ptr> path;
    for (uint32_t n = 0; lane_has_link(lane) && n < hops; ++n) {
      path.push_back(BwLink<MemRsp>::Create(link_name("rsp", lane, n, hops), link_latency(lane),
                                            link_bw(lane), bw_share, data_link_rsp_size));
      if (n != 0) {
        path.at(n - 1)->Out.bind(&path.at(n)->In);
      }
    }
    return path;
  };

  // Per-chiplet memory returns responses through an object built ahead of the
  // clusters: it ticks before their L2s, so a local response reaches its L2
  // on the cycle it would from an L3 wired straight to it.
  if constexpr (chiplet_memory) {
    {
      SimPlatform::LaunchKeepScope keep(CP_ON_L3 != 0);
      mem_return_ = MemHomeReturn::Create("mem-return", MemHomeReturn::Config{
        MEM_PARTITIONS, VX_CFG_L2_MEM_PORTS, CP_ON_L3 != 0, linked_chiplets});
    }
    if constexpr (data_link) {
      for (uint32_t k = 0; k < mem_lanes; ++k) {
        auto path = make_rsp_path(k, VX_CFG_MEM_REMOTE_HOPS);
        if (!path.empty()) {
          mem_return_->RemoteOut.at(k).bind(&path.front()->In);
          path.back()->Out.bind(&mem_return_->RemoteIn.at(k));
        }
        data_rsp_links_.push_back(std::move(path));
      }
    }
  }

  // create clusters
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    snprintf(sname, 100, "cluster%d", i);
    clusters_.at(i) = Cluster::Create(sname, i, this);
  }

  if constexpr (VX_CFG_NUM_CLUSTERS > 1) {
    gbar_unit_ = GbarUnit::Create("gbar", VX_CFG_NUM_CLUSTERS);
    for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
      clusters_.at(i)->gbar_fwd_out.bind(&gbar_unit_->arrive_in);
      gbar_unit_->resume_out.at(i).bind(&clusters_.at(i)->gbar_fwd_resume_in);
    }
  }

  // Launch bus: a registered, credit-gated lane from the KMU to each core's
  // dispatcher; CTAs cross into the core's domain through the slice, and
  // admission credits return to the KMU through a slice of their own.
  //
  // The lane and the credit return together model the control link to the
  // coordinator, VX_CFG_KMU_LINK_LATENCY cycles each way. The slices keep
  // their 1-cycle registered crossing; any further latency is a DelayBuffer on
  // the uncore side (before the lane slice, after the credit slice), the same
  // way the L2 link is built. At latency 1 no buffer is inserted, so the
  // launch bus is stock Vortex.
  static_assert(VX_CFG_KMU_LINK_LATENCY >= 1, "the control link needs a registered delay");
  // Local view has no control link on the launch path: each chiplet's KMU sits
  // next to its cores, so the stock 1-cycle registered crossing is all there is.
  constexpr uint32_t ctrl_link_extra = static_dispatch ? 0 : VX_CFG_KMU_LINK_LATENCY - 1;
  constexpr uint32_t cores_per_cluster = NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  auto kmu_of = [&](uint32_t core) -> Kmu::Ptr& {
    return kmus_.at(static_dispatch ? core / cores_per_cluster : 0);
  };
  auto kmu_lane = [&](uint32_t core) -> uint32_t {
    return static_dispatch ? core % cores_per_cluster : core;
  };
  for (uint32_t i = 0; i < total_cores; ++i) {
    snprintf(sname, 100, "kmu-lane%d", i);
    auto slice = RegSlice<kmu_req_t>::Create(sname, 1);
    auto* core = clusters_.at(i / cores_per_cluster)->get_core(i % cores_per_cluster);
    if constexpr (ctrl_link_extra != 0) {
      snprintf(sname, 100, "kmu-link-req%d", i);
      auto link = DelayBuffer<kmu_req_t>::Create(sname, ctrl_link_extra);
      kmu_of(i)->bus_out.at(kmu_lane(i)).bind(&link->In);
      link->Out.bind(&slice->In);
    } else {
      kmu_of(i)->bus_out.at(kmu_lane(i)).bind(&slice->In);
    }
    slice->Out.bind(&core->scheduler().cta_dispatcher()->bus_in);
    snprintf(sname, 100, "kmu-credit%d", i);
    RegSlice<uint8_t>::Ptr cslice;
    {
      // The return slice is owned by the sending core's partition so its
      // output is the registered crossing back into the uncore domain.
      SimPlatform::DomainScope core_scope(core);
      cslice = RegSlice<uint8_t>::Create(sname, 1);
    }
    core->scheduler().cta_dispatcher()->credit_out.bind(&cslice->In);
    if constexpr (ctrl_link_extra != 0) {
      snprintf(sname, 100, "kmu-link-credit%d", i);
      auto link = DelayBuffer<uint8_t>::Create(sname, ctrl_link_extra);
      cslice->Out.bind(&link->In);
      link->Out.bind(&kmu_of(i)->credit_in.at(kmu_lane(i)));
    } else {
      cslice->Out.bind(&kmu_of(i)->credit_in.at(kmu_lane(i)));
    }
  }

  boundary_.local_view = static_dispatch;
  // Completion returns, wired like the credit returns: across the control link
  // to a central KMU, the stock on-die crossing to a chiplet's own KMU.
  if constexpr (VX_CFG_KERNEL_BOUNDARY != 0) {
    for (uint32_t i = 0; i < total_cores; ++i) {
      auto* core = clusters_.at(i / cores_per_cluster)->get_core(i % cores_per_cluster);
      snprintf(sname, 100, "kmu-done%d", i);
      RegSlice<uint64_t>::Ptr dslice;
      {
        SimPlatform::DomainScope core_scope(core);
        dslice = RegSlice<uint64_t>::Create(sname, 1);
      }
      core->scheduler().cta_dispatcher()->done_out.bind(&dslice->In);
      if constexpr (ctrl_link_extra != 0) {
        snprintf(sname, 100, "kmu-link-done%d", i);
        auto link = DelayBuffer<uint64_t>::Create(sname, ctrl_link_extra);
        dslice->Out.bind(&link->In);
        link->Out.bind(&kmu_of(i)->done_in.at(kmu_lane(i)));
      } else {
        dslice->Out.bind(&kmu_of(i)->done_in.at(kmu_lane(i)));
      }
    }
  }

  // Per-chiplet memory routes every request to its page's home partition. The
  // router ticks after the clusters' L2s and before the partitions, so a local
  // request reaches its partition on the cycle it would reach a wired L3.
  if constexpr (chiplet_memory) {
    {
      SimPlatform::LaunchKeepScope keep(CP_ON_L3 != 0);
      mem_router_ = MemHomeRouter::Create("mem-router", MemHomeRouter::Config{
        MEM_PARTITIONS, VX_CFG_L2_MEM_PORTS, CP_ON_L3 != 0, first_touch,
        log2ceil(VX_CFG_MEM_PAGE_SIZE), linked_chiplets, VX_CFG_MEM_TIE_SEED,
        VX_CFG_MEM_CODE_LOCAL != 0});
    }
    if constexpr (data_link) {
      for (uint32_t k = 0; k < mem_lanes; ++k) {
        auto path = make_req_path(k, VX_CFG_MEM_REMOTE_HOPS);
        if (!path.empty()) {
          mem_router_->RemoteOut.at(k).bind(&path.front()->In);
          path.back()->Out.bind(&mem_router_->RemoteIn.at(k));
        }
        data_req_links_.push_back(std::move(path));
      }
    }
  }

  // create L3 cache, one per memory partition; when L3 is enabled it is the
  // LLC, otherwise it is a transparent bypass arbiter and the L2 (or L1) is the
  // LLC. A per-chiplet partition is the last level for the pages homed there.
  {
    SimPlatform::LaunchKeepScope keep(CP_ON_L2 != 0 || CP_ON_L3 != 0);
    for (uint32_t h = 0; h < MEM_PARTITIONS; ++h) {
      if constexpr (chiplet_memory) {
        snprintf(sname, 100, "l3cache%d", h);
      } else {
        snprintf(sname, 100, "l3cache");
      }
      l3caches_.push_back(Cache::Create(sname, Cache::Config{
        !VX_CFG_L3_ENABLED,
        L3_PARTITION_SIZE,               // size
        log2ceil(VX_CFG_L3_LINE_SIZE),   // L
        log2ceil(VX_CFG_L3_SECTOR_SIZE), // S
        log2ceil(VX_CFG_L2_SECTOR_SIZE), // W
        VX_CFG_L3_NUM_WAYS,              // ways
        log2ceil(VX_CFG_L3_NUM_BANKS),   // B
        VX_CFG_XLEN,                     // address bits
        L3_CACHE_REQS,                   // request size
        VX_CFG_L3_MEM_PORTS,             // memory ports
        VX_CFG_L3_WRITEBACK,             // write-back
        false,                    // write response
        VX_CFG_L3_MSHR_SIZE,             // mshr size
        VX_CFG_L3_LATENCY,               // pipeline latency
        VX_CFG_L3_REPL_POLICY,           // replacement policy
        VX_CFG_L3_ENABLED != 0,          // is_llc when L3 is the LLC
        true,                            // non-cacheable bypass
        false,                           // bank_hash
        L3_SHARED_LLC,                   // shared_llc
        VX_CFG_L3_LAZY_FETCH != 0,       // lazy_fetch
        true,                            // core-response register (behind the bypass layer)
        0,                               // read_merge
        CP_ON_L3 != 0,                   // write_around
        VX_CFG_L3_MRSQ_SIZE != 0,        // memory-response queue
      }));
    }
  }

#if VX_CFG_EXT_A_ENABLED
  // Build-time invariant: every cache above the LLC must be write-through.
  // A write-back intermediate could absorb a store without the LLC seeing it;
  // a later SC on the same line would spuriously succeed (RVA permits
  // spurious failure, not spurious success).
#if VX_CFG_L3_ENABLED
  static_assert(!VX_CFG_DCACHE_WRITEBACK, "AMO requires write-through L1 (VX_CFG_DCACHE_WRITEBACK=0) when L3 is the LLC");
  static_assert(!VX_CFG_L2_WRITEBACK,     "AMO requires write-through L2 (VX_CFG_L2_WRITEBACK=0) when L3 is the LLC");
#elif VX_CFG_L2_ENABLED
  static_assert(!VX_CFG_DCACHE_WRITEBACK, "AMO requires write-through L1 (VX_CFG_DCACHE_WRITEBACK=0) when L2 is the LLC");
  // L1 is unconstrained when L1 itself is the LLC.
#endif

  // Non-LLC AMO passthrough: AmoProbe entries probe-and-invalidate the local
  // line then forward via mem_req_out tagged with AMO_PASSTHRU_TAG_FLAG so
  // the response routes back to core_rsp_out without installing a fill.
  // L1-only builds keep the dcache as the LLC and never enter this path.
#endif

  // connect L3 core interfaces
  if constexpr (chiplet_memory) {
    // Lane k of the router and of the return side is slot k of every
    // partition: the clusters' L2 memory ports, then the CP's DMA port.
    for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
      for (uint32_t j = 0; j < VX_CFG_L2_MEM_PORTS; ++j) {
        uint32_t k = i * VX_CFG_L2_MEM_PORTS + j;
        clusters_.at(i)->mem_req_out.at(j).bind(&mem_router_->ReqIn.at(k));
        mem_return_->RspOut.at(k).bind(&clusters_.at(i)->mem_rsp_in.at(j));
      }
    }
    for (uint32_t h = 0; h < MEM_PARTITIONS; ++h) {
      for (uint32_t k = 0; k < L3_CACHE_REQS; ++k) {
        mem_router_->ReqOut.at(h * L3_CACHE_REQS + k).bind(&l3caches_.at(h)->core_req_in.at(k));
        l3caches_.at(h)->core_rsp_out.at(k).bind(&mem_return_->RspIn.at(h * L3_CACHE_REQS + k));
      }
    }
  } else {
    for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
      for (uint32_t j = 0; j < VX_CFG_L2_MEM_PORTS; ++j) {
        uint32_t k = i * VX_CFG_L2_MEM_PORTS + j;
        auto& l3_req = l3caches_.at(0)->core_req_in.at(k);
        auto& l3_rsp = l3caches_.at(0)->core_rsp_out.at(k);
        // Die-to-die data link between this chiplet's L2 and the shared L3.
        auto req_path = make_req_path(k, 1);
        auto rsp_path = make_rsp_path(k, 1);
        if (!req_path.empty()) {
          clusters_.at(i)->mem_req_out.at(j).bind(&req_path.front()->In);
          req_path.back()->Out.bind(&l3_req);
          l3_rsp.bind(&rsp_path.front()->In);
          rsp_path.back()->Out.bind(&clusters_.at(i)->mem_rsp_in.at(j));
        } else {
          clusters_.at(i)->mem_req_out.at(j).bind(&l3_req);
          l3_rsp.bind(&clusters_.at(i)->mem_rsp_in.at(j));
        }
        if constexpr (data_link) {
          data_req_links_.push_back(std::move(req_path));
          data_rsp_links_.push_back(std::move(rsp_path));
        }
      }
    }
  }

#ifdef VX_CFG_VM_ENABLE
  // Device-level walker: every cluster's L2-TLB miss link folds through the
  // mux into one shared Ptw whose PTE fetches ride the LLC.
  dev_ptw_ = Ptw::Create("dev-ptw");
  dev_ptw_mux_ = PtwMux::Create("dev-ptwmux", VX_CFG_NUM_CLUSTERS);
  for (uint32_t i = 0; i < VX_CFG_NUM_CLUSTERS; ++i) {
    clusters_.at(i)->ptw_req_out().bind(&dev_ptw_mux_->ReqIn.at(i));
    dev_ptw_mux_->RspOut.at(i).bind(&clusters_.at(i)->ptw_rsp_in());
  }
  dev_ptw_mux_->ReqOut.bind(&dev_ptw_->ReqIn);
  dev_ptw_->RspOut.bind(&dev_ptw_mux_->RspIn);
  // PTE fetches ride the LLC: the single cluster's L2 when that L2 is the
  // LLC (PTW_ON_L2), the L3's dedicated client slot otherwise.
  if constexpr (PTW_ON_L2 != 0) {
    dev_ptw_->MemReqOut.bind(&clusters_.at(0)->ptw_mem_req_in());
    clusters_.at(0)->ptw_mem_rsp_out().bind(&dev_ptw_->MemRspIn);
  } else {
    dev_ptw_->MemReqOut.bind(&l3caches_.at(0)->core_req_in.at(VX_CFG_L3_PTW_IDX));
    l3caches_.at(0)->core_rsp_out.at(VX_CFG_L3_PTW_IDX).bind(&dev_ptw_->MemRspIn);
  }
#endif

  // The CP DMA's client slot on the shared last-level cache.
  if constexpr (CP_ON_L2 != 0 || CP_ON_L3 != 0) {
    SimPlatform::LaunchKeepScope keep(true);
    cp_llc_port_ = CpLlcPort::Create("cp-llc-port");
    if constexpr (CP_ON_L2 != 0) {
      cp_llc_port_->MemReqOut.bind(&clusters_.at(0)->cp_mem_req_in());
      clusters_.at(0)->cp_mem_rsp_out().bind(&cp_llc_port_->MemRspIn);
    } else if constexpr (chiplet_memory) {
      cp_llc_port_->MemReqOut.bind(&mem_router_->ReqIn.at(L3_CP_IDX));
      mem_return_->RspOut.at(L3_CP_IDX).bind(&cp_llc_port_->MemRspIn);
    } else {
      cp_llc_port_->MemReqOut.bind(&l3caches_.at(0)->core_req_in.at(L3_CP_IDX));
      l3caches_.at(0)->core_rsp_out.at(L3_CP_IDX).bind(&cp_llc_port_->MemRspIn);
    }
  }

  // connect L3 memory interfaces
  for (uint32_t h = 0; h < MEM_PARTITIONS; ++h) {
    for (uint32_t i = 0; i < VX_CFG_L3_MEM_PORTS; ++i) {
      l3caches_.at(h)->mem_req_out.at(i).bind(&memsims_.at(h)->mem_req_in.at(i));
      memsims_.at(h)->mem_rsp_out.at(i).bind(&l3caches_.at(h)->mem_rsp_in.at(i));
    }
  }

  // set up memory profiling; the counters cover every partition's memory
  for (auto& memsim : memsims_) {
    for (uint32_t i = 0; i < VX_CFG_L3_MEM_PORTS; ++i) {
      memsim->mem_req_in.at(i).tx_callback([&](const MemReq& req, uint64_t cycle){
        __unused (cycle);
        perf_mem_reads_  += !req.is_write();
        perf_mem_writes_ += req.is_write();
        perf_mem_pending_reads_ += !req.is_write();
      });
      memsim->mem_rsp_out.at(i).tx_callback([&](const MemRsp&, uint64_t cycle){
        __unused (cycle);
        --perf_mem_pending_reads_;
      });
    }
  }

#ifndef NDEBUG
  // dump device configuration
  std::cout << "CONFIGS:"
            << " num_threads=" << VX_CFG_NUM_THREADS
            << ", num_warps=" << VX_CFG_NUM_WARPS
            << ", num_cores=" << VX_CFG_NUM_CORES
            << ", num_clusters=" << VX_CFG_NUM_CLUSTERS
            << ", socket_size=" << VX_CFG_SOCKET_SIZE
            << ", local_mem_base=0x" << std::hex << VX_MEM_LMEM_BASE_ADDR << std::dec
            << ", num_barriers=" << VX_CFG_NUM_BARRIERS
            << std::endl;
#endif
  // reset the device
  this->reset();
}

ProcessorImpl::~ProcessorImpl() {
  SimPlatform::instance().finalize();
}

void ProcessorImpl::attach_ram(RAM* ram) {
  ram_ = ram;
  // every partition's memory backs onto the one RAM: a single address space
  for (auto& memsim : memsims_) {
    memsim->attach_ram(ram);
  }
#ifdef VX_CFG_EXT_RTU_ENABLE
  rtu::raylog::attach_ram(ram);
#endif
}

void ProcessorImpl::flush_caches(bool l1_only) {
  // Cache hierarchy is drained inside-out: issue all L1 flush_begin() calls
  // up-front so icache, dcache, and graphics caches flush in parallel, then
  // tick until all surfaces report flush_done().

  // L1 surfaces: dcache + icache + graphics caches.
  // Write-through surfaces early-exit in Cache::flush_begin().
  for (auto& cluster : clusters_) {
    cluster->dcache_flush_begin(l1_only);
    cluster->icache_flush_begin();
#ifdef VX_CFG_EXT_TEX_ENABLE
    cluster->tcache_flush_begin();
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
    cluster->rcache_flush_begin();
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
    cluster->ocache_flush_begin();
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
    cluster->rtcache_flush_begin();
#endif
  }
  while (true) {
    bool all_done = true;
    for (auto& cluster : clusters_) {
      if (!cluster->dcache_flush_done()) { all_done = false; break; }
      if (!cluster->icache_flush_done()) { all_done = false; break; }
#ifdef VX_CFG_EXT_TEX_ENABLE
      if (!cluster->tcache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_RASTER_ENABLE
      if (!cluster->rcache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_OM_ENABLE
      if (!cluster->ocache_flush_done()) { all_done = false; break; }
#endif
#ifdef VX_CFG_EXT_RTU_ENABLE
      if (!cluster->rtcache_flush_done()) { all_done = false; break; }
#endif
    }
    if (all_done && SimPlatform::instance().idle())
      break;
    SimPlatform::instance().tick();
  }

  // L2 caches.
  for (auto& cluster : clusters_) {
    cluster->l2_flush_begin(l1_only);
  }
  while (true) {
    bool all_done = true;
    for (auto& cluster : clusters_) {
      if (!cluster->l2_flush_done()) { all_done = false; break; }
    }
    if (all_done && SimPlatform::instance().idle())
      break;
    SimPlatform::instance().tick();
  }

  // L3 caches: the single hub L3, or every memory partition's.
  for (auto& l3cache : l3caches_) {
    l3cache->flush_begin(l1_only);
  }
  while (true) {
    bool all_done = true;
    for (auto& l3cache : l3caches_) {
      all_done &= l3cache->flush_done();
    }
    if (all_done && SimPlatform::instance().idle()) {
      break;
    }
    SimPlatform::instance().tick();
  }
}

void ProcessorImpl::start_kmus() {
  for (auto& k : kmus_) {
    k->set_table(dispatch_table_.get(), launch_count_);
    k->start();
  }
  ++launch_count_;
}

int ProcessorImpl::run() {
  this->launch_reset();
  this->start_kmus();
  this->forward_delegated_launch();

  // CS254A launch accounting. A core's cycle counter (MCYCLE, and so the
  // runtime's PERF line) advances only while the core has work, so it leaves
  // out the launch overhead this study measures: cycles a core waits for its
  // first CTA, for the next CTA over the control link, and after its last
  // warp. Measure the launch's wall-clock cycles here instead, and count each
  // core's idle cycles as wall-clock minus busy.
  constexpr uint32_t cores_per_cluster = NUM_SOCKETS * VX_CFG_SOCKET_SIZE;
  constexpr uint32_t total_cores = VX_CFG_NUM_CLUSTERS * cores_per_cluster;
  auto core_busy = [&](uint32_t i) {
    return clusters_.at(i / cores_per_cluster)->get_core(i % cores_per_cluster)->perf_stats().cycles;
  };
  std::vector<uint64_t> busy_start(total_cores);
  for (uint32_t i = 0; i < total_cores; ++i) {
    busy_start[i] = core_busy(i);
  }
  uint64_t start_cycle = SimPlatform::instance().cycles();
  for (auto& path : data_req_links_) {
    for (auto& l : path) {
      l->clear_stats();
    }
  }
  for (auto& path : data_rsp_links_) {
    for (auto& l : path) {
      l->clear_stats();
    }
  }
  if (mem_router_) {
    mem_router_->clear_launch_stats();
  }

  bool done;
  int exitcode = 0;
  do {
    SimPlatform::instance().tick();
    bool any_running = false;
    for (auto cluster : clusters_) {
      if (cluster->running()) {
        any_running = true;
      } else {
        exitcode |= cluster->get_exitcode();
      }
    }
#ifdef VX_CFG_VM_ENABLE
    // A walk in flight holds no channel packet while it waits on memory,
    // so quiescence must ask the device walker directly.
    if (dev_ptw_->busy()) {
      any_running = true;
    }
#endif
    // A page fault kills its accesses. Most warps drain on the kill
    // responses, but one on a path that owes no response (an instruction
    // fetch) would stall forever: end the launch as soon as a fault is
    // latched and the fabric is quiet, and let the host read the report.
    bool faulted = this->mmu_fault_pending();
    // Stop only when cores are idle AND the platform holds no undelivered
    // work: cache pipelines wrap a SimChannel inside TFifo, so cache-pipe
    // state (and any in-flight cache→memory writethrough) shows up in
    // idle(), as do launch-lane CTAs and barrier hops between domains.
    done = (!any_running || faulted) && SimPlatform::instance().idle();
    if constexpr (VX_CFG_KERNEL_BOUNDARY != 0) {
      done = done && (faulted || this->kmus_finished());
    }
    perf_mem_latency_ += perf_mem_pending_reads_;
  } while (!done);
  if constexpr (VX_CFG_KERNEL_BOUNDARY != 0) {
    this->end_kernel(start_cycle);
  }

  uint64_t wall_cycles = SimPlatform::instance().cycles() - start_cycle;
  uint64_t idle_cycles = 0;
  for (uint32_t i = 0; i < total_cores; ++i) {
    uint64_t busy = core_busy(i) - busy_start[i];
    idle_cycles += (wall_cycles > busy) ? (wall_cycles - busy) : 0;
  }
  // The launch report (LAUNCH, BOUNDARY, CTRLLINK, DATALINK, MEMHOME lines)
  // is always plain decimal: the host program shares std::cout and may have
  // left it in hex. Its own formatting is restored after the report.
  const auto report_flags = std::cout.flags();
  std::cout.flags(std::ios_base::dec);
  std::cout << "LAUNCH: wall_cycles=" << wall_cycles
            << ", core_idle_cycles=" << idle_cycles
            << ", cores=" << total_cores << std::endl;
  if constexpr (VX_CFG_CHIPLET_DISPATCH == 1 || VX_CFG_CHIPLET_DISPATCH == 2) {
    std::cout << "LAUNCH: dispatch=" << (VX_CFG_CHIPLET_DISPATCH == 1 ? "contiguous" : "interleaved")
              << ", ctas_per_chiplet=";
    for (uint32_t k = 0; k < kmus_.size(); ++k) {
      std::cout << (k ? "," : "") << kmus_[k]->issued();
    }
    std::cout << std::endl;
  } else if constexpr (VX_CFG_CHIPLET_DISPATCH == 3) {
    auto& ctas = kmus_.at(0)->chiplet_ctas();
    auto& stolen = kmus_.at(0)->chiplet_stolen();
    std::cout << "LAUNCH: dispatch=rebalance, base="
              << (VX_CFG_REBALANCE_BASE == 0 ? "contiguous"
                  : VX_CFG_REBALANCE_BASE == 1 ? "interleaved" : "table")
              << ", pool_pct=" << VX_CFG_REBALANCE_POOL << ", ctas_per_chiplet=";
    for (uint32_t k = 0; k < ctas.size(); ++k) {
      std::cout << (k ? "," : "") << ctas[k];
    }
    std::cout << ", stolen_per_chiplet=";
    for (uint32_t k = 0; k < stolen.size(); ++k) {
      std::cout << (k ? "," : "") << stolen[k];
    }
    if constexpr (VX_CFG_REBALANCE_BASE == 2) {
      std::cout << ", entries=" << kmus_.at(0)->table_entries()
                << ", pinned=" << kmus_.at(0)->table_pinned();
    }
    std::cout << std::endl;
  } else if constexpr (VX_CFG_CHIPLET_DISPATCH == 4) {
    std::cout << "LAUNCH: dispatch=table, entries=" << kmus_.at(0)->table_entries()
              << ", pinned=" << kmus_.at(0)->table_pinned() << ", ctas_per_chiplet=";
    for (uint32_t k = 0; k < kmus_.size(); ++k) {
      std::cout << (k ? "," : "") << kmus_[k]->issued();
    }
    std::cout << std::endl;
  }
  if constexpr (VX_CFG_KERNEL_BOUNDARY != 0) {
    this->print_boundary();
  }

  if (!data_req_links_.empty()) {
    uint32_t links = 0;
    for (auto& path : data_req_links_) {
      links += path.empty() ? 0 : 1;
    }
    std::cout << "DATALINK: clusters=" << VX_CFG_NUM_CLUSTERS
              << ", ports_per_cluster=" << VX_CFG_L2_MEM_PORTS
              << ", links=" << links << std::endl;
  }
  // Per-link traffic for this launch. req kinds: rd (LD), wr (ST), amo, other.
  // rsp: read responses. Each pair is messages/bytes. Every crossing of a path
  // carries the same messages, counted once; bandwidth stalls add up over them.
  // wr_real_bytes and amo_real_bytes charge each write and atomic its header
  // and the data bytes its byte mask enables, not a full block.
  for (uint32_t k = 0; k < data_req_links_.size(); ++k) {
    if (data_req_links_[k].empty()) {
      continue;
    }
    const auto& q = data_req_links_[k].front()->stats();
    const auto& r = data_rsp_links_[k].front()->stats();
    uint64_t q_stall = 0, r_stall = 0;
    for (auto& l : data_req_links_[k]) {
      q_stall += l->stats().bw_stall_cycles;
    }
    for (auto& l : data_rsp_links_[k]) {
      r_stall += l->stats().bw_stall_cycles;
    }
    // Links are created cluster-major, one per L2 memory port.
    std::cout << "DATALINK: link=" << k
              << " cluster=" << (k / VX_CFG_L2_MEM_PORTS)
              << " port=" << (k % VX_CFG_L2_MEM_PORTS)
              << " req_rd=" << q.msgs[0] << "/" << q.bytes[0]
              << " req_wr=" << q.msgs[1] << "/" << q.bytes[1]
              << " req_amo=" << q.msgs[2] << "/" << q.bytes[2]
              << " req_other=" << q.msgs[3] << "/" << q.bytes[3]
              << " rsp_rd=" << r.msgs[0] << "/" << r.bytes[0]
              << " req_bw_stall=" << q_stall
              << " rsp_bw_stall=" << r_stall
              << " wr_real_bytes=" << q.real_bytes[1]
              << " amo_real_bytes=" << q.real_bytes[2] << std::endl;
  }

  // Per-chiplet memory: this launch's requests from each chiplet's L2 by the
  // home of their page, and the pages homed at each chiplet so far.
  if constexpr (VX_CFG_CHIPLET_MEMORY != 0) {
    std::cout << "MEMHOME: mode=per-chiplet"
              << ", placement=" << ((VX_CFG_MEM_PLACEMENT == 1) ? "first-touch" : "interleaved")
              << ", page_size=" << VX_CFG_MEM_PAGE_SIZE
              << ", remote_hops=" << VX_CFG_MEM_REMOTE_HOPS
              << ", partitions=" << MEM_PARTITIONS
              << ", tie_seed=" << VX_CFG_MEM_TIE_SEED
              << ", code_local=" << VX_CFG_MEM_CODE_LOCAL << std::endl;
    const auto& stats = mem_router_->stats();
    for (uint32_t k = 0; k < stats.size(); ++k) {
      const auto& s = stats[k];
      std::cout << "MEMHOME: chiplet=" << k
                << " pages=" << s.pages
                << " local_rd=" << s.local_rd
                << " local_wr=" << s.local_wr
                << " remote_rd=" << s.remote_rd
                << " remote_wr=" << s.remote_wr << std::endl;
    }
  }
  std::cout.flags(report_flags);

  return exitcode;
}

bool ProcessorImpl::kmus_finished() const {
  for (auto& k : kmus_) {
    if (!k->finished())
      return false;
  }
  return true;
}

void ProcessorImpl::end_kernel(uint64_t start_cycle) {
  // The barrier between local-view chiplets is computed from the cycle each
  // KMU finished, not sent as messages: it is one message per chiplet with
  // nothing to contend with. Cycles count from the launch's start.
  constexpr uint64_t L = VX_CFG_KMU_LINK_LATENCY;
  auto& b = boundary_;
  uint64_t last_finish = 0;
  b.last_retire = 0;
  b.ctas = b.credits = b.completions = 0;
  b.complete = true;
  for (auto& k : kmus_) {
    // a launch cut short by a page fault leaves KMUs unfinished
    if (k->finished()) {
      last_finish = std::max(last_finish, k->finish_cycle() - start_cycle);
    } else {
      b.complete = false;
    }
    if (k->completed() != 0) {
      b.last_retire = std::max(b.last_retire, k->last_retire() - start_cycle);
    }
    b.ctas        += k->issued();
    b.credits     += k->credits_received();
    b.completions += k->completed();
  }
  if (VX_CFG_NUM_CLUSTERS == 1 || !b.local_view) {
    // one die, or a central KMU that hears every completion itself
    b.kernel_end = last_finish;
  } else if constexpr (VX_CFG_LOCAL_BARRIER == 0) {
    b.kernel_end = last_finish + 2 * L;
  } else if constexpr (VX_CFG_LOCAL_BARRIER == 1) {
    b.kernel_end = last_finish + L;
  } else {
    b.kernel_end = last_finish + VX_CFG_HOST_RTT;
  }
  b.drain_end = SimPlatform::instance().cycles() - start_cycle;
  if (!b.complete) {
    // The launch ended before the kernel did (a fault): there is no next
    // kernel to wait for, so it ends where it stopped.
    b.kernel_end = b.drain_end;
  }
  // The cores sit idle until the next kernel could start.
  while (SimPlatform::instance().cycles() - start_cycle < b.kernel_end) {
    SimPlatform::instance().tick();
  }
}

void ProcessorImpl::print_boundary() const {
  static_assert(VX_CFG_LOCAL_BARRIER >= 0 && VX_CFG_LOCAL_BARRIER <= 2, "VX_CFG_LOCAL_BARRIER is 0, 1 or 2");
  // Die-to-die control messages of this launch, each counted once per
  // crossing; a message that stays on its die counts 0. Central KMU: every
  // CTA, credit and completion crosses; its CTA message carries the whole
  // descriptor. Local view: launch lanes, credits and completions are on-die,
  // the descriptor goes once to each chiplet, and the barrier sends a done and
  // a go per chiplet through the hub (or the host interface on the hub), or a
  // done from each chiplet to each other chiplet over direct links. With one
  // cluster there is no die to cross: the mode is monolithic and every count
  // is 0. Part of run()'s launch report, which prints in decimal.
  constexpr bool monolithic = (VX_CFG_NUM_CLUSTERS == 1);
  const auto& b = boundary_;
  uint64_t C = kmus_.size();
  uint64_t barrier = 0;
  if (b.local_view && !monolithic) {
    barrier = (VX_CFG_LOCAL_BARRIER == 1) ? C * (C - 1) : 2 * C;
  }
  bool central = !b.local_view && !monolithic;
  const char* mode = monolithic ? "monolithic"
                   : !b.local_view ? "coordinator"
                   : (VX_CFG_LOCAL_BARRIER == 0) ? "hub"
                   : (VX_CFG_LOCAL_BARRIER == 1) ? "direct" : "host";
  std::cout << "BOUNDARY: mode=" << mode
            << ", last_retire=" << b.last_retire
            << ", kernel_end=" << b.kernel_end
            << ", drain_end=" << b.drain_end
            << ", boundary_cycles="
            << ((b.complete && b.kernel_end > b.last_retire) ? b.kernel_end - b.last_retire : 0);
  if (!b.complete) {
    std::cout << ", incomplete=1";
  }
  std::cout << std::endl;
  std::cout << "CTRLLINK: cta=" << (central ? b.ctas : 0)
            << ", credit=" << (central ? b.credits : 0)
            << ", completion=" << (central ? b.completions : 0)
            << ", barrier=" << barrier
            << ", descriptor=" << ((b.local_view && !monolithic) ? C : 0) << std::endl;
}

void ProcessorImpl::cp_mem_write(uint64_t addr, const void* src, uint64_t size, bool noalloc) {
  this->cp_mem_transfer(addr, static_cast<const uint8_t*>(src), nullptr, size, noalloc);
}

void ProcessorImpl::cp_mem_read(uint64_t addr, void* dst, uint64_t size) {
  this->cp_mem_transfer(addr, nullptr, static_cast<uint8_t*>(dst), size, false);
}

void ProcessorImpl::cp_mem_transfer(uint64_t addr, const uint8_t* src, uint8_t* dst, uint64_t size, bool noalloc) {
  __assert(cp_llc_port_, "no CP port on the last-level cache");
  if (!platform_reset_) {
    this->reset();
  }
  while (size != 0) {
    uint32_t offset = uint32_t(addr % CP_MEM_DATA_SIZE);
    uint32_t n = uint32_t(std::min<uint64_t>(size, CP_MEM_DATA_SIZE - offset));
    cp_llc_port_->push(addr - offset, src, dst, offset, n, noalloc);
    addr += n;
    size -= n;
    if (src) {
      src += n;
    }
    if (dst) {
      dst += n;
    }
  }
  while (!cp_llc_port_->idle()) {
    SimPlatform::instance().tick();
  }
  this->llc_keep_lines();
}

void ProcessorImpl::launch_reset() {
  if (!cp_llc_port_) {
    this->reset();
    return;
  }
  // The launch fence follows the CP's DMA writes, and the kernel starts once
  // the last-level cache has taken them. A write that missed still has its
  // line fill in flight, as on the hardware, so the memory side keeps its
  // state across the reset and the kernel meets those fills.
  if (cp_llc_port_->writes_pending()) {
    cp_llc_port_->fence();
  }
  while (!cp_llc_port_->idle()) {
    SimPlatform::instance().tick();
  }
  // Under first touch, DMA to a page no chiplet has referenced yet goes around
  // the caches to one partition's DRAM. The kernel may home that page at
  // another partition and fill it from that partition's DRAM, a path with no
  // ordering against the first: those writes must have landed before it starts.
  if constexpr (VX_CFG_CHIPLET_MEMORY != 0 && VX_CFG_MEM_PLACEMENT == 1) {
    while (!SimPlatform::instance().idle()) {
      SimPlatform::instance().tick();
    }
  }
  SimPlatform::instance().reset_launch();
  platform_reset_ = true;
  // The perf_mem_* counters survive: the MPM counters run from device reset.
  is_cycle_initialized_ = false;
}

void ProcessorImpl::llc_keep_lines() {
  if constexpr (CP_ON_L2 != 0) {
    clusters_.at(0)->l2_keep_lines();
  } else {
    for (auto& l3cache : l3caches_) {
      l3cache->keep_lines();
    }
  }
}

bool ProcessorImpl::mmu_fault_pending() const {
#ifdef VX_CFG_VM_ENABLE
  return dev_ptw_->fault_info().valid;
#else
  return false;
#endif
}

void ProcessorImpl::forward_delegated_launch() {
#ifdef VX_CFG_EXT_RASTER_ENABLE
  if (kmus_.at(0)->launch_delegated()) {
    for (auto& cluster : clusters_) {
      cluster->raster_core()->frame_kick();
    }
  }
#endif
}

void ProcessorImpl::reset() {
  SimPlatform::instance().reset();
  platform_reset_ = true;
  // The perf_mem_* counters survive: the MPM counters run from device reset.
  perf_mem_pending_reads_ = 0;
  is_cycle_initialized_ = false;
}

bool ProcessorImpl::cycle() {
  // Lazy first-call init mirrors run()'s top-of-loop sequence so the
  // external driver doesn't need to choreograph reset + kmu start
  // separately. A reset clears is_cycle_initialized_ so a back-to-back
  // kernel launch re-dispatches.
  if (!is_cycle_initialized_) {
    this->launch_reset();
    this->start_kmus();
    this->forward_delegated_launch();
    is_cycle_initialized_ = true;
  }
  SimPlatform::instance().tick();
  perf_mem_latency_ += perf_mem_pending_reads_;
  return this->any_running();
}

int ProcessorImpl::dcr_write(uint32_t addr, uint32_t value) {
  // KMU DCRs route to the KMU and are not broadcast to cores.
  bool is_kmu_dcr = (addr >= VX_DCR_KMU_STATE_BEGIN && addr < VX_DCR_KMU_STATE_END);
  if (is_kmu_dcr) {
    for (auto& k : kmus_) k->dcr_write(addr, value); // host broadcasts the descriptor
    return 0;
  }
  if (addr == VX_DCR_BASE_CACHE_FLUSH) {
    // The flush itself runs on the per-core reads.
    flush_l1_only_ = (value & VX_CACHE_FLUSH_L1_ONLY) != 0;
    return 0;
  }
#ifdef VX_CFG_VM_ENABLE
  // Device SATP for the shared walker complex, assembled from two
  // 32-bit halves and fanned out to every cluster on the high write.
  if (addr == VX_DCR_MMU_SATP_LO) {
    mmu_satp_ = (mmu_satp_ & ~uint64_t(0xFFFFFFFF)) | value;
    return 0;
  }
  if (addr == VX_DCR_MMU_FAULT_INFO) {
    // Write-to-clear: the host drops the report once it has read it, so a
    // fault raised by one launch stays readable across the next one's reset.
    dev_ptw_->clear_fault();
    return 0;
  }
  if (addr == VX_DCR_MMU_SATP_HI) {
    mmu_satp_ = (mmu_satp_ & 0xFFFFFFFF) | ((uint64_t)value << 32);
    dev_ptw_->set_satp(mmu_satp_);
    for (auto& cluster : clusters_) {
      cluster->set_mmu_satp(mmu_satp_);
    }
    return 0;
  }
#endif
  for (auto& cluster : clusters_) {
    int ret = cluster->dcr_write(addr, value);
    if (ret != 0)
      return ret;
  }
  return 0;
}

int ProcessorImpl::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  if (addr == VX_DCR_BASE_CACHE_FLUSH) {
    // After flush_caches() returns every dirty line of the flushed levels has
    // reached the backing RAM; an L1-only flush leaves the shared last-level
    // cache in place.
    this->flush_caches(flush_l1_only_);
    *value = 0;
    return 0;
  }
#ifdef VX_CFG_VM_ENABLE
  if (addr == VX_DCR_MMU_FAULT_VA
   || addr == VX_DCR_MMU_FAULT_VA_HI
   || addr == VX_DCR_MMU_FAULT_INFO) {
    // The device walker owns the (single) fault latch; it clears on
    // reset, so each launch starts with a clean report.
    *value = 0;
    const auto& f = dev_ptw_->fault_info();
    if (f.valid) {
      if (addr == VX_DCR_MMU_FAULT_INFO) {
        *value = VX_MMU_FAULT_VALID
               | (((uint32_t)f.access << VX_MMU_FAULT_ACCESS_SH) & VX_MMU_FAULT_ACCESS)
               | (f.amo ? VX_MMU_FAULT_AMO : 0u);
      } else if (addr == VX_DCR_MMU_FAULT_VA) {
        *value = (uint32_t)f.va;
      } else {
        *value = (uint32_t)(f.va >> 32);
      }
    }
    return 0;
  }
#endif
  for (auto& cluster : clusters_) {
    int ret = cluster->dcr_read(addr, tag, value);
    if (ret != 0)
      return ret;
  }
  return 0;
}

Core* ProcessorImpl::get_first_core() const {
  if (clusters_.empty()) return nullptr;
  return clusters_.at(0)->get_core(0);
}

bool ProcessorImpl::any_running() const {
  for (auto& cluster : clusters_) {
    if (cluster->running()) return true;
  }
  return !SimPlatform::instance().idle();
}

ProcessorImpl::PerfStats ProcessorImpl::perf_stats() const {
  ProcessorImpl::PerfStats perf;
  perf.mem_reads   = perf_mem_reads_;
  perf.mem_writes  = perf_mem_writes_;
  perf.mem_latency = perf_mem_latency_;
  // summed over the memory partitions
  for (auto& l3cache : l3caches_) {
    perf.l3cache += l3cache->perf_stats();
  }
  for (auto& memsim : memsims_) {
    perf.memsim += memsim->perf_stats();
  }
#ifdef VX_CFG_VM_ENABLE
  perf.ptw         = dev_ptw_->perf_stats();
#endif
  return perf;
}

///////////////////////////////////////////////////////////////////////////////

Processor::Processor()
  : impl_(new ProcessorImpl())
{}

Processor::~Processor() {
  delete impl_;
}

void Processor::attach_ram(RAM* mem) {
  impl_->attach_ram(mem);
}

void Processor::reset() {
  impl_->reset();
}

void Processor::cp_mem_write(uint64_t addr, const void* src, uint64_t size, bool noalloc) {
  impl_->cp_mem_write(addr, src, size, noalloc);
}

void Processor::cp_mem_read(uint64_t addr, void* dst, uint64_t size) {
  impl_->cp_mem_read(addr, dst, size);
}

bool Processor::cp_llc_client() const {
  return (CP_ON_L2 != 0) || (CP_ON_L3 != 0);
}

uint64_t Processor::cp_llc_size() const {
  return (CP_ON_L3 != 0) ? VX_CFG_L3_SIZE : VX_CFG_L2_SIZE;
}

void Processor::start_kmu() {
  impl_->start_kmus();
}

bool Processor::any_running() const {
  return impl_->any_running();
}

Core* Processor::get_first_core() const {
  return impl_->get_first_core();
}

int Processor::run() {
  try {
    return impl_->run();
  } catch (const std::exception& e) {
    std::cerr << "Error: exception: " << e.what() << std::endl;
    if (std::getenv("SIMX_BACKTRACE") != nullptr) {
      simx_print_backtrace();
    }
  } catch (...) {
    std::cerr << "Error: unknown exception." << std::endl;
    if (std::getenv("SIMX_BACKTRACE") != nullptr) {
      simx_print_backtrace();
    }
  }
  return -1;
}

bool Processor::cycle() {
  return impl_->cycle();
}

void Processor::set_mem_telemetry_hook(std::function<void(const MemReq&)> hook) {
  impl_->set_mem_telemetry_hook(std::move(hook));
}

int Processor::dcr_write(uint32_t addr, uint32_t value) {
  return impl_->dcr_write(addr, value);
}

int Processor::dcr_read(uint32_t addr, uint32_t tag, uint32_t* value) {
  return impl_->dcr_read(addr, tag, value);
}
