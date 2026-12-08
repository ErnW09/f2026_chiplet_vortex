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

#include <VX_config.h>
#include <bitmanip.h>

#ifndef RAM_PAGE_SIZE
#define RAM_PAGE_SIZE     4096
#endif

#ifndef __MAX
#define __MAX(a,b) (((a) > (b)) ? (a) : (b))
#endif

#ifndef __UP
#define __UP(x) (((x) != 0) ? (x) : 1)
#endif

#define VX_DCR_BASE_STATE(addr)   ((addr) - VX_DCR_BASE_STATE_BEGIN)
#define VX_DCR_BASE_STATE_COUNT   (VX_DCR_BASE_STATE_END-VX_DCR_BASE_STATE_BEGIN)

#define VX_DCR_DXA_DESC_SLOT(addr) (((addr) - VX_DCR_DXA_DESC_BASE) / VX_DCR_DXA_DESC_STRIDE)
#define VX_DCR_DXA_DESC_WORD(addr) (((addr) - VX_DCR_DXA_DESC_BASE) % VX_DCR_DXA_DESC_STRIDE)
#define VX_DCR_DXA_STATE_COUNT     (VX_DCR_DXA_STATE_END - VX_DCR_DXA_STATE_BEGIN)

namespace vortex {

inline constexpr uint32_t XLENB           = (VX_CFG_XLEN / 8);

// A last-level cache that alone serves every memory client is the point of
// coherence between kernels. A dcache is one when it is the only dcache,
// shared by every core of the one socket. The texture, ray-tracing and DXA
// ports join below the dcache and the raster and OM caches beside it, so a
// dcache with any of them is not one.
inline constexpr bool DCACHE_SHARED_LLC = (VX_CFG_DCACHE_ENABLED != 0) && (VX_CFG_L2_ENABLED == 0) && (VX_CFG_L3_ENABLED == 0)
                                       && (VX_CFG_NUM_CLUSTERS == 1) && (VX_CFG_NUM_CORES == VX_CFG_SOCKET_SIZE)
                                       && (VX_CFG_NUM_DCACHES == 1)
                                       && !VX_CFG_EXT_TEX_ENABLED && !VX_CFG_EXT_RTU_ENABLED
                                       && !VX_CFG_EXT_RASTER_ENABLED && !VX_CFG_EXT_OM_ENABLED
                                       && !VX_CFG_EXT_DXA_ENABLED;
inline constexpr bool L2_SHARED_LLC     = (VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0) && (VX_CFG_NUM_CLUSTERS == 1);
inline constexpr bool L3_SHARED_LLC     = (VX_CFG_L3_ENABLED != 0);
// An acquire must also invalidate the cache below the dcache unless that one
// is the point of coherence (an L3 always is; memory always is).
inline constexpr bool DCACHE_ACQ_FORWARD = (VX_CFG_L2_ENABLED != 0) && !L2_SHARED_LLC;

// A write-back LLC must be the only instance: replicated ones never make their
// dirty lines visible to each other.
static_assert(!((VX_CFG_L2_ENABLED == 0) && (VX_CFG_L3_ENABLED == 0) && VX_CFG_DCACHE_WRITEBACK)
              || ((VX_CFG_NUM_CORES == 1) && (VX_CFG_NUM_CLUSTERS == 1)),
              "a write-back dcache that is the last-level cache must be the only dcache");
static_assert(!((VX_CFG_L2_ENABLED != 0) && (VX_CFG_L3_ENABLED == 0) && VX_CFG_L2_WRITEBACK)
              || (VX_CFG_NUM_CLUSTERS == 1),
              "a write-back L2 that is the last-level cache must be the only L2");

inline constexpr uint32_t MAX_NUM_CORES   = 1024;
inline constexpr uint32_t MAX_NUM_WARPS   = 64;
inline constexpr uint32_t MAX_NUM_REGS    = 32;
inline constexpr uint32_t LOG_NUM_REGS    = 5;
inline constexpr uint32_t NUM_SRC_REGS    = 3;

inline constexpr uint32_t LSU_WORD_SIZE   = (VX_CFG_XLEN / 8);
inline constexpr uint32_t LSU_CHANNELS    = VX_CFG_NUM_LSU_LANES;
inline constexpr uint32_t LSU_NUM_REQS	  = (VX_CFG_NUM_LSU_BLOCKS * LSU_CHANNELS);
// Mem-side queue depth: derived, not a config knob — must cover the
// outstanding pool and one LSU line's worth of words.
inline constexpr uint32_t LSU_QUEUE_OUT_SIZE = (VX_CFG_LSU_PENDING_SIZE > (VX_CFG_LSU_LINE_SIZE / LSU_WORD_SIZE)) ? VX_CFG_LSU_PENDING_SIZE : (VX_CFG_LSU_LINE_SIZE / LSU_WORD_SIZE);

// The dcache uses coalesced memory blocks. WORD_SIZE (coalescer output granule)
// is decoupled from LSU_LINE_SIZE via VX_CFG_DCACHE_WORD_SIZE so channels/banks
// scale independently of the LSU pipe count (Feature A). Default = LSU_LINE_SIZE.
inline constexpr uint32_t DCACHE_WORD_SIZE= VX_CFG_DCACHE_WORD_SIZE;
inline constexpr uint32_t DCACHE_CHANNELS = __UP((VX_CFG_NUM_LSU_LANES * XLENB) / DCACHE_WORD_SIZE);
inline constexpr uint32_t VX_CFG_DCACHE_NUM_REQS	= (VX_CFG_NUM_LSU_BLOCKS * DCACHE_CHANNELS);

inline constexpr uint32_t NUM_SOCKETS     = __UP(VX_CFG_NUM_CORES / VX_CFG_SOCKET_SIZE);
static_assert((VX_CFG_NUM_CORES % VX_CFG_SOCKET_SIZE) == 0,
              "NUM_CORES must be a multiple of SOCKET_SIZE");

// Under VM, a socket's unit MMU translates the memory ports of its
// socket-resident units (tcache and rtcache misses, DXA gmem reads), in socket
// arb order.
#if defined(VX_CFG_VM_ENABLE) && (defined(VX_CFG_EXT_TEX_ENABLE) || defined(VX_CFG_EXT_RTU_ENABLE) || defined(VX_CFG_EXT_DXA_ENABLE))
#define SIMX_SOCKET_UNIT_MMU
#endif
inline constexpr uint32_t UMMU_TCACHE_IDX  = 0;
inline constexpr uint32_t UMMU_RTCACHE_IDX = UMMU_TCACHE_IDX + VX_CFG_EXT_TEX_ENABLED;
inline constexpr uint32_t UMMU_DXA_IDX     = UMMU_RTCACHE_IDX + VX_CFG_EXT_RTU_ENABLED;
inline constexpr uint32_t UMMU_NUM_REQS    = VX_CFG_EXT_TEX_ENABLED + VX_CFG_EXT_RTU_ENABLED + VX_CFG_EXT_DXA_ENABLED;

// Under VM, the cluster unit MMU translates the rcache and ocache memory ports.
#if defined(VX_CFG_VM_ENABLE) && (defined(VX_CFG_EXT_RASTER_ENABLE) || defined(VX_CFG_EXT_OM_ENABLE))
#define SIMX_CLUSTER_UNIT_MMU
#endif
inline constexpr uint32_t CMMU_RCACHE_IDX  = 0;
inline constexpr uint32_t CMMU_OCACHE_IDX  = CMMU_RCACHE_IDX + VX_CFG_EXT_RASTER_ENABLED;
inline constexpr uint32_t CMMU_NUM_REQS    = VX_CFG_EXT_RASTER_ENABLED + VX_CFG_EXT_OM_ENABLED;

// Demand clients of the cluster L2 (sockets and gfx caches), excluding the
// walker's PTE-fetch slot.
inline constexpr uint32_t VX_CFG_L2_DEMAND_REQS  = NUM_SOCKETS * VX_CFG_L1_MEM_PORTS;
#ifdef VX_CFG_VM_ENABLE
// With one cluster, an L2 and no L3, the cluster L2 is the LLC and carries
// the device walker's PTE fetches on one extra client slot; in every other
// topology the walker is one more LLC client on the last requestor slot.
inline constexpr uint32_t PTW_ON_L2              = ((VX_CFG_NUM_CLUSTERS == 1)
                                                 && (VX_CFG_L2_ENABLED != 0)
                                                 && (VX_CFG_L3_ENABLED == 0)) ? 1 : 0;
inline constexpr uint32_t VX_CFG_L2_NUM_REQS     = VX_CFG_L2_DEMAND_REQS + PTW_ON_L2;
inline constexpr uint32_t VX_CFG_L2_PTW_IDX      = VX_CFG_L2_DEMAND_REQS;
inline constexpr uint32_t VX_CFG_L3_NUM_REQS     = VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS
                                                 + ((PTW_ON_L2 == 0) ? 1u : 0u);
inline constexpr uint32_t VX_CFG_L3_PTW_IDX      = VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS;
#else
inline constexpr uint32_t VX_CFG_L2_NUM_REQS     = VX_CFG_L2_DEMAND_REQS;
inline constexpr uint32_t VX_CFG_L3_NUM_REQS     = VX_CFG_NUM_CLUSTERS * VX_CFG_L2_MEM_PORTS;
#endif

// With VX_CFG_CP_ON_LLC the command processor's DMA is one more client of the
// shared last-level cache: the cluster L2 when it is the LLC of one cluster,
// the L3 otherwise. The slot does not size the banks.
inline constexpr uint32_t CP_ON_L2         = ((VX_CFG_CP_ON_LLC != 0)
                                           && (VX_CFG_NUM_CLUSTERS == 1)
                                           && (VX_CFG_L2_ENABLED != 0)
                                           && (VX_CFG_L3_ENABLED == 0)) ? 1 : 0;
inline constexpr uint32_t CP_ON_L3         = ((VX_CFG_CP_ON_LLC != 0) && (VX_CFG_L3_ENABLED != 0)) ? 1 : 0;
inline constexpr uint32_t L2_CP_IDX        = VX_CFG_L2_NUM_REQS;
inline constexpr uint32_t L3_CP_IDX        = VX_CFG_L3_NUM_REQS;
inline constexpr uint32_t L2_CACHE_REQS    = VX_CFG_L2_NUM_REQS + CP_ON_L2;
inline constexpr uint32_t L3_CACHE_REQS    = VX_CFG_L3_NUM_REQS + CP_ON_L3;
// one last-level cache word per DMA request
inline constexpr uint32_t CP_MEM_DATA_SIZE = (CP_ON_L2 != 0) ? VX_CFG_L1_LINE_SIZE : VX_CFG_L2_SECTOR_SIZE;

// Memory partitions, each an L3 in front of its own DRAM: one per cluster with
// per-chiplet memory, the single hub memory otherwise.
inline constexpr uint32_t MEM_PARTITIONS    = (VX_CFG_CHIPLET_MEMORY != 0) ? VX_CFG_NUM_CLUSTERS : 1;
inline constexpr uint32_t L3_PARTITION_SIZE = VX_CFG_L3_SIZE / MEM_PARTITIONS;
inline constexpr uint32_t L3_SET_BYTES      = VX_CFG_L3_NUM_WAYS * VX_CFG_L3_LINE_SIZE * VX_CFG_L3_NUM_BANKS;
static_assert(VX_CFG_CHIPLET_MEMORY == 0 || VX_CFG_CHIPLET_MEMORY == 1,
              "VX_CFG_CHIPLET_MEMORY is 0 (hub memory) or 1 (per-chiplet memory)");
static_assert(VX_CFG_CHIPLET_MEMORY == 0 || VX_CFG_L3_ENABLED != 0,
              "per-chiplet memory builds each chiplet's memory-side cache from the L3: enable the L3");
static_assert(VX_CFG_CHIPLET_MEMORY == 0
              || ((VX_CFG_L3_SIZE % MEM_PARTITIONS) == 0 && (L3_PARTITION_SIZE % L3_SET_BYTES) == 0
                  && ispow2(L3_PARTITION_SIZE / L3_SET_BYTES)),
              "per-chiplet memory splits the L3 evenly: VX_CFG_L3_SIZE / VX_CFG_NUM_CLUSTERS must be a "
              "power-of-two number of sets (VX_CFG_L3_NUM_WAYS x VX_CFG_L3_LINE_SIZE x VX_CFG_L3_NUM_BANKS bytes)");
static_assert(VX_CFG_CHIPLET_MEMORY == 0 || VX_CFG_MEM_PLACEMENT == 0 || VX_CFG_MEM_PLACEMENT == 1,
              "VX_CFG_MEM_PLACEMENT is 0 (interleaved) or 1 (first touch)");
static_assert(VX_CFG_CHIPLET_MEMORY == 0 || VX_CFG_MEM_TIE_SEED >= 0,
              "VX_CFG_MEM_TIE_SEED is a non-negative integer");
static_assert(VX_CFG_CHIPLET_MEMORY == 0 || VX_CFG_MEM_CODE_LOCAL == 0 || VX_CFG_MEM_CODE_LOCAL == 1,
              "VX_CFG_MEM_CODE_LOCAL is 0 (fetches cross the data link) or 1 (code is local)");
static_assert(VX_CFG_CHIPLET_MEMORY == 0
              || (ispow2(VX_CFG_MEM_PAGE_SIZE) && VX_CFG_MEM_PAGE_SIZE >= VX_CFG_MEM_BLOCK_SIZE),
              "VX_CFG_MEM_PAGE_SIZE must be a power of two of at least VX_CFG_MEM_BLOCK_SIZE");
static_assert(VX_CFG_CHIPLET_MEMORY == 0 || VX_CFG_MEM_REMOTE_HOPS >= 1,
              "a remote access crosses the data link at least once each way (VX_CFG_MEM_REMOTE_HOPS >= 1)");
static_assert(MEM_PARTITIONS <= 64, "per-chiplet memory supports at most 64 partitions");
static_assert(VX_CFG_DATA_LINK_BW == 0 || VX_CFG_DATA_LINK_LATENCY >= 1,
              "a built data link adds at least one cycle per crossing: a bandwidth limit "
              "(VX_CFG_DATA_LINK_BW) needs VX_CFG_DATA_LINK_LATENCY >= 1");
static_assert(VX_CFG_SLOW_CHIPLET >= -1 && VX_CFG_SLOW_CHIPLET < int(VX_CFG_NUM_CLUSTERS),
              "VX_CFG_SLOW_CHIPLET is a chiplet (cluster) index, or -1 for none");
static_assert(VX_CFG_SLOW_CHIPLET < 0 || VX_CFG_SLOW_CHIPLET_LINK_LATENCY >= 1,
              "the slow chiplet always has a link, which adds at least one cycle per crossing: "
              "set VX_CFG_SLOW_CHIPLET_LINK_LATENCY >= 1");
static_assert(VX_CFG_SLOW_CHIPLET >= 0
              || (VX_CFG_SLOW_CHIPLET_LINK_LATENCY == 0 && VX_CFG_SLOW_CHIPLET_LINK_BW == 0),
              "VX_CFG_SLOW_CHIPLET_LINK_* set without VX_CFG_SLOW_CHIPLET: name the slow chiplet");
#ifdef VX_CFG_VM_ENABLE
static_assert(VX_CFG_CHIPLET_MEMORY == 0,
              "per-chiplet memory does not model the device page-table walker: disable VM");
#endif

inline constexpr uint32_t PER_ISSUE_WARPS = VX_CFG_NUM_WARPS / VX_CFG_ISSUE_WIDTH;
inline constexpr uint32_t ISSUE_WIS_BITS  = log2ceil(PER_ISSUE_WARPS);

// Frontend slice f owns the warps with wid % VX_CFG_FETCH_WIDTH == f; each has its
// own warp scheduler, fetch unit, decoder and icache request port.
inline constexpr uint32_t PER_FETCH_WARPS = VX_CFG_NUM_WARPS / VX_CFG_FETCH_WIDTH;
inline constexpr uint32_t ICACHE_NUM_REQS = VX_CFG_FETCH_WIDTH;
static_assert(VX_CFG_ISSUE_WIDTH != 0 && (VX_CFG_ISSUE_WIDTH & (VX_CFG_ISSUE_WIDTH - 1)) == 0,
              "ISSUE_WIDTH must be a power of two: the RTL takes a warp's issue slice from the low bits of its id");
static_assert(VX_CFG_FETCH_WIDTH != 0 && (VX_CFG_FETCH_WIDTH & (VX_CFG_FETCH_WIDTH - 1)) == 0
              && VX_CFG_FETCH_WIDTH <= VX_CFG_NUM_WARPS
              && (VX_CFG_ISSUE_WIDTH % VX_CFG_FETCH_WIDTH) == 0,
              "FETCH_WIDTH must be a power of two that divides ISSUE_WIDTH and is at most NUM_WARPS");

} // namespace vortex
