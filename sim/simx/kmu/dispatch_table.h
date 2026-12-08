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
#include <string>
#include <vector>

namespace vortex {

// CTA dispatch table (VX_CFG_CHIPLET_DISPATCH=4, and mode 3 with
// VX_CFG_REBALANCE_BASE=2): assigns each CTA group of a launch to a chiplet,
// and optionally to one core of that chiplet. It is read from the file named
// by VORTEX_DISPATCH_TABLE when the processor is built, and is taken to
// arrive with the kernel descriptor, at no cost.
//
// Text format, one item per line, '#' starts a comment:
//   launch <i>            starts the section for launch i (0-based within the
//                         program run). A launch with no section of its own
//                         uses the last section before it; a file with no
//                         launch line has one section for every launch.
//   grid <x> <y> <z>      optional: the CTA grid the section was made for.
//   <group> <chiplet> <core>
//                         one entry per CTA group, in issue order; core is
//                         '-' (any core of the chiplet) or 0..K-1.
// Groups are numbered in the KMU's walk order (x first, cluster_dim groups).
// Every mistake is fatal and names the file and line.
class DispatchTable {
public:
  static constexpr int32_t ANY_CORE = -1;

  struct Entry {
    uint32_t group;
    uint32_t chiplet;
    int32_t  core;
    uint32_t line;
  };

  struct Section {
    uint32_t launch;        // first launch it applies to
    uint32_t line;          // its 'launch' line, 0 for the implicit section
    bool     has_grid;
    uint32_t grid_line;
    uint32_t grid[3];
    std::vector<Entry> entries;
    uint32_t pinned;        // entries with a core
  };

  // Parse `path`; exits the simulator on a format error.
  explicit DispatchTable(const std::string& path);

  // The section for launch `launch`, checked against the launch's grid:
  // every group exactly once, chiplet < num_chiplets, core < cores_per_chiplet.
  // Exits the simulator on a mismatch. Checked once per launch.
  const Section& section(uint32_t launch,
                         const uint32_t grid_dim[3],
                         const uint32_t cluster_dim[3],
                         uint32_t num_chiplets,
                         uint32_t cores_per_chiplet);

  const std::string& path() const { return path_; }

  // Reports a table error at `line` (0: the file as a whole) and exits.
  [[noreturn]] void fail(uint32_t line, const std::string& msg) const;

private:
  std::string path_;
  std::vector<Section> sections_;
  uint32_t checked_launch_;
};

}
