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

#include "dispatch_table.h"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace vortex;

// Strict unsigned parse: digits only, no sign, no trailing text.
static bool parse_u32(const std::string& s, uint32_t* out) {
  if (s.empty() || s.size() > 10)
    return false;
  uint64_t v = 0;
  for (char c : s) {
    if (c < '0' || c > '9')
      return false;
    v = v * 10 + uint64_t(c - '0');
  }
  if (v > UINT32_MAX)
    return false;
  *out = uint32_t(v);
  return true;
}

DispatchTable::DispatchTable(const std::string& path)
  : path_(path)
  , checked_launch_(UINT32_MAX) {
  std::ifstream in(path);
  if (!in)
    this->fail(0, "cannot open the file");
  std::string text;
  uint32_t line_no = 0;
  while (std::getline(in, text)) {
    ++line_no;
    auto hash = text.find('#');
    if (hash != std::string::npos)
      text.erase(hash);
    std::istringstream ss(text);
    std::vector<std::string> tok;
    for (std::string t; ss >> t;)
      tok.push_back(t);
    if (tok.empty())
      continue;
    if (tok[0] == "launch") {
      uint32_t i;
      if (tok.size() != 2 || !parse_u32(tok[1], &i))
        this->fail(line_no, "expected 'launch <index>'");
      if (!sections_.empty() && i <= sections_.back().launch && sections_.back().line != 0)
        this->fail(line_no, "launch sections must be in increasing order");
      if (!sections_.empty() && sections_.back().line == 0)
        this->fail(line_no, "entries before the first 'launch' line");
      sections_.push_back(Section{i, line_no, false, 0, {0, 0, 0}, {}, 0});
      continue;
    }
    if (sections_.empty())
      sections_.push_back(Section{0, 0, false, 0, {0, 0, 0}, {}, 0});
    auto& sec = sections_.back();
    if (tok[0] == "grid") {
      if (tok.size() != 4 || !parse_u32(tok[1], &sec.grid[0])
       || !parse_u32(tok[2], &sec.grid[1]) || !parse_u32(tok[3], &sec.grid[2]))
        this->fail(line_no, "expected 'grid <x> <y> <z>'");
      if (sec.has_grid || !sec.entries.empty())
        this->fail(line_no, "'grid' must come once, before the section's entries");
      sec.has_grid  = true;
      sec.grid_line = line_no;
      continue;
    }
    Entry e{0, 0, ANY_CORE, line_no};
    if (tok.size() != 3 || !parse_u32(tok[0], &e.group) || !parse_u32(tok[1], &e.chiplet))
      this->fail(line_no, "expected '<group> <chiplet> <core|->'");
    if (tok[2] != "-") {
      uint32_t c;
      if (!parse_u32(tok[2], &c))
        this->fail(line_no, "core must be '-' or a core number");
      e.core = int32_t(c);
      ++sec.pinned;
    }
    sec.entries.push_back(e);
  }
  if (sections_.empty())
    this->fail(0, "the table has no entries");
}

const DispatchTable::Section& DispatchTable::section(uint32_t launch,
                                                     const uint32_t grid_dim[3],
                                                     const uint32_t cluster_dim[3],
                                                     uint32_t num_chiplets,
                                                     uint32_t cores_per_chiplet) {
  const Section* sec = nullptr;
  for (auto& s : sections_) {
    if (s.launch <= launch)
      sec = &s;
  }
  if (sec == nullptr) {
    this->fail(sections_.front().line, "no section for launch " + std::to_string(launch)
               + " (the first section is for launch " + std::to_string(sections_.front().launch) + ")");
  }
  if (checked_launch_ == launch)
    return *sec;
  // A section-wide mismatch is reported at the section's 'launch' line, or
  // for the implicit section at its grid line or first entry.
  uint32_t where = sec->line;
  if (where == 0)
    where = sec->has_grid ? sec->grid_line : (sec->entries.empty() ? 0 : sec->entries.front().line);
  if (sec->has_grid) {
    for (uint32_t d = 0; d < 3; ++d) {
      if (sec->grid[d] != grid_dim[d]) {
        this->fail(sec->grid_line, "section made for grid " + std::to_string(sec->grid[0]) + "x"
                   + std::to_string(sec->grid[1]) + "x" + std::to_string(sec->grid[2])
                   + ", launch " + std::to_string(launch) + " has grid "
                   + std::to_string(grid_dim[0]) + "x" + std::to_string(grid_dim[1])
                   + "x" + std::to_string(grid_dim[2]));
      }
    }
  }
  uint64_t groups = 1;
  for (uint32_t d = 0; d < 3; ++d) {
    groups *= (cluster_dim[d] != 0) ? grid_dim[d] / cluster_dim[d] : 0;
  }
  std::vector<uint32_t> seen(groups, 0);
  for (auto& e : sec->entries) {
    if (e.group >= groups) {
      this->fail(e.line, "group " + std::to_string(e.group) + " out of range (launch "
                 + std::to_string(launch) + " has " + std::to_string(groups) + " groups)");
    }
    if (seen[e.group] != 0) {
      this->fail(e.line, "group " + std::to_string(e.group) + " listed twice (first at line "
                 + std::to_string(seen[e.group]) + ")");
    }
    seen[e.group] = e.line;
    if (e.chiplet >= num_chiplets) {
      this->fail(e.line, "chiplet " + std::to_string(e.chiplet) + " out of range (the build has "
                 + std::to_string(num_chiplets) + ")");
    }
    if (e.core != ANY_CORE && uint32_t(e.core) >= cores_per_chiplet) {
      this->fail(e.line, "core " + std::to_string(e.core) + " out of range (a chiplet has "
                 + std::to_string(cores_per_chiplet) + (cores_per_chiplet == 1 ? " core)" : " cores)"));
    }
  }
  // every entry is a distinct group in range, so any shortfall is missing groups
  if (sec->entries.size() != groups) {
    uint32_t missing = 0;
    while (seen[missing] != 0) {
      ++missing;
    }
    this->fail(where, "section has " + std::to_string(sec->entries.size())
               + " entries, launch " + std::to_string(launch) + " has "
               + std::to_string(groups) + " CTA groups (group " + std::to_string(missing)
               + " is missing)");
  }
  checked_launch_ = launch;
  return *sec;
}

void DispatchTable::fail(uint32_t line, const std::string& msg) const {
  std::cerr << "Error: dispatch table " << path_;
  if (line != 0)
    std::cerr << ":" << line;
  std::cerr << ": " << msg << std::endl;
  std::exit(EXIT_FAILURE);
}
