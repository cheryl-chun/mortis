#pragma once
#include "runtime/runtime_operator.hpp"
#include "runtime/ir.h"
#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace mortis {
// Sort the complete supplied graph using output_operators as its edges.
// The graph and forward-execution flags are left unchanged.
inline std::vector<std::shared_ptr<RuntimeOperator>> TopologicalSort(
    const std::vector<std::shared_ptr<RuntimeOperator>>& operators) {
  std::unordered_map<const RuntimeOperator*, size_t> indices;
  for (size_t i = 0; i < operators.size(); ++i) {
    if (!operators[i] || !indices.emplace(operators[i].get(), i).second)
      throw std::invalid_argument("Null or duplicate runtime operator");
  }
  std::vector<size_t> indegree(operators.size(), 0);
  std::vector<std::vector<size_t>> successors(operators.size());
  for (size_t i = 0; i < operators.size(); ++i) {
    std::unordered_set<size_t> seen;
    for (const auto& edge : operators[i]->output_operators) {
      const auto target = indices.find(edge.second.get());
      if (target == indices.end())
        throw std::invalid_argument("Runtime edge points outside the supplied graph");
      // Multiple names referring to one consumer represent one dependency.
      if (seen.insert(target->second).second) {
        successors[i].push_back(target->second);
        ++indegree[target->second];
      }
    }
  }
  std::queue<size_t> ready;
  for (size_t i = 0; i < operators.size(); ++i)
    if (indegree[i] == 0) ready.push(i);
  std::vector<std::shared_ptr<RuntimeOperator>> result;
  result.reserve(operators.size());
  while (!ready.empty()) {
    const size_t current = ready.front();
    ready.pop();
    result.push_back(operators[current]);
    for (size_t next : successors[current])
      if (--indegree[next] == 0) ready.push(next);
  }
  if (result.size() != operators.size())
    throw std::runtime_error("Runtime graph contains a cycle");
  return result;
}
}

namespace mortis {
// Owns independent runtime metadata; tensors/layers are allocated by execution.
class RuntimeGraph {
 public:
  void Build(const pnnx::Graph& graph);
  void Load(const std::string& param_path, const std::string& bin_path);
  const std::vector<std::shared_ptr<RuntimeOperator>>& operators() const { return operators_; }
  const std::vector<std::shared_ptr<RuntimeOperator>>& execution_order() const { return order_; }
  const std::map<std::string, std::shared_ptr<RuntimeOperand>>& operands() const { return operands_; }
 private:
  std::vector<std::shared_ptr<RuntimeOperator>> operators_;
  std::vector<std::shared_ptr<RuntimeOperator>> order_;
  std::map<std::string, std::shared_ptr<RuntimeOperand>> operands_;
};
}
