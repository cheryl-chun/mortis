#include "runtime/runtime_ir.hpp"

namespace mortis {
void RuntimeGraph::Load(const std::string& param_path, const std::string& bin_path) {
  pnnx::Graph graph;
  if (graph.load(param_path, bin_path) != 0)
    throw std::runtime_error("Failed to load PNNX graph");
  Build(graph);
}
void RuntimeGraph::Build(const pnnx::Graph& graph) {
  std::vector<std::shared_ptr<RuntimeOperator>> nodes;
  std::map<std::string, std::shared_ptr<RuntimeOperand>> values;
  std::unordered_map<const pnnx::Operator*, std::shared_ptr<RuntimeOperator>> node_map;
  std::unordered_map<const pnnx::Operand*, std::shared_ptr<RuntimeOperand>> value_map;
  std::unordered_set<std::string> names;
  for (const auto* op : graph.ops) {
    if (!op || node_map.count(op) || !names.insert(op->name).second)
      throw std::invalid_argument("Null or duplicate PNNX operator");
    if (op->outputs.size() > 1)
      throw std::invalid_argument("Multiple outputs are not supported yet");
    auto node = std::make_shared<RuntimeOperator>();
    node->name = op->name; node->type = op->type;
    for (const auto& item : op->params)
      node->params.emplace(item.first, RuntimeParameter::FromPnnx(item.second));
    for (const auto& item : op->attrs) {
      if (item.second.type < 0 || item.second.type > 8)
        throw std::invalid_argument("Unsupported PNNX weight type");
      auto attr = std::make_shared<RuntimeAttribute>();
      attr->type = static_cast<RuntimeDataType>(item.second.type);
      attr->shape.assign(item.second.shape.begin(), item.second.shape.end());
      attr->weight_data = item.second.data;
      node->attribute.emplace(item.first, attr);
    }
    node_map.emplace(op, node); nodes.push_back(node);
  }
  for (const auto* operand : graph.operands) {
    if (!operand || value_map.count(operand) || values.count(operand->name))
      throw std::invalid_argument("Null or duplicate PNNX operand");
    if (operand->type < 0 || operand->type > 8)
      throw std::invalid_argument("Unsupported PNNX operand type");
    auto value = std::make_shared<RuntimeOperand>();
    value->name = operand->name;
    value->shapes.assign(operand->shape.begin(), operand->shape.end());
    value->type = static_cast<RuntimeDataType>(operand->type);
    values.emplace(value->name, value); value_map.emplace(operand, value);
  }
  // Build adjacency as indices first: rejecting cycles must not leak shared_ptr cycles.
  std::unordered_map<const pnnx::Operand*, const pnnx::Operator*> producers;
  for (const auto* op : graph.ops) {
    for (const auto* output : op->outputs) {
      if (!value_map.count(output) || output->producer != op || !producers.emplace(output, op).second)
        throw std::invalid_argument("Invalid operand producer");
      node_map.at(op)->output_operands = value_map.at(output);
    }
  }
  std::unordered_map<const pnnx::Operator*, size_t> indegrees;
  std::unordered_map<const pnnx::Operator*, std::vector<const pnnx::Operator*>> edges;
  for (const auto* op : graph.ops) indegrees.emplace(op, 0);
  for (const auto* op : graph.ops) {
    std::unordered_set<const pnnx::Operator*> dependencies;
    auto node = node_map.at(op);
    for (const auto* input : op->inputs) {
      if (!value_map.count(input) || !producers.count(input))
        throw std::invalid_argument("Input has no graph producer");
      auto value = value_map.at(input);
      node->input_operands.emplace(value->name, value);
      node->input_operands_seq.push_back(value);
      const auto* producer = producers.at(input);
      if (dependencies.insert(producer).second) {
        edges[producer].push_back(op); ++indegrees.at(op);
      }
    }
  }
  std::queue<const pnnx::Operator*> ready;
  for (const auto* op : graph.ops) if (!indegrees.at(op)) ready.push(op);
  std::vector<std::shared_ptr<RuntimeOperator>> order;
  while (!ready.empty()) {
    const auto* op = ready.front(); ready.pop();
    order.push_back(node_map.at(op));
    for (const auto* next : edges[op]) if (!--indegrees.at(next)) ready.push(next);
  }
  if (order.size() != nodes.size()) throw std::runtime_error("PNNX graph contains a cycle");
  for (const auto* op : graph.ops) {
    auto node = node_map.at(op);
    for (const auto* next : edges[op]) {
      node->output_names.push_back(next->name);
      node->output_operators.emplace(next->name, node_map.at(next));
    }
  }
  operators_.swap(nodes); order_.swap(order); operands_.swap(values);
}
}
