#pragma once
#include "runtime/runtime_attribute.hpp"
#include "runtime/runtime_operand.hpp"
#include "runtime/runtime_parameter.hpp"
#include <map>

namespace mortis {
class Layer;
struct RuntimeOperator {
  bool has_forward = false;
  std::string name;
  std::string type;
  std::shared_ptr<Layer> layer;
  std::vector<std::string> output_names;
  std::map<std::string, std::shared_ptr<RuntimeOperand>> input_operands;
  // Preserve input order, including repeated use of the same operand.
  std::vector<std::shared_ptr<RuntimeOperand>> input_operands_seq;
  std::shared_ptr<RuntimeOperand> output_operands;
  std::map<std::string, std::shared_ptr<RuntimeOperator>> output_operators;
  std::map<std::string, std::shared_ptr<RuntimeParameter>> params;
  std::map<std::string, std::shared_ptr<RuntimeAttribute>> attribute;
};
}
