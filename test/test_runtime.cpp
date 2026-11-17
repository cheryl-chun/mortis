#include <algorithm>
#include "runtime/runtime_ir.hpp"
#include <gtest/gtest.h>
TEST(Runtime, ParameterConversion) {
  auto p = mortis::RuntimeParameter::FromPnnx(pnnx::Parameter(std::vector<int>{2, 3}));
  auto ints = std::dynamic_pointer_cast<mortis::RuntimeParameterIntArray>(p);
  ASSERT_NE(ints, nullptr);
  EXPECT_EQ(ints->value, (std::vector<int>{2, 3}));
  pnnx::Parameter unsupported; unsupported.type = 8;
  EXPECT_THROW(mortis::RuntimeParameter::FromPnnx(unsupported), std::invalid_argument);
}
TEST(Runtime, AttributeReadAndValidation) {
  mortis::RuntimeAttribute a;
  a.shape = {2}; a.type = mortis::RuntimeDataType::kTypeFloat32;
  const float data[] = {1.5f, -2.f};
  a.weight_data.resize(sizeof(data));
  std::memcpy(a.weight_data.data(), data, sizeof(data));
  EXPECT_THROW(a.get<int32_t>(), std::invalid_argument);
  EXPECT_EQ(a.get<float>(), (std::vector<float>{1.5f, -2.f}));
  a.shape = {3};
  EXPECT_THROW(a.get<float>(), std::invalid_argument);
  a.shape = {2};
  EXPECT_EQ(a.get<float>(true).size(), 2u);
  EXPECT_TRUE(a.weight_data.empty());
}
TEST(Runtime, OperandOrder) {
  mortis::RuntimeOperator op;
  auto input = std::make_shared<mortis::RuntimeOperand>();
  op.input_operands_seq = {input, input};
  EXPECT_EQ(op.input_operands_seq[0], op.input_operands_seq[1]);
  EXPECT_FALSE(op.has_forward);
}

TEST(RuntimeTopology, BranchMergeAndDisconnected) {
  auto a = std::make_shared<mortis::RuntimeOperator>();
  auto b = std::make_shared<mortis::RuntimeOperator>();
  auto c = std::make_shared<mortis::RuntimeOperator>();
  auto d = std::make_shared<mortis::RuntimeOperator>();
  auto isolated = std::make_shared<mortis::RuntimeOperator>();
  a->output_operators = {{"b", b}, {"c", c}, {"alias", b}};
  b->output_operators = {{"d", d}};
  c->output_operators = {{"d", d}};
  a->has_forward = true;
  auto sorted = mortis::TopologicalSort({d, c, b, a, isolated});
  ASSERT_EQ(sorted.size(), 5u);
  auto position = [&](const auto& node) {
    return std::find(sorted.begin(), sorted.end(), node) - sorted.begin();
  };
  EXPECT_LT(position(a), position(b));
  EXPECT_LT(position(a), position(c));
  EXPECT_LT(position(b), position(d));
  EXPECT_LT(position(c), position(d));
  EXPECT_TRUE(a->has_forward);
  EXPECT_EQ(mortis::TopologicalSort({d, c, b, a, isolated}), sorted);
}
TEST(RuntimeTopology, InvalidGraphAndCycles) {
  auto a = std::make_shared<mortis::RuntimeOperator>();
  auto b = std::make_shared<mortis::RuntimeOperator>();
  EXPECT_TRUE(mortis::TopologicalSort({}).empty());
  EXPECT_EQ(mortis::TopologicalSort({a}).front(), a);
  EXPECT_THROW(mortis::TopologicalSort({nullptr}), std::invalid_argument);
  EXPECT_THROW(mortis::TopologicalSort({a, a}), std::invalid_argument);
  a->output_operators["b"] = b;
  EXPECT_THROW(mortis::TopologicalSort({a}), std::invalid_argument);
  b->output_operators["a"] = a;
  EXPECT_THROW(mortis::TopologicalSort({a, b}), std::runtime_error);
  b->output_operators.clear();
  a->output_operators.clear();
  a->output_operators["self"] = a;
  EXPECT_THROW(mortis::TopologicalSort({a}), std::runtime_error);
  a->output_operators.clear();
  a->output_operators["null"] = nullptr;
  EXPECT_THROW(mortis::TopologicalSort({a}), std::invalid_argument);
}
