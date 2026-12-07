#include "layer/details/maxpooling.hpp"
#include "layer/details/convolution.hpp"
#include "layer/abstract/layer_factory.hpp"
#include "layer/abstract/param_layer.hpp"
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

TEST(RuntimeGraph, BuildCopiesAndSharesOperands) {
  mortis::RuntimeGraph runtime;
  {
    pnnx::Graph graph;
    auto* input = graph.new_operator("pnnx.Input", "input");
    auto* fc = graph.new_operator("nn.Linear", "fc");
    auto* output = graph.new_operator("pnnx.Output", "output");
    auto* x = graph.new_operand("x"); x->type = 1; x->shape = {1, 2};
    auto* y = graph.new_operand("y"); y->type = 1; y->shape = {1, 1};
    input->outputs = {x}; x->producer = input;
    fc->inputs = {x, x}; fc->outputs = {y}; y->producer = fc;
    output->inputs = {y};
    fc->params["bias"] = pnnx::Parameter(true);
    fc->attrs["weight"] = pnnx::Attribute({1, 2}, {2.f, 3.f});
    runtime.Build(graph);
    EXPECT_EQ(runtime.operators()[1]->input_operands_seq[0], runtime.operators()[0]->output_operands);
    EXPECT_EQ(runtime.operators()[1]->input_operands_seq.size(), 2u);
    fc->inputs = {y};
    EXPECT_THROW(runtime.Build(graph), std::runtime_error);
    EXPECT_EQ(runtime.operators().size(), 3u);
  }
  ASSERT_EQ(runtime.execution_order().size(), 3u);
  EXPECT_EQ(runtime.execution_order()[2]->name, "output");
  EXPECT_EQ(runtime.operators()[1]->attribute.at("weight")->get<float>(), (std::vector<float>{2.f, 3.f}));
}
TEST(RuntimeGraph, RejectInvalidAndAllowEmpty) {
  mortis::RuntimeGraph runtime;
  pnnx::Graph graph;
  auto* op = graph.new_operator("input", "a");
  op->inputs.push_back(nullptr);
  EXPECT_THROW(runtime.Build(graph), std::invalid_argument);
  op->inputs.clear();
  runtime.Build(graph);
  EXPECT_THROW(runtime.Load("/nonexistent/mortis.param", "/nonexistent/mortis.bin"), std::runtime_error);
  EXPECT_EQ(runtime.operators().size(), 1u);
  graph.clear(); runtime.Build(graph);
  EXPECT_TRUE(runtime.execution_order().empty());
}

// A minimal implementation verifies virtual dispatch without introducing a real operator.
namespace {
class TestLayer : public mortis::Layer {
 public:
  TestLayer() : Layer("test") {}
  using Layer::Forward;
  mortis::InferStatus Forward(const std::vector<mortis::sftensor>& inputs,
                             std::vector<mortis::sftensor>& outputs) override {
    outputs = inputs;
    return mortis::InferStatus::kInferSuccess;
  }
};
}
TEST(Layer, NodeDispatchAndLifetime) {
  auto node = std::make_shared<mortis::RuntimeOperator>();
  auto layer = std::make_shared<TestLayer>();
  node->layer = layer; layer->set_runtime_operator(node);
  auto input = std::make_shared<mortis::RuntimeOperand>();
  input->datas.push_back(std::make_shared<mortis::ftensor>(4));
  node->input_operands_seq = {input};
  node->output_operands = std::make_shared<mortis::RuntimeOperand>();
  node->output_operands->datas.resize(1);
  EXPECT_EQ(layer->Forward(), mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(node->output_operands->datas[0], input->datas[0]);
  std::weak_ptr<mortis::RuntimeOperator> weak = node;
  node.reset();
  EXPECT_TRUE(weak.expired());
}
TEST(Layer, WeightInitializationAndFill) {
  mortis::ParamLayer layer("parameters");
  layer.set_weights(std::vector<float>{});
  layer.set_bias(std::vector<float>{});
  layer.InitWeightParam(2, 1, 2, 2);
  layer.set_weights(std::vector<float>{1,2,3,4,5,6,7,8});
  EXPECT_EQ(layer.weights()[0]->values(), (std::vector<float>{1,2,3,4}));
  EXPECT_EQ(layer.weights()[1]->values(), (std::vector<float>{5,6,7,8}));
  layer.InitBiasParam(1, 1, 1, 2);
  layer.set_bias(std::vector<float>{2,3});
  EXPECT_EQ(layer.bias()[0]->values(), (std::vector<float>{2,3}));
}

namespace {
mortis::ParseParameterAttrStatus CreateRegisteredTestLayer(
    const std::shared_ptr<mortis::RuntimeOperator>&,
    std::shared_ptr<mortis::Layer>& layer) {
  layer = std::make_shared<TestLayer>();
  return mortis::ParseParameterAttrStatus::kParameterAttrParseSuccess;
}
MORTIS_REGISTER_LAYER("test.Registry", CreateRegisteredTestLayer);
MORTIS_REGISTER_LAYER("test.RegistryAlias", CreateRegisteredTestLayer);
}
TEST(LayerRegistry, CreateAndBind) {
  auto op = std::make_shared<mortis::RuntimeOperator>();
  op->type = "test.Registry";
  auto layer = mortis::LayerRegisterer::CreateLayer(op);
  ASSERT_NE(layer, nullptr);
  EXPECT_EQ(layer->layer_name(), "test");
  auto types = mortis::LayerRegisterer::layer_types();
  EXPECT_NE(std::find(types.begin(), types.end(), op->type), types.end());
  auto input = std::make_shared<mortis::RuntimeOperand>();
  input->datas.push_back(std::make_shared<mortis::ftensor>(2));
  op->input_operands_seq = {input};
  op->output_operands = std::make_shared<mortis::RuntimeOperand>();
  op->output_operands->datas.resize(1);
  op->layer = layer;
  EXPECT_EQ(layer->Forward(), mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(op->output_operands->datas[0], input->datas[0]);
}
TEST(LayerRegistryDeathTest, InvalidRegistrationAndLookup) {
  EXPECT_DEATH(mortis::LayerRegisterer::RegisterCreator("test.Registry", CreateRegisteredTestLayer), "already registered");
  EXPECT_DEATH(mortis::LayerRegisterer::RegisterCreator("test.Null", nullptr), "creator");
  EXPECT_DEATH(mortis::LayerRegisterer::CreateLayer(nullptr), "op");
  auto op = std::make_shared<mortis::RuntimeOperator>();
  op->type = "missing.Type";
  EXPECT_DEATH(mortis::LayerRegisterer::CreateLayer(op), "Can not find");
}

TEST(Sigmoid, RegisteredCreationAndNumerics) {
  auto op = std::make_shared<mortis::RuntimeOperator>(); op->type = "nn.Sigmoid";
  auto layer = mortis::LayerRegisterer::CreateLayer(op);
  auto input = std::make_shared<mortis::ftensor>(5);
  input->Fill(std::vector<float>{-1000.f, -1.f, 0.f, 1.f, 1000.f});
  std::vector<mortis::sftensor> outputs(1);
  ASSERT_EQ(layer->Forward({input}, outputs), mortis::InferStatus::kInferSuccess);
  const auto values = outputs[0]->values();
  EXPECT_FLOAT_EQ(values[0], 0.f); EXPECT_NEAR(values[1], 0.26894142f, 1e-6f);
  EXPECT_FLOAT_EQ(values[2], .5f); EXPECT_NEAR(values[3], .73105858f, 1e-6f);
  EXPECT_FLOAT_EQ(values[4], 1.f);
  EXPECT_FLOAT_EQ(input->values()[2], 0.f);
  EXPECT_EQ(layer->Forward({}, outputs), mortis::InferStatus::kInferFailedInputEmpty);
  std::vector<mortis::sftensor> empty;
  EXPECT_EQ(layer->Forward({input}, empty), mortis::InferStatus::kInferFailedInputOutSizeMatchError);
}

TEST(LayerRegistry, RegistrationUtilityAliases) {
  auto op = std::make_shared<mortis::RuntimeOperator>();
  op->type = "test.RegistryAlias";
  auto first = mortis::LayerRegisterer::CreateLayer(op);
  auto second = mortis::LayerRegisterer::CreateLayer(op);
  ASSERT_NE(first, nullptr);
  EXPECT_NE(first, second);
  EXPECT_EQ(first->layer_name(), "test");
}

TEST(Relu, RegistrationBatchAndInPlace) {
  auto op = std::make_shared<mortis::RuntimeOperator>(); op->type = "nn.ReLU";
  auto layer = mortis::LayerRegisterer::CreateLayer(op);
  auto a = std::make_shared<mortis::ftensor>(2, 3);
  a->Fill(std::vector<float>{-3, 0, 2, -1, 4, 5});
  auto b = std::make_shared<mortis::ftensor>(2, 1, 2);
  b->Fill(std::vector<float>{-1, 2, -3, 4});
  std::vector<mortis::sftensor> outputs{nullptr, b};
  ASSERT_EQ(layer->Forward({a, b}, outputs), mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(outputs[0]->values(), (std::vector<float>{0,0,2,0,4,5}));
  EXPECT_EQ(outputs[0]->raw_shapes(), a->raw_shapes());
  EXPECT_EQ(a->values()[0], -3.f);
  EXPECT_EQ(outputs[1], b);
  EXPECT_EQ(b->values(), (std::vector<float>{0,2,0,4}));
}
TEST(Relu, InvalidInputs) {
  auto op = std::make_shared<mortis::RuntimeOperator>(); op->type = "nn.ReLU";
  auto layer = mortis::LayerRegisterer::CreateLayer(op);
  auto input = std::make_shared<mortis::ftensor>(3);
  std::vector<mortis::sftensor> outputs(1);
  EXPECT_EQ(layer->Forward({}, outputs), mortis::InferStatus::kInferFailedInputEmpty);
  EXPECT_EQ(layer->Forward({nullptr}, outputs), mortis::InferStatus::kInferFailedInputEmpty);
  std::vector<mortis::sftensor> empty;
  EXPECT_EQ(layer->Forward({input}, empty), mortis::InferStatus::kInferFailedInputOutSizeMatchError);
  outputs[0] = std::make_shared<mortis::ftensor>(2);
  EXPECT_EQ(layer->Forward({input}, outputs), mortis::InferStatus::kInferFailedShapeParameterError);
}

TEST(Convolution, DenseAndGroupedDilated) {
  mortis::ConvolutionLayer conv(1,1,2,2,0,0,1,1,1,true);
  conv.set_weights(std::vector<float>{1,2,3,4}); conv.set_bias(std::vector<float>{1});
  auto x=std::make_shared<mortis::ftensor>(1,3,3);
  x->Fill(std::vector<float>{1,2,3,4,5,6,7,8,9});
  std::vector<mortis::sftensor> y(1);
  ASSERT_EQ(conv.Forward({x},y),mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(y[0]->values(),(std::vector<float>{38,48,68,78}));
  mortis::ConvolutionLayer grouped(2,2,2,2,0,0,1,1,2,false,2,2);
  grouped.set_weights(std::vector<float>{1,1,1,1,2,2,2,2});
  auto z=std::make_shared<mortis::ftensor>(2,3,3);
  z->Fill(std::vector<float>{1,2,3,4,5,6,7,8,9,1,2,3,4,5,6,7,8,9});
  y={nullptr}; ASSERT_EQ(grouped.Forward({z},y),mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(y[0]->values(),(std::vector<float>{20,40}));
}
TEST(Convolution, RegisteredCreationAndValidation) {
  auto op=std::make_shared<mortis::RuntimeOperator>(); op->type="nn.Conv2d";
  for (const char* key : {"in_channels","out_channels","groups"}) op->params[key]=std::make_shared<mortis::RuntimeParameterInt>(1);
  for (const char* key : {"kernel_size","stride","dilation"}) op->params[key]=std::make_shared<mortis::RuntimeParameterIntArray>(std::vector<int>{1,1});
  op->params["padding"]=std::make_shared<mortis::RuntimeParameterIntArray>(std::vector<int>{1,1});
  op->params["bias"]=std::make_shared<mortis::RuntimeParameterBool>(false);
  op->params["padding_mode"]=std::make_shared<mortis::RuntimeParameterString>("zeros");
  auto w=std::make_shared<mortis::RuntimeAttribute>(); w->shape={1,1,1,1}; w->type=mortis::RuntimeDataType::kTypeFloat32;
  float value=2; w->weight_data.resize(sizeof(value)); std::memcpy(w->weight_data.data(),&value,sizeof(value)); op->attribute["weight"]=w;
  auto layer=mortis::LayerRegisterer::CreateLayer(op);
  auto x=std::make_shared<mortis::ftensor>(1,1,1); x->Fill(3.f);
  std::vector<mortis::sftensor> y(1);
  ASSERT_EQ(layer->Forward({x},y),mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(y[0]->values(),(std::vector<float>{0,0,0,0,6,0,0,0,0}));
  EXPECT_EQ(layer->Forward({nullptr},y),mortis::InferStatus::kInferFailedInputEmpty);
  std::shared_ptr<mortis::Layer> result;
  op->params.erase("groups");
  EXPECT_EQ(mortis::ConvolutionLayer::GetInstance(op,result),mortis::ParseParameterAttrStatus::kParameterMissingGroups);
}

TEST(Convolution, StrideBatchAndErrors) {
  mortis::ConvolutionLayer conv(1,1,1,1,0,0,2,2,1,false);
  conv.set_weights(std::vector<float>{2});
  auto x=std::make_shared<mortis::ftensor>(1,3,3);
  x->Fill(std::vector<float>{1,2,3,4,5,6,7,8,9});
  std::vector<mortis::sftensor> y(2);
  ASSERT_EQ(conv.Forward({x,x},y),mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(y[0]->values(),(std::vector<float>{2,6,14,18}));
  EXPECT_EQ(y[1]->values(),y[0]->values());
  EXPECT_EQ(conv.Forward({x},y),mortis::InferStatus::kInferFailedInputOutSizeMatchError);
  auto wrong=std::make_shared<mortis::ftensor>(2,3,3);
  y.resize(1);
  EXPECT_EQ(conv.Forward({wrong},y),mortis::InferStatus::kInferFailedChannelParameterError);
  EXPECT_THROW((mortis::ConvolutionLayer(1,2,1,1,0,0,1,1,2,false)),std::invalid_argument);
}

TEST(MaxPooling, NegativePaddingBatchAndCeil) {
  mortis::MaxPoolingLayer pool(1,1,2,2,2,2);
  auto x=std::make_shared<mortis::ftensor>(1,3,3);
  x->Fill(std::vector<float>{-1,-2,-3,-4,-5,-6,-7,-8,-9});
  std::vector<mortis::sftensor> y(2);
  ASSERT_EQ(pool.Forward({x,x},y),mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(y[0]->values(),(std::vector<float>{-1,-2,-4,-5}));
  EXPECT_EQ(y[1]->values(),y[0]->values());
  mortis::MaxPoolingLayer ceil(0,0,2,2,2,2,1,1,true);
  y.resize(1);
  ASSERT_EQ(ceil.Forward({x},y),mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(y[0]->values(),(std::vector<float>{-1,-3,-7,-9}));
  mortis::MaxPoolingLayer dilated(0,0,2,2,1,1,2,2);
  y={nullptr}; ASSERT_EQ(dilated.Forward({x},y),mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(y[0]->values(),(std::vector<float>{-1}));
}
TEST(MaxPooling, RegistryAndValidation) {
  auto op=std::make_shared<mortis::RuntimeOperator>();op->type="nn.MaxPool2d";
  for (const char* key : {"kernel_size","stride"}) op->params[key]=std::make_shared<mortis::RuntimeParameterIntArray>(std::vector<int>{2,2});
  op->params["padding"]=std::make_shared<mortis::RuntimeParameterIntArray>(std::vector<int>{0,0});
  auto layer=mortis::LayerRegisterer::CreateLayer(op);
  auto x=std::make_shared<mortis::ftensor>(2,2,2);
  x->Fill(std::vector<float>{1,2,3,4,-1,-2,-3,-4});
  std::vector<mortis::sftensor> y(1);
  ASSERT_EQ(layer->Forward({x},y),mortis::InferStatus::kInferSuccess);
  EXPECT_EQ(y[0]->values(),(std::vector<float>{4,-1}));
  EXPECT_EQ(layer->Forward({nullptr},y),mortis::InferStatus::kInferFailedInputEmpty);
  std::vector<mortis::sftensor> empty;
  EXPECT_EQ(layer->Forward({x},empty),mortis::InferStatus::kInferFailedInputOutSizeMatchError);
  op->params["return_indices"]=std::make_shared<mortis::RuntimeParameterBool>(true);
  std::shared_ptr<mortis::Layer> result;
  EXPECT_EQ(mortis::MaxPoolingLayer::GetInstance(op,result),mortis::ParseParameterAttrStatus::kParameterMissingUnknown);
}
