#include "runtime/ir.h"
#include <gtest/gtest.h>
#include <cstring>
#include <filesystem>

TEST(Parameter, ScalarsAndLists) {
    using pnnx::Parameter;
    EXPECT_EQ(Parameter::parse_from_string("True"), Parameter(true));
    EXPECT_EQ(Parameter::parse_from_string("-224"), Parameter(-224));
    EXPECT_EQ(Parameter::parse_from_string("1e-3"), Parameter(.001f));
    EXPECT_EQ(Parameter::parse_from_string("(1,2,3)"), Parameter(std::vector<int>{1,2,3}));
    EXPECT_EQ(Parameter::parse_from_string("[1.5,2.5]"), Parameter(std::vector<float>{1.5f,2.5f}));
    EXPECT_EQ(Parameter::parse_from_string("nearest"), Parameter("nearest"));
    EXPECT_EQ(Parameter::parse_from_string(""), Parameter());
    EXPECT_EQ(Parameter::parse_from_string("(1,2.5)"), Parameter(std::vector<float>{1.f,2.5f}));
}
TEST(Attribute, BytesAndConcat) {
    pnnx::Attribute a({1,2}, {1.f,2.f}), b({1,2}, {3.f,4.f});
    auto result = a + b;
    EXPECT_EQ(result.shape, (std::vector<int>{2,2}));
    ASSERT_EQ(result.data.size(), 4*sizeof(float));
    float last;
    std::memcpy(&last, result.data.data()+3*sizeof(float), sizeof(float));
    EXPECT_FLOAT_EQ(last,4.f);
    EXPECT_THROW(pnnx::Attribute({2,2}, {1.f}), std::invalid_argument);
    EXPECT_EQ((pnnx::Attribute() + pnnx::Attribute()).type, 0);
}
TEST(Graph, OwnershipAndConsumers) {
    pnnx::Graph graph;
    auto* input = graph.new_operator("pnnx.Input","input");
    auto* value = graph.new_operand("0");
    EXPECT_EQ(value->producer,nullptr);
    EXPECT_EQ(value->type,0);
    value->consumers.push_back(input);
    value->remove_consumer(nullptr);
    EXPECT_EQ(value->consumers.size(),1);
    value->remove_consumer(input);
    EXPECT_TRUE(value->consumers.empty());
    EXPECT_EQ(graph.get_operand("0"),value);
    EXPECT_EQ(graph.get_operand("missing"),nullptr);
}
TEST(Graph, LoadLinearModel) {
    pnnx::Graph graph;
    const std::string base = std::string(MORTIS_SOURCE_DIR) + "/artifacts";
    if (!std::filesystem::exists(base + "/model.pnnx.param") ||
        !std::filesystem::exists(base + "/model.pnnx.bin")) {
        GTEST_SKIP() << "Generate local model files first; see README.md.";
    }
    ASSERT_EQ(graph.load(base+"/model.pnnx.param",base+"/model.pnnx.bin"),0);
    ASSERT_EQ(graph.ops.size(),3);
    ASSERT_EQ(graph.operands.size(),2);
    const auto* fc=graph.ops.at(1);
    EXPECT_EQ(fc->type,"nn.Linear");
    EXPECT_EQ(fc->params.at("in_features").i,224);
    EXPECT_EQ(fc->params.at("out_features").i,384);
    EXPECT_EQ(fc->attrs.at("weight").shape,(std::vector<int>{384,224}));
    EXPECT_EQ(fc->attrs.at("weight").data.size(),384*224*sizeof(float));
    EXPECT_EQ(fc->inputs.at(0)->producer,graph.ops.at(0));
    EXPECT_EQ(fc->outputs.at(0)->consumers.at(0),graph.ops.at(2));
    ASSERT_EQ(graph.load(base+"/model.pnnx.param",base+"/model.pnnx.bin"),0);
    EXPECT_EQ(graph.ops.size(),3);
}
