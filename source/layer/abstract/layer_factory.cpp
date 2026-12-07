// MIT License
// Copyright (c) 2022 - 傅莘莘
// Source URL: https://github.com/zjhellofss/KuiperInfer
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// Created by fss on 22-11-17.

#include "layer/abstract/layer_factory.hpp"
#include "runtime/runtime_ir.hpp"
#include "layer/details/sigmoid.hpp"
#include "layer/details/relu.hpp"
#include "layer/details/convolution.hpp"
#include "layer/details/maxpooling.hpp"

namespace mortis {
void LayerRegisterer::RegisterCreator(const std::string& layer_type,
                                      const Creator& creator) {
  CHECK(creator != nullptr);
  CHECK(!layer_type.empty());
  CreateRegistry& registry = Registry();
  CHECK_EQ(registry.count(layer_type), 0)
      << "Layer type: " << layer_type << " has already registered!";
  registry.insert({layer_type, creator});
}

LayerRegisterer::CreateRegistry& LayerRegisterer::Registry() {
  // Explicit reference keeps the built-in creator linked in static-library builds.
  static CreateRegistry registry{{"nn.Sigmoid", SigmoidLayer::GetInstance},
                                 {"nn.ReLU", ReluLayer::GetInstance},
                                 {"nn.Conv2d", ConvolutionLayer::GetInstance},
                                 {"nn.MaxPool2d", MaxPoolingLayer::GetInstance}};
  return registry;
}

std::shared_ptr<Layer> LayerRegisterer::CreateLayer(
    const std::shared_ptr<RuntimeOperator>& op) {
  CHECK(op != nullptr);
  CreateRegistry& registry = Registry();
  const std::string& layer_type = op->type;
  LOG_IF(FATAL, registry.count(layer_type) <= 0)
      << "Can not find the layer type: " << layer_type;
  const auto& creator = registry.find(layer_type)->second;

  LOG_IF(FATAL, !creator) << "Layer creator is empty!";
  std::shared_ptr<Layer> layer;// 空的layer
  const auto& status = creator(op, layer);
  LOG_IF(FATAL, status != ParseParameterAttrStatus::kParameterAttrParseSuccess)
      << "Create the layer: " << layer_type
      << " failed, error code: " << int(status);
  CHECK(layer != nullptr) << "Creator returned a null layer: " << layer_type;
  layer->set_runtime_operator(op);
  return layer;
}

std::vector<std::string> LayerRegisterer::layer_types() {
  std::vector<std::string> layer_types;
  static CreateRegistry& registry = Registry();
  for (const auto& [layer_type, _] : registry) {
    layer_types.push_back(layer_type);
  }
  return layer_types;
}
}  // namespace mortis
