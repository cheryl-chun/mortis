#pragma once
#include "layer/abstract/non_param_layer.hpp"
namespace mortis {
class ReluLayer : public NonParamLayer {
 public:
  ReluLayer() : NonParamLayer("Relu") {}
  using Layer::Forward;
  InferStatus Forward(const std::vector<sftensor>& inputs,
                      std::vector<sftensor>& outputs) override;
  static ParseParameterAttrStatus GetInstance(
      const std::shared_ptr<RuntimeOperator>& op, std::shared_ptr<Layer>& layer);
};
}
