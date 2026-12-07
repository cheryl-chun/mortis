#pragma once
#include "layer/abstract/non_param_layer.hpp"
namespace mortis {
class SigmoidLayer : public NonParamLayer {
 public:
  SigmoidLayer() : NonParamLayer("Sigmoid") {}
  using Layer::Forward;
  InferStatus Forward(const std::vector<sftensor>& inputs,
                      std::vector<sftensor>& outputs) override;
  static ParseParameterAttrStatus GetInstance(
      const std::shared_ptr<RuntimeOperator>& op, std::shared_ptr<Layer>& layer);
};
}
