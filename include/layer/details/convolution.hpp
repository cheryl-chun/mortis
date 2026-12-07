#pragma once
#include "layer/abstract/param_layer.hpp"
namespace mortis {
class ConvolutionLayer : public ParamLayer {
 public:
  ConvolutionLayer(uint32_t out, uint32_t in, uint32_t kh, uint32_t kw,
      uint32_t ph, uint32_t pw, uint32_t sh, uint32_t sw, uint32_t groups,
      bool bias = true, uint32_t dh = 1, uint32_t dw = 1);
  using Layer::Forward;
  InferStatus Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs) override;
  static ParseParameterAttrStatus GetInstance(const std::shared_ptr<RuntimeOperator>& op,
                                              std::shared_ptr<Layer>& layer);
 private:
  uint32_t out_, in_, kh_, kw_, ph_, pw_, sh_, sw_, groups_, dh_, dw_;
  bool use_bias_;
};
}
