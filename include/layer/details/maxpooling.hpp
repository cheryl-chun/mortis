#pragma once
#include "layer/abstract/non_param_layer.hpp"
namespace mortis {
class MaxPoolingLayer : public NonParamLayer {
 public:
  MaxPoolingLayer(uint32_t ph,uint32_t pw,uint32_t kh,uint32_t kw,uint32_t sh,uint32_t sw,
                  uint32_t dh=1,uint32_t dw=1,bool ceil_mode=false);
  using Layer::Forward;
  InferStatus Forward(const std::vector<sftensor>& inputs,std::vector<sftensor>& outputs) override;
  static ParseParameterAttrStatus GetInstance(const std::shared_ptr<RuntimeOperator>& op,std::shared_ptr<Layer>& layer);
 private:
  uint32_t ph_,pw_,kh_,kw_,sh_,sw_,dh_,dw_;
  bool ceil_;
};
}
