#include "layer/details/maxpooling.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
namespace mortis {
MaxPoolingLayer::MaxPoolingLayer(uint32_t ph,uint32_t pw,uint32_t kh,uint32_t kw,uint32_t sh,uint32_t sw,uint32_t dh,uint32_t dw,bool ceil_mode)
 : NonParamLayer("MaxPooling"),ph_(ph),pw_(pw),kh_(kh),kw_(kw),sh_(sh),sw_(sw),dh_(dh),dw_(dw),ceil_(ceil_mode) {
  if (!kh || !kw || !sh || !sw || !dh || !dw || ph>kh/2 || pw>kw/2)
    throw std::invalid_argument("Invalid MaxPool2d configuration");
}
InferStatus MaxPoolingLayer::Forward(const std::vector<sftensor>& inputs,std::vector<sftensor>& outputs) {
  if (inputs.empty()) return InferStatus::kInferFailedInputEmpty;
  if (inputs.size()!=outputs.size()) return InferStatus::kInferFailedInputOutSizeMatchError;
  auto dimension=[&](uint32_t in,uint32_t p,uint32_t k,uint32_t s,uint32_t d) -> int64_t {
    const int64_t numerator=int64_t(in)+2LL*p-int64_t(d)*(k-1)-1;
    const int64_t adjusted=numerator+(ceil_ ? s-1 : 0);
    int64_t out=adjusted/int64_t(s)-(adjusted<0 && adjusted%int64_t(s)!=0)+1;
    if (ceil_ && (out-1)*s>=int64_t(in)+p) --out;
    return out;
  };
  std::vector<std::pair<uint32_t,uint32_t>> sizes;
  for (size_t n=0;n<inputs.size();++n) {
    const auto& x=inputs[n];
    if (!x) return InferStatus::kInferFailedInputEmpty;
    auto h=dimension(x->rows(),ph_,kh_,sh_,dh_),w=dimension(x->cols(),pw_,kw_,sw_,dw_);
    if (h<=0 || w<=0 || h>std::numeric_limits<uint32_t>::max() || w>std::numeric_limits<uint32_t>::max()) return InferStatus::kInferFailedOutputSizeError;
    if (outputs[n] && (outputs[n]->channels()!=x->channels() || outputs[n]->rows()!=h || outputs[n]->cols()!=w)) return InferStatus::kInferFailedShapeParameterError;
    sizes.emplace_back(h,w);
  }
  std::vector<sftensor> results;
  for (size_t n=0;n<inputs.size();++n) {
    const auto& x=inputs[n];
    auto y=std::make_shared<ftensor>(x->channels(),sizes[n].first,sizes[n].second);
    for (uint32_t ch=0;ch<x->channels();++ch)
      for (uint32_t r=0;r<y->rows();++r) for (uint32_t c=0;c<y->cols();++c) {
        float best=-std::numeric_limits<float>::infinity();
        for (uint32_t kr=0;kr<kh_;++kr) for (uint32_t kc=0;kc<kw_;++kc) {
          int64_t ir=int64_t(r)*sh_-ph_+int64_t(kr)*dh_,ic=int64_t(c)*sw_-pw_+int64_t(kc)*dw_;
          if (ir>=0 && ic>=0 && ir<x->rows() && ic<x->cols()) {
            float v=x->at(ch,ir,ic);
            if (v>best || std::isnan(v)) best=v;
          }
        }
        y->at(ch,r,c)=best;
      }
    results.push_back(y);
  }
  for (size_t n=0;n<outputs.size();++n) {
    if (!outputs[n]) outputs[n]=results[n]; else outputs[n]->Fill(results[n]->values());
  }
  return InferStatus::kInferSuccess;
}
ParseParameterAttrStatus MaxPoolingLayer::GetInstance(const std::shared_ptr<RuntimeOperator>& op,std::shared_ptr<Layer>& layer) {
  using S=ParseParameterAttrStatus;
  if (!op) return S::kParameterMissingUnknown;
  auto pair=[&](const char* key) {auto it=op->params.find(key);return it==op->params.end()?nullptr:std::dynamic_pointer_cast<RuntimeParameterIntArray>(it->second);};
  auto k=pair("kernel_size"),p=pair("padding"),s=pair("stride"),d=pair("dilation");
  auto valid=[](const auto& v,int min){return v && v->value.size()==2 && v->value[0]>=min && v->value[1]>=min;};
  if (!valid(k,1)) return S::kParameterMissingKernel;
  if (!valid(p,0) || p->value[0]>k->value[0]/2 || p->value[1]>k->value[1]/2) return S::kParameterMissingPadding;
  if (!valid(s,1)) return S::kParameterMissingStride;
  if (op->params.count("dilation") && !valid(d,1)) return S::kParameterMissingDilation;
  bool ceil=false;
  for (const char* key : {"ceil_mode","return_indices"}) {
    auto it=op->params.find(key);
    if (it!=op->params.end()) {
      auto b=std::dynamic_pointer_cast<RuntimeParameterBool>(it->second);
      if (!b || (std::string(key)=="return_indices" && b->value)) return S::kParameterMissingUnknown;
      if (std::string(key)=="ceil_mode") ceil=b->value;
    }
  }
  layer=std::make_shared<MaxPoolingLayer>(p->value[0],p->value[1],k->value[0],k->value[1],s->value[0],s->value[1],d?d->value[0]:1,d?d->value[1]:1,ceil);
  return S::kParameterAttrParseSuccess;
}
}
