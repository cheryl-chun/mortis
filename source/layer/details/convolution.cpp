#include "layer/details/convolution.hpp"
#include <limits>
#include <stdexcept>
namespace mortis {
ConvolutionLayer::ConvolutionLayer(uint32_t out, uint32_t in, uint32_t kh, uint32_t kw,
    uint32_t ph, uint32_t pw, uint32_t sh, uint32_t sw, uint32_t groups, bool bias,
    uint32_t dh, uint32_t dw)
    : ParamLayer("Convolution"), out_(out), in_(in), kh_(kh), kw_(kw), ph_(ph), pw_(pw),
      sh_(sh), sw_(sw), groups_(groups), dh_(dh), dw_(dw), use_bias_(bias) {
  if (!out || !in || !kh || !kw || !sh || !sw || !groups || !dh || !dw || in % groups || out % groups)
    throw std::invalid_argument("Invalid Conv2d configuration");
  InitWeightParam(out, in / groups, kh, kw);
  if (bias) InitBiasParam(out, 1, 1, 1);
}
InferStatus ConvolutionLayer::Forward(const std::vector<sftensor>& inputs, std::vector<sftensor>& outputs) {
  if (inputs.empty()) return InferStatus::kInferFailedInputEmpty;
  if (inputs.size() != outputs.size()) return InferStatus::kInferFailedInputOutSizeMatchError;
  if (weights_.size() != out_) return InferStatus::kInferFailedWeightParameterError;
  for (const auto& w : weights_)
    if (!w || w->channels() != in_/groups_ || w->rows() != kh_ || w->cols() != kw_)
      return InferStatus::kInferFailedWeightParameterError;
  if (use_bias_) {
    if (bias_.size() != out_) return InferStatus::kInferFailedBiasParameterError;
    for (const auto& b : bias_) if (!b || b->size() != 1) return InferStatus::kInferFailedBiasParameterError;
  }
  std::vector<std::pair<uint32_t,uint32_t>> sizes;
  for (size_t n = 0; n < inputs.size(); ++n) {
    const auto& x = inputs[n];
    if (!x) return InferStatus::kInferFailedInputEmpty;
    if (x->channels() != in_) return InferStatus::kInferFailedChannelParameterError;
    int64_t h = int64_t(x->rows()) + 2LL*ph_ - (int64_t(dh_)*(kh_-1)+1);
    int64_t w = int64_t(x->cols()) + 2LL*pw_ - (int64_t(dw_)*(kw_-1)+1);
    if (h < 0 || w < 0) return InferStatus::kInferFailedOutputSizeError;
    h = h/sh_+1; w = w/sw_+1;
    if (h > std::numeric_limits<uint32_t>::max() || w > std::numeric_limits<uint32_t>::max())
      return InferStatus::kInferFailedOutputSizeError;
    if (outputs[n] && (outputs[n]->channels()!=out_ || outputs[n]->rows()!=h || outputs[n]->cols()!=w))
      return InferStatus::kInferFailedShapeParameterError;
    sizes.emplace_back(h,w);
  }
  // Compute every result before writing any output: input/output aliasing is safe.
  std::vector<sftensor> results;
  for (size_t n=0; n<inputs.size(); ++n) {
    auto y=std::make_shared<ftensor>(out_, sizes[n].first, sizes[n].second);
    const auto& x=inputs[n];
    for (uint32_t oc=0; oc<out_; ++oc)
      for (uint32_t r=0; r<y->rows(); ++r) for (uint32_t c=0; c<y->cols(); ++c) {
        float sum=use_bias_ ? bias_[oc]->at(0,0,0) : 0.f;
        const uint32_t first=(oc/(out_/groups_))*(in_/groups_);
        for (uint32_t ic=0; ic<in_/groups_; ++ic)
          for (uint32_t kr=0; kr<kh_; ++kr) for (uint32_t kc=0; kc<kw_; ++kc) {
            int64_t ir=int64_t(r)*sh_-ph_+int64_t(kr)*dh_;
            int64_t jc=int64_t(c)*sw_-pw_+int64_t(kc)*dw_;
            if (ir>=0 && jc>=0 && ir<x->rows() && jc<x->cols())
              sum+=x->at(first+ic,ir,jc)*weights_[oc]->at(ic,kr,kc);
          }
        y->at(oc,r,c)=sum;
      }
    results.push_back(y);
  }
  for (size_t n=0;n<outputs.size();++n) {
    if (!outputs[n]) outputs[n]=results[n];
    else outputs[n]->Fill(results[n]->values());
  }
  return InferStatus::kInferSuccess;
}
ParseParameterAttrStatus ConvolutionLayer::GetInstance(const std::shared_ptr<RuntimeOperator>& op,
                                                      std::shared_ptr<Layer>& layer) {
  using S=ParseParameterAttrStatus;
  if (!op) return S::kParameterMissingUnknown;
  auto integer=[&](const char* key) { auto it=op->params.find(key); return it==op->params.end()?nullptr:std::dynamic_pointer_cast<RuntimeParameterInt>(it->second); };
  auto pair=[&](const char* key) { auto it=op->params.find(key); return it==op->params.end()?nullptr:std::dynamic_pointer_cast<RuntimeParameterIntArray>(it->second); };
  auto in=integer("in_channels"), out=integer("out_channels"), groups=integer("groups");
  if (!in || in->value<=0) return S::kParameterMissingInChannel;
  if (!out || out->value<=0) return S::kParameterMissingOutChannel;
  if (!groups || groups->value<=0 || in->value%groups->value || out->value%groups->value) return S::kParameterMissingGroups;
  auto k=pair("kernel_size"), p=pair("padding"), s=pair("stride"), d=pair("dilation");
  auto valid=[](const auto& v,int min) {return v && v->value.size()==2 && v->value[0]>=min && v->value[1]>=min;};
  if (!valid(k,1)) return S::kParameterMissingKernel;
  if (!valid(p,0)) return S::kParameterMissingPadding;
  if (!valid(s,1)) return S::kParameterMissingStride;
  if (!valid(d,1)) return S::kParameterMissingDilation;
  auto bi=op->params.find("bias"), mode=op->params.find("padding_mode");
  auto b=bi==op->params.end()?nullptr:std::dynamic_pointer_cast<RuntimeParameterBool>(bi->second);
  auto m=mode==op->params.end()?nullptr:std::dynamic_pointer_cast<RuntimeParameterString>(mode->second);
  if (!b) return S::kParameterMissingUseBias;
  if (!m || m->value!="zeros") return S::kParameterMissingPaddingMode;
  auto wi=op->attribute.find("weight");
  if (wi==op->attribute.end() || !wi->second || wi->second->shape!=std::vector<int32_t>{out->value,in->value/groups->value,k->value[0],k->value[1]}) return S::kAttrMissingWeight;
  std::vector<float> weights, bias;
  try { weights=wi->second->get<float>(); } catch (const std::exception&) {return S::kAttrMissingWeight;}
  if (b->value) {
    auto it=op->attribute.find("bias");
    if (it==op->attribute.end() || !it->second || it->second->shape!=std::vector<int32_t>{out->value}) return S::kAttrMissingBias;
    try {bias=it->second->get<float>();} catch (const std::exception&) {return S::kAttrMissingBias;}
  }
  auto conv=std::make_shared<ConvolutionLayer>(out->value,in->value,k->value[0],k->value[1],p->value[0],p->value[1],s->value[0],s->value[1],groups->value,b->value,d->value[0],d->value[1]);
  conv->set_weights(weights);
  if (b->value) conv->set_bias(bias);
  layer=conv; return S::kParameterAttrParseSuccess;
}
}
