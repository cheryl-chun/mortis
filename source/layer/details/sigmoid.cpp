#include "layer/details/sigmoid.hpp"
#include <cmath>
namespace mortis {
ParseParameterAttrStatus SigmoidLayer::GetInstance(
    const std::shared_ptr<RuntimeOperator>& op, std::shared_ptr<Layer>& layer) {
  if (!op) return ParseParameterAttrStatus::kParameterMissingUnknown;
  layer = std::make_shared<SigmoidLayer>();
  return ParseParameterAttrStatus::kParameterAttrParseSuccess;
}
InferStatus SigmoidLayer::Forward(const std::vector<sftensor>& inputs,
                                 std::vector<sftensor>& outputs) {
  if (inputs.empty()) return InferStatus::kInferFailedInputEmpty;
  if (outputs.size() != inputs.size()) return InferStatus::kInferFailedInputOutSizeMatchError;
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i] || inputs[i]->size() == 0) return InferStatus::kInferFailedInputEmpty;
    if (outputs[i] && (outputs[i]->rows() != inputs[i]->rows() ||
        outputs[i]->cols() != inputs[i]->cols() || outputs[i]->channels() != inputs[i]->channels()))
      return InferStatus::kInferFailedShapeParameterError;
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto values = inputs[i]->values();
    for (float& x : values) {
      if (x >= 0.f) x = 1.f / (1.f + std::exp(-x));
      else { const float e = std::exp(x); x = e / (1.f + e); }
    }
    if (!outputs[i]) outputs[i] = (inputs[i]->raw_shapes().size() == 1 ? std::make_shared<ftensor>(inputs[i]->size()) : std::make_shared<ftensor>(inputs[i]->channels(), inputs[i]->rows(), inputs[i]->cols()));
    outputs[i]->Fill(values);
  }
  return InferStatus::kInferSuccess;
}
}
