#include "layer/details/relu.hpp"
namespace mortis {
ParseParameterAttrStatus ReluLayer::GetInstance(
    const std::shared_ptr<RuntimeOperator>& op, std::shared_ptr<Layer>& layer) {
  if (!op) return ParseParameterAttrStatus::kParameterMissingUnknown;
  layer = std::make_shared<ReluLayer>();
  return ParseParameterAttrStatus::kParameterAttrParseSuccess;
}
InferStatus ReluLayer::Forward(const std::vector<sftensor>& inputs,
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
    for (float& x : values) x = x > 0.f ? x : 0.f;
    if (!outputs[i]) outputs[i] = (inputs[i]->raw_shapes().size() == 1 ? std::make_shared<ftensor>(inputs[i]->size()) : inputs[i]->raw_shapes().size() == 2 ? std::make_shared<ftensor>(inputs[i]->rows(), inputs[i]->cols()) : std::make_shared<ftensor>(inputs[i]->channels(), inputs[i]->rows(), inputs[i]->cols()));
    outputs[i]->Fill(values);
  }
  return InferStatus::kInferSuccess;
}
}
