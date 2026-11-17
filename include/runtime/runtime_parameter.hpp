#pragma once
#include "runtime/parameter.hpp"
#include <memory>
#include <stdexcept>

namespace mortis {
enum class RuntimeParameterType {
  kParameterUnknown = 0, kParameterBool = 1, kParameterInt = 2,
  kParameterFloat = 3, kParameterString = 4, kParameterIntArray = 5,
  kParameterFloatArray = 6, kParameterStringArray = 7
};
struct RuntimeParameter {
  explicit RuntimeParameter(RuntimeParameterType t = RuntimeParameterType::kParameterUnknown) : type(t) {}
  virtual ~RuntimeParameter() = default;
  RuntimeParameterType type;
  static std::shared_ptr<RuntimeParameter> FromPnnx(const pnnx::Parameter& parameter);
};
template<class T, RuntimeParameterType Kind>
struct RuntimeParameterValue : RuntimeParameter {
  RuntimeParameterValue() : RuntimeParameter(Kind) {}
  explicit RuntimeParameterValue(const T& v) : RuntimeParameter(Kind), value(v) {}
  T value{};
};
using RuntimeParameterBool = RuntimeParameterValue<bool, RuntimeParameterType::kParameterBool>;
using RuntimeParameterInt = RuntimeParameterValue<int, RuntimeParameterType::kParameterInt>;
using RuntimeParameterFloat = RuntimeParameterValue<float, RuntimeParameterType::kParameterFloat>;
using RuntimeParameterString = RuntimeParameterValue<std::string, RuntimeParameterType::kParameterString>;
using RuntimeParameterIntArray = RuntimeParameterValue<std::vector<int>, RuntimeParameterType::kParameterIntArray>;
using RuntimeParameterFloatArray = RuntimeParameterValue<std::vector<float>, RuntimeParameterType::kParameterFloatArray>;
using RuntimeParameterStringArray = RuntimeParameterValue<std::vector<std::string>, RuntimeParameterType::kParameterStringArray>;
inline std::shared_ptr<RuntimeParameter> RuntimeParameter::FromPnnx(const pnnx::Parameter& p) {
  switch (p.type) {
    case 0: return std::make_shared<RuntimeParameter>();
    case 1: return std::make_shared<RuntimeParameterBool>(p.b);
    case 2: return std::make_shared<RuntimeParameterInt>(p.i);
    case 3: return std::make_shared<RuntimeParameterFloat>(p.f);
    case 4: return std::make_shared<RuntimeParameterString>(p.s);
    case 5: return std::make_shared<RuntimeParameterIntArray>(p.ai);
    case 6: return std::make_shared<RuntimeParameterFloatArray>(p.af);
    case 7: return std::make_shared<RuntimeParameterStringArray>(p.as);
    default: throw std::invalid_argument("Unsupported pnnx parameter type");
  }
}
}
