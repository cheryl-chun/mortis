#pragma once
#include "runtime/runtime_datatype.hpp"
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace mortis {
struct RuntimeAttribute {
  std::vector<char> weight_data;
  std::vector<int32_t> shape;
  RuntimeDataType type = RuntimeDataType::kTypeUnknown;
  template<class T> std::vector<T> get(bool need_clear_weight = false) {
    static_assert(std::is_trivially_copyable<T>::value, "Weight type must be trivially copyable");
    RuntimeDataType expected = RuntimeDataType::kTypeUnknown;
    if constexpr (std::is_same_v<T, float>) expected = RuntimeDataType::kTypeFloat32;
    else if constexpr (std::is_same_v<T, double>) expected = RuntimeDataType::kTypeFloat64;
    else if constexpr (std::is_same_v<T, int32_t>) expected = RuntimeDataType::kTypeInt32;
    else if constexpr (std::is_same_v<T, int64_t>) expected = RuntimeDataType::kTypeInt64;
    else if constexpr (std::is_same_v<T, int16_t>) expected = RuntimeDataType::kTypeInt16;
    else if constexpr (std::is_same_v<T, int8_t>) expected = RuntimeDataType::kTypeInt8;
    else if constexpr (std::is_same_v<T, uint8_t>) expected = RuntimeDataType::kTypeUInt8;
    if (expected == RuntimeDataType::kTypeUnknown || type != expected)
      throw std::invalid_argument("Weight data type mismatch");
    size_t count = 1;
    for (int32_t dim : shape) {
      if (dim < 0) throw std::invalid_argument("Negative weight dimension");
      if (dim && count > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim))
        throw std::overflow_error("Weight shape overflow");
      count *= static_cast<size_t>(dim);
    }
    if (weight_data.size() % sizeof(T) || count != weight_data.size() / sizeof(T))
      throw std::invalid_argument("Weight shape and byte count disagree");
    std::vector<T> result(count);
    if (!weight_data.empty()) std::memcpy(result.data(), weight_data.data(), weight_data.size());
    if (need_clear_weight) weight_data.clear();
    return result;
  }
};
}
