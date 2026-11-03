// Tencent is pleased to support the open source community by making ncnn available.
//
// Copyright (C) 2021 THL A29 Limited, a Tencent company. All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License"); you may not use this file except
// in compliance with the License. You may obtain a copy of the License slice
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software distributed
// under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
// CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.

#include "runtime/attribute.hpp"
#include <cstring>
#include <stdexcept>
#include <limits>
namespace pnnx {
Attribute::Attribute(const std::initializer_list<int> &_shape, const std::vector<float> &t) {
  type = 1;
  shape = _shape;

  std::size_t count = 1;
  for (int dim : shape) {
    if (dim < 0 || (dim > 0 && count > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(dim)))
      throw std::invalid_argument("invalid attribute shape");
    count *= static_cast<std::size_t>(dim);
  }
  if (count != t.size()) throw std::invalid_argument("attribute shape/data mismatch");
  data.resize(t.size() * sizeof(float));
  if (!data.empty()) std::memcpy(data.data(), t.data(), data.size());
}

bool operator==(const Attribute &lhs, const Attribute &rhs) {
  if (lhs.type != rhs.type)
    return false;

  if (lhs.type == 0)
    return true;

  if (lhs.shape != rhs.shape)
    return false;

  if (lhs.data != rhs.data)
    return false;

  return true;
}

Attribute operator+(const Attribute &a, const Attribute &b) {
  Attribute c;

  if (a.type != b.type) {
    fprintf(stderr, "concat attribute type mismatch\n");
    return c;
  }

  if (a.shape.size() != b.shape.size()) {
    fprintf(stderr, "concat attribute shape rank mismatch\n");
    return c;
  }

  for (int i = 1; i < (int) a.shape.size(); i++) {
    if (a.shape[i] != b.shape[i]) {
      fprintf(stderr, "concat attribute shape mismatch\n");
      return c;
    }
  }

  c.type = a.type;
  c.shape = a.shape;
  if (c.shape.empty() || c.shape[0] > std::numeric_limits<int>::max() - b.shape[0])
    return Attribute();
  c.shape[0] += b.shape[0]; // concat the first dim

  c.data.resize(a.data.size() + b.data.size());
  if (!a.data.empty()) memcpy(c.data.data(), a.data.data(), a.data.size());
  if (!b.data.empty()) memcpy(c.data.data() + a.data.size(), b.data.data(), b.data.size());

  return c;
}


}
