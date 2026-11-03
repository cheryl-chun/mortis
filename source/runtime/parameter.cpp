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

#include "runtime/parameter.hpp"
#include <sstream>
#include <stdexcept>
namespace pnnx {
bool operator==(const Parameter &lhs, const Parameter &rhs) {
  if (lhs.type != rhs.type)
    return false;

  if (lhs.type == 0)
    return true;

  if (lhs.type == 1 && lhs.b == rhs.b)
    return true;

  if (lhs.type == 2 && lhs.i == rhs.i)
    return true;

  if (lhs.type == 3 && lhs.f == rhs.f)
    return true;

  if (lhs.type == 4 && lhs.s == rhs.s)
    return true;

  if (lhs.type == 5 && lhs.ai == rhs.ai)
    return true;

  if (lhs.type == 6 && lhs.af == rhs.af)
    return true;

  if (lhs.type == 7 && lhs.as == rhs.as)
    return true;

  return false;
}


Parameter Parameter::parse_from_string(const std::string& value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  const auto text = value.substr(first,last-first+1);
  if (text == "None" || text == "()" || text == "[]") return {};
  if (text == "True" || text == "False") return Parameter(text == "True");
  if (text.front() == '(' || text.front() == '[') {
    if ((text.front() == '(' && text.back() != ')') ||
        (text.front() == '[' && text.back() != ']'))
      throw std::invalid_argument("unterminated parameter list");
    std::istringstream stream(text.substr(1,text.size()-2));
    std::vector<Parameter> values;
    std::string item;
    bool strings=false, floats=false;
    while (std::getline(stream,item,',')) {
      auto p = parse_from_string(item);
      if (p.type == 0) continue;
      if (p.type != 2 && p.type != 3 && p.type != 4)
        throw std::invalid_argument("unsupported parameter list element");
      strings |= p.type == 4;
      floats |= p.type == 3;
      values.push_back(p);
    }
    if (values.empty()) return {};
    Parameter p;
    p.type = strings ? 7 : floats ? 6 : 5;
    for (const auto& v : values) {
      if (strings) {
        if (v.type != 4) throw std::invalid_argument("mixed string/numeric list");
        p.as.push_back(v.s);
      } else if (floats) p.af.push_back(v.type == 2 ? static_cast<float>(v.i) : v.f);
      else p.ai.push_back(v.i);
    }
    return p;
  }
  if ((text.front() == '\'' && text.back() == '\'') ||
      (text.front() == '"' && text.back() == '"'))
    return Parameter(text.substr(1,text.size()-2));
  const bool numeric = text.find_first_of("+-0123456789.") == 0;
  if (numeric) {
    std::size_t consumed=0;
    if (text.find_first_of(".eE") != std::string::npos) {
      float result=std::stof(text,&consumed);
      if (consumed == text.size()) return Parameter(result);
    } else {
      int result=std::stoi(text,&consumed);
      if (consumed == text.size()) return Parameter(result);
    }
  }
  return Parameter(text);
}
} // namespace pnnx
