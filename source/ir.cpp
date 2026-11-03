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

#include "runtime/ir.h"
#include "runtime/store_zip.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
namespace pnnx {
static size_t type_to_elemsize(int type) {
  if (type == 1) return 4;
  if (type == 2) return 8;
  if (type == 3) return 2;
  if (type == 4) return 4;
  if (type == 5) return 8;
  if (type == 6) return 2;
  if (type == 7) return 1;
  if (type == 8) return 1;
  if (type == 9) return 1;
  if (type == 10) return 8;
  if (type == 11) return 16;
  if (type == 12) return 4;
  return 0; // null
}

static int string_to_type(const char *s) {
  if (strcmp(s, "f32") == 0) return 1;
  if (strcmp(s, "f64") == 0) return 2;
  if (strcmp(s, "f16") == 0) return 3;
  if (strcmp(s, "i32") == 0) return 4;
  if (strcmp(s, "i64") == 0) return 5;
  if (strcmp(s, "i16") == 0) return 6;
  if (strcmp(s, "i8") == 0) return 7;
  if (strcmp(s, "u8") == 0) return 8;
  if (strcmp(s, "bool") == 0) return 9;
  if (strcmp(s, "cp64") == 0) return 10;
  if (strcmp(s, "cp128") == 0) return 11;
  if (strcmp(s, "cp32") == 0) return 12;
  return 0; // null
}

static void load_parameter(Operator *op, const std::string &key, const std::string &value) {
  op->params[key] = Parameter::parse_from_string(value);
}

static void load_input_key(Operator *op, const std::string &key, const std::string &value) {
  op->inputnames.resize(op->inputs.size());

  for (size_t i = 0; i < op->inputs.size(); i++) {
    const Operand *oprand = op->inputs[i];
    if (oprand->name == value) {
      op->inputnames[i] = key;
      break;
    }
  }
}

static void load_shape(Operator *op, const std::string &key, const std::string &value) {
  Operand *operand = 0;
  for (auto r : op->inputs) {
    if (r->name == key) {
      operand = r;
      break;
    }
  }

  if (!operand) {
    for (auto r : op->outputs) {
      if (r->name == key) {
        operand = r;
        break;
      }
    }
  }

  if (!operand) {
    fprintf(stderr, "no such operand %s for operator %s\n", key.c_str(), op->name.c_str());
    return;
  }

  // type
  std::string typestr = value.substr(value.find_last_of(')') + 1);
  operand->type = string_to_type(typestr.c_str());

  // shape
  std::string lc = value.substr(1, value.find_last_of(')') - 1);
  std::istringstream lcss(lc);

  operand->shape.clear();
  while (!lcss.eof()) {
    std::string elem;
    std::getline(lcss, elem, ',');

    if (elem == "?") {
      operand->shape.push_back(-1);
    } else {
      int i = std::stoi(elem);
      operand->shape.push_back(i);
    }
  }
}

static void load_attribute(Operator *op, const std::string &key, const std::string &value, StoreZipReader &szr) {
  Attribute &a = op->attrs[key];

  // type
  std::string typestr = value.substr(value.find_last_of(')') + 1);
  a.type = string_to_type(typestr.c_str());

  if (a.type == 0)
    return;

  // shape
  std::string lc = value.substr(1, value.find_last_of(')') - 1);
  std::istringstream lcss(lc);

  a.shape.clear();
  while (!lcss.eof()) {
    std::string elem;
    std::getline(lcss, elem, ',');

    int i = std::stoi(elem);
    a.shape.push_back(i);
  }

  if (a.shape.empty())
    return;

  // weight_data
  size_t size = 1;
  for (int i : a.shape) {
    size *= i;
  }

  size_t bytesize = size * type_to_elemsize(a.type);

  std::string filename = op->name + "." + key;

  size_t filesize = szr.get_file_size(filename);

  if (filesize == 0) {
    // no such file
    return;
  }

  if (filesize != bytesize) {
    throw std::runtime_error("attribute file size mismatch: " + filename);
  }

  a.data.resize(bytesize);
  if (szr.read_file(filename, a.data.data()) != 0)
    throw std::runtime_error("attribute read failed: " + filename);
}

int Graph::load(const std::string &parampath, const std::string &binpath) {
  std::ifstream is(parampath, std::ios::in | std::ios::binary);
  if (!is.good()) {
    fprintf(stderr, "open failed\n");
    return -1;
  }

  StoreZipReader szr;
  if (szr.open(binpath) != 0) {
    fprintf(stderr, "open failed\n");
    return -1;
  }

  int magic = 0;
  {
    std::string line;
    std::getline(is, line);
    std::istringstream iss(line);

    iss >> magic;
  }

  int operator_count = 0;
  int operand_count = 0;
  {
    std::string line;
    std::getline(is, line);
    std::istringstream iss(line);

    iss >> operator_count >> operand_count;
  }

  if (magic != 7767517 || operator_count < 0 || operand_count < 0) return -1;
  clear();
  try {
  for (int i = 0; i < operator_count; i++) {
    std::string line;
    std::getline(is, line);
    std::istringstream iss(line);

    std::string type;
    std::string name;
    int input_count = 0;
    int output_count = 0;

    if (!(iss >> type >> name >> input_count >> output_count) || input_count < 0 || output_count < 0)
      throw std::runtime_error("invalid operator line");

    Operator *op = new_operator(type, name);

    for (int j = 0; j < input_count; j++) {
      std::string operand_name;
      iss >> operand_name;

      Operand *r = get_operand(operand_name);
      if (!r) throw std::runtime_error("unknown input operand: " + operand_name);
      r->consumers.push_back(op);
      op->inputs.push_back(r);
    }

    for (int j = 0; j < output_count; j++) {
      std::string operand_name;
      iss >> operand_name;

      Operand *r = new_operand(operand_name);
      r->producer = op;
      op->outputs.push_back(r);
    }

    // key=value
    while (!iss.eof()) {
      std::string param;

      iss >> param;

      std::string key;
      std::string value;
      std::istringstream pss(param);
      std::getline(pss, key, '=');
      std::getline(pss, value);
      if (key.empty()) {
        continue;
      }
      if (key[0] == '@') {
        // attribute
        load_attribute(op, key.substr(1), value, szr);
      } else if (key[0] == '$') {
        // operand input key
        load_input_key(op, key.substr(1), value);
      } else if (key[0] == '#') {
        // operand shape
        load_shape(op, key.substr(1), value);
      } else {
        // parameter
        load_parameter(op, key, value);
      }
    }
  }

  if (operands.size() != static_cast<size_t>(operand_count))
    throw std::runtime_error("operand count mismatch");
  } catch (const std::exception& e) {
    fprintf(stderr, "graph load failed: %s\\n", e.what());
    clear();
    return -1;
  }
  return 0;
}


Graph::~Graph() { clear(); }
void Graph::clear() noexcept {
  for (auto* op : ops) delete op;
  for (auto* operand : operands) delete operand;
  ops.clear();
  operands.clear();
}
Operator *Graph::new_operator(const std::string &type, const std::string &name) {
  Operator *op = new Operator;
  op->type = type;
  op->name = name;
  ops.push_back(op);
  return op;
}

Operand *Graph::new_operand(const std::string &name) {
  Operand *r = new Operand;
  r->name = name;
  operands.push_back(r);
  return r;
}

Operand *Graph::get_operand(const std::string &name) {
  for (Operand *r : operands) {
    if (r->name == name)
      return r;
  }

  return 0;
}

const Operand *Graph::get_operand(const std::string &name) const {
  for (const Operand *r : operands) {
    if (r->name == name)
      return r;
  }

  return 0;
}


}
