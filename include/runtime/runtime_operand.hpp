#ifndef MORTIS_INCLUDE_PARSER_RUNTIME_OPERAND_HPP_
#define MORTIS_INCLUDE_PARSER_RUNTIME_OPERAND_HPP_
#include <vector>
#include <string>
#include <memory>
#include "data/tensor.hpp"
#include "runtime_datatype.hpp"

namespace mortis {

struct RuntimeOperand {
    std::string name;
    std::vector<int32_t> shapes;
    std::vector<std::shared_ptr<Tensor<float>>> datas;
    RuntimeDataType type = RuntimeDataType::kTypeUnknown; /// 操作数的类型，一般是float
};

}

#endif