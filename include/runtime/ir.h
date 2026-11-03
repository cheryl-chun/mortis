#pragma once
#include "runtime/operator.hpp"
namespace pnnx {
// Graph owns all operators and operands. Connections are non-owning pointers.
class Graph {
public:
    Graph() = default;
    ~Graph();
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    int load(const std::string& parampath, const std::string& binpath);
    Operator* new_operator(const std::string& type, const std::string& name);
    Operand* new_operand(const std::string& name);
    Operand* get_operand(const std::string& name);
    const Operand* get_operand(const std::string& name) const;
    void clear() noexcept;
    std::vector<Operator*> ops;
    std::vector<Operand*> operands;
};
} // namespace pnnx
