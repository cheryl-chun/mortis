#include "runtime/operand.hpp"
#include <algorithm>
namespace pnnx {
void Operand::remove_consumer(const Operator* consumer) {
    auto it = std::find(consumers.begin(), consumers.end(), consumer);
    if (it != consumers.end()) consumers.erase(it);
}
}
