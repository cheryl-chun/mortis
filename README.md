# 环境准备

## 文件目录

源码保存在 `include/`、`source/`、`data/`、`models/` 和 `test/`，
说明文档与 SVG 保存在 `README.md` 和 `docs/`。
本地模型、转换产物、下载的 PNNX 工具和压缩包统一存放到 `artifacts/`，由 Git 忽略。
构建目录 `build/`、虚拟环境 `.venv/` 和 Python 缓存也不提交。

重新生成示例模型（在项目根目录执行）：

```shell
.venv/bin/python models/fc.py
cd artifacts
./pnnx model.pt inputshape=[1,224]
# 也可使用已安装的 Python 包：../.venv/bin/pnnx model.pt inputshape=[1,224]
cd ..
```

`models/fc.py` 会自动创建 `artifacts/` 并导出模型。
PNNX 在当前工作目录生成转换产物，因此转换时进入 `artifacts/`。
本地模型文件不存在时，依赖它们的图加载测试会跳过，其余 IR 测试正常运行。


## C++ 项目构建与 IR

使用 C++17 和 CMake 构建：

```shell
cmake -S . -B build/cmake
cmake --build build/cmake -j
ctest --test-dir build/cmake --output-on-failure
# 或者 make test-ir
```

IR 类型统一在 `pnnx` 命名空间，公共入口为 `runtime/ir.h`。
四个类型分别放在 `include/runtime/parameter.hpp`、
`attribute.hpp`、`operator.hpp`、`operand.hpp`；
实现位于 `source/runtime/`，图加载位于 `source/ir.cpp`。

- Parameter：节点配置值，支持标量、字符串和列表解析、比较。
- Attribute：节点权重的类型、形状和字节数据，支持沿第一维拼接。
- Operator：计算节点，包含输入、输出、配置参数和权重属性。
- Operand：图中传递的张量，记录形状、生产者和消费者。

`Graph` 负责释放节点和操作数；连接指针仅用于引用，不可单独删除。
`Graph::load` 读取 PNNX param/bin，支持普通 stored ZIP 与 ZIP64 权重。
IR 模块不依赖 LibTorch，CMake 目标为 `mortis_ir`；
现有张量实现为 `mortis_tensor`，综合目标为 `mortis`。
原有 `make test` 保留用于张量测试。

OS: ubuntu-22.04

``` shell
sudo apt install gcc
sudo apt install g++
sudo apt install libopenblas-dev
```

安装 [Aramdillo](https://arma.sourceforge.net/download.html)

``` shell
tar -xf armadillo-15.6.0.tar.xx
cd armadillo-15.6.0/
mkdir build
cmake -DCMAKE_BUILD_TYPE=Release..
sudo make install
```

[测试代码](./test/demo.cpp)，编译运行：
``` shell
g++ demo.cpp -I/path/to/include -L/path/to/lib -larmadillo -o run
./run
```

安装 Google Test 库：
``` shell
git clone https://github.com/google/googletest.git
cd googletest
cmake -DCMAKE_BUILD_TYPE=Realease..
make -j8
sudo make install
```

安装 Google Logging
``` shell
git clone https://github.com/google/glog
cmake -DCMAKE_BUILD_TYPE=Release -DWITH_GFLAGS=OFF -DWITH_GTEST=OFF..
make -j8
sudo make install
```

# 张量
利用 Armadillo 库当中的 Cube 来实现一个 Tensor。Cube 是列主序的，为了适配大多数的深度学习框架，实现一个行主序的 Tensor。

[张量的定义](./data/tensor.hpp)，[张量的实现](./source/tensor.cpp)

创建一维张量：
``` cpp
Tensor<float>::Tensor(uint32_t size) {
  data_ = arma::fcube(1, size, 1);
  this->raw_shapes_ = std::vector<uint32_t>{size};
}
```

Cube 实例化的三个参数是行数、列数、通道数。当前数据类型 float，数据量是 $1 \times 1 \times 256$，那么所需的内存大小是 $256 \times 4 = 1024$ 字节

创建多维：
``` cpp
Tensor<float>::Tensor(uint32_t rows, uint32_t cols) {
  data_ = arma::fcube(rows, cols, 1);
  this->raw_shapes_ = std::vector<uint32_t>{rows, cols};
}

Tensor<float>::Tensor(uint32_t channels, uint32_t rows, uint32_t cols) {
  data_ = arma::fcube(rows, cols, channels);
  if (channels == 1 && rows == 1) {
    this->raw_shapes_ = std::vector<uint32_t>{cols};
  } else if (channels == 1) {
    this->raw_shapes_ = std::vector<uint32_t>{rows, cols};
  } else {
    this->raw_shapes_ = std::vector<uint32_t>{channels, rows, cols};
  }
}
```

## 张量填充
Armadillo 默认以列主序的方式存储数据，为了确保数据按行主序填充到 Cube 中，需要先对二维矩阵进行转置

``` cpp
void Tensor<float>::Fill(const std::vector<float>& values, bool row_major) {
  if (row_major) {
    const uint32_t rows = this->rows();
    const uint32_t cols = this->cols();
    const uint32_t planes = rows * cols;
    const uint32_t channels = this->data_.n_slices;

    for (uint32_t i = 0; i < channels; ++i) {
      auto& channel_data = this->data_.slice(i);
      const arma::fmat& channel_data_t = arma::fmat(values.data() + i * planes, this->cols(), this->rows());
      channel_data = channel_data_t.t();
    }
  }
}
```

## 改变形状
张量改变形状不会影响其内存分布，只是变了数据的访问形式

`std::accumulate` 有四个参数：

``` cpp
std::accumulate(
    begin,       // 起始迭代器
    end,         // 结束迭代器
    initial,     // 初始值
    operation    // 累积操作
);
```

`std::multiplies<>()` 是标准库提供的函数对象（Function Object，封装了运算操作的可调用对象），用来执行乘法。

# 计算图
使用训练框架训练模型时，导出的训练结果通常包括一个模型结构定义文件和一个模型权重文件，两个文件主要包括以下信息：
1. 计算节点
2. 边
3. 张量
4. 权重

示例模型代码：
``` py
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(224, 384)
    
    def forward(self, inputs):
        outputs = self.fc(inputs)
        return outputs

model = Model()
x = torch.randn(1, 224)
mod = torch.jit.trace(model, x)
mod.save("model.pt")
```

model.pnnx.param 文件详解：
```
# 固定魔数
7767517
# 计算节点和操作数的数量
3 2
// 整个计算图的输入计算节点
pnnx.Input               pnnx_input_0             0 1 0 #0=(1,224)f32
// 该计算节点的类型
nn.Linear                fc                       1 1 0 1 bias=True in_features=224 out_features=384 @bias=(384)f32 @weight=(384,224)f32 #0=(1,224)f32 #1=(1,384)f32
pnnx.Output              pnnx_output_0            1 0 1 #1=(1,384)f32
```

## 计算节点和操作数

计算图中，Operator 表示执行什么操作，Operand 表示节点之间传递的张量。上面的模型有 3 个计算节点和 2 个操作数：

```text
pnnx_input_0 -- 操作数 0 --> fc -- 操作数 1 --> pnnx_output_0
                (1,224)             (1,384)
```

每行前半部分的格式是：

```text
节点类型  节点名称  输入数量  输出数量  输入操作数名称...  输出操作数名称...
nn.Linear fc       1         1         0                   1
```

因此，`fc` 是计算节点的名称，`0` 和 `1` 是操作数的名称。`pnnx.Input` 和 `pnnx.Output` 也是节点，用来标记计算图的入口和出口。

后面的字段分为三类：

```text
in_features=224           节点配置参数，存放到 Operator::params
@weight=(384,224)f32      权重属性的形状和类型，存放到 Operator::attrs
#0=(1,224)f32            名称为 0 的操作数的形状和类型
```

下面以这个全连接层为例，说明几个类的作用。

## Parameter 配置参数

[Parameter 的定义](./include/runtime/parameter.hpp)，[Parameter 的实现](./source/runtime/parameter.cpp)

Parameter 用来保存计算节点的配置，例如全连接层的输入特征数、输出特征数，以及是否使用偏置：

```text
bias=True in_features=224 out_features=384
```

这里的 `bias=True` 表示启用偏置，偏置的具体数值保存在 Attribute 中。

Parameter 可以表示不同类型的数据，使用 `type` 判断当前应该读取哪个成员：

| type | 类型 | 保存数据的成员 |
| --- | --- | --- |
| 0 | 空值 | 无 |
| 1 | 布尔值 | b |
| 2 | 整数 | i |
| 3 | 浮点数 | f |
| 4 | 字符串 | s |
| 5 | 整数数组 | ai |
| 6 | 浮点数组 | af |
| 7 | 字符串数组 | as |

从模型文件读出的参数首先是字符串，需要用 `parse_from_string` 转成对应类型：

```cpp
pnnx::Parameter features = pnnx::Parameter::parse_from_string("224");
// features.type == 2，features.i == 224

pnnx::Parameter bias = pnnx::Parameter::parse_from_string("True");
// bias.type == 1，bias.b == true
```

Operator 通过 `std::map<std::string, Parameter> params` 保存参数，参数名称作为 key，例如 `op->params.at("in_features").i`。

## Attribute 权重属性

[Attribute 的定义](./include/runtime/attribute.hpp)，[Attribute 的实现](./source/runtime/attribute.cpp)

Attribute 用来保存权重张量的类型、形状以及具体数据。模型结构文件中只记录属性的形状和类型，实际权重从对应的 `.pnnx.bin` 文件中读取。

```cpp
int type;                // 数据类型，例如 1 表示 f32
std::vector<int> shape;   // 权重的形状
std::vector<char> data;   // 权重的原始字节数据
```

当前全连接层有两个属性：

```text
@weight=(384,224)f32
@bias=(384)f32
```

权重矩阵有 $384 \times 224$ 个 float，内存大小是 $384 \times 224 \times 4 = 344064$ 字节。偏置有 384 个 float，内存大小是 $384 \times 4 = 1536$ 字节。

`data` 使用 `char` 保存原始字节，并不表示权重是字符类型。解释这些字节时，需要同时知道 `type` 和 `shape`。`data.size()` 得到的是字节数。

```cpp
pnnx::Attribute weight({2, 2}, {1.f, 2.f, 3.f, 4.f});
// weight.type == 1
// weight.shape == {2, 2}
// weight.data.size() == 16
```

当前实现支持属性比较，以及通过 `a + b` 沿第一个维度拼接。拼接要求数据类型相同、维度数量相同，并且其余维度大小相同；类型或形状不匹配时返回空属性。

## Operator 计算节点

[Operator 的定义](./include/runtime/operator.hpp)

Operator 描述一个计算节点，包括节点类型、节点名称、输入输出、配置参数以及权重：

```cpp
std::string type;                         // 节点类型，例如 nn.Linear
std::string name;                         // 节点名称，例如 fc
std::vector<Operand*> inputs;             // 输入张量
std::vector<Operand*> outputs;            // 输出张量
std::vector<std::string> inputnames;       // 输入的语义名称，由 $ 字段指定
std::map<std::string, Parameter> params;  // 配置参数
std::map<std::string, Attribute> attrs;   // 权重属性
```

对于 `fc` 节点，`inputs[0]` 指向操作数 `0`，`outputs[0]` 指向操作数 `1`。`params` 保存 `in_features`、`out_features` 和 `bias`，`attrs` 保存 `weight` 和 `bias`。

Operator 目前只描述节点信息，还没有执行全连接运算。实际推理时，需要根据节点类型创建对应的计算实现。

## Operand 操作数

[Operand 的定义](./include/runtime/operand.hpp)，[Operand 的实现](./source/runtime/operand.cpp)

Operand 描述计算图中传递的张量，也用于连接计算节点：

```cpp
Operator* producer;                 // 产生该张量的节点
std::vector<Operator*> consumers;   // 使用该张量的节点
int type;                           // 张量的数据类型
std::vector<int> shape;              // 张量的形状
std::string name;                    // 操作数名称，例如 0
std::map<std::string, Parameter> params; // 附加的描述信息
```

操作数 `0` 的 producer 是 `pnnx_input_0`，consumer 是 `fc`；操作数 `1` 的 producer 是 `fc`，consumer 是 `pnnx_output_0`。

一个张量可以被多个后续节点使用，因此 consumers 是数组。例如一个节点的输出同时传给两个分支时，两个节点都会出现在消费者列表中。`remove_consumer` 用于移除其中一个消费者引用，不会删除节点。

Operand 当前保存的是张量的描述和连接关系，没有用于存放实际计算结果的缓冲区。前面实现的 `mortis::Tensor<float>` 则包含实际张量数据，两者在后续运行时中关联。

## Graph 计算图

[Graph 的定义](./include/runtime/ir.h)，[Graph 的实现](./source/ir.cpp)

Graph 管理整张图中的计算节点和操作数：

```cpp
std::vector<Operator*> ops;        // 所有计算节点
std::vector<Operand*> operands;   // 所有操作数
```

加载模型时，先读取魔数和数量，再逐行创建节点、连接输入输出，最后解析配置参数、权重和形状信息。`.pnnx.bin` 是存储权重的 ZIP 文件，当前实现按“节点名.属性名”读取，例如 `fc.weight` 和 `fc.bias`。

```cpp
#include "runtime/ir.h"

pnnx::Graph graph;
if (graph.load("artifacts/model.pnnx.param", "artifacts/model.pnnx.bin") == 0) {
    pnnx::Operator* fc = graph.ops.at(1);
    int in_features = fc->params.at("in_features").i;
    const pnnx::Attribute& weight = fc->attrs.at("weight");
    const pnnx::Operand* input = fc->inputs.at(0);
}
```

Graph 拥有这些节点和操作数，析构或调用 `clear()` 时统一释放。Operator 和 Operand 之间的指针只记录连接关系，不能通过这些连接指针重复删除对象。Graph 已禁止复制，避免多个图释放同一批对象。

## 结合 param 文件加载计算图

[实际模型结构文件](./artifacts/model.pnnx.param)，[模型权重文件](./artifacts/model.pnnx.bin)

下面沿用前面的全连接模型，将 param 文件中的字段和 C++ 对象对应起来。图中的矩形表示计算节点，绿色圆框表示操作数：

![PNNX 全连接模型与 C++ 类的对应关系](./docs/images/pnnx-fc-graph.svg)

### 文件头

```text
7767517
3 2
```

第一行是 PNNX 格式的魔数，用于检查文件格式。第二行的第一个数字是 Operator 的数量，第二个数字是 Operand 的数量。因此读取后应该得到：

```cpp
graph.ops.size() == 3;
graph.operands.size() == 2;
```

节点和操作数分别计数。虽然 fc 有输入和输出，入口、出口节点也引用这些张量，但相同名称引用的是同一个 Operand，不会重复创建。

前面“文件详解”中的中文注释仅用于笔记说明，实际文件没有这些注释。当前加载器按固定行读取，不支持直接将带注释的示例作为模型文件加载。

### 输入节点

```text
pnnx.Input  pnnx_input_0  0 1 0  #0=(1,224)f32
```

逐段拆开：

| 字段 | 含义 | 加载到的对象 |
| --- | --- | --- |
| pnnx.Input | 节点类型 | op->type |
| pnnx_input_0 | 节点名称 | op->name |
| 第一个 0 | 输入数量为 0 | op->inputs 为空 |
| 1 | 输出数量为 1 | op->outputs 中有一个元素 |
| 最后一个 0 | 输出操作数的名称是字符串 "0" | operand->name |
| #0=(1,224)f32 | 操作数 "0" 的形状和类型 | operand->shape、operand->type |

加载这一行时，先创建 Operator，再创建它的输出 Operand：

```cpp
pnnx::Operator* input = graph.new_operator("pnnx.Input", "pnnx_input_0");
pnnx::Operand* value0 = graph.new_operand("0");

input->outputs.push_back(value0);
value0->producer = input;
value0->shape = {1, 224};
value0->type = 1;  // Operand 的 type=1 表示 f32
```

这里的 `pnnx.Input` 表示图的输入位置，没有执行全连接计算。`(1,224)` 表示一个样本具有 224 个特征，`f32` 表示每个元素为 32 位浮点数。

### 全连接节点

为方便阅读，把实际文件中一整行的字段分组展示，文件内仍然是一行：

```text
nn.Linear fc 1 1 0 1
bias=True in_features=224 out_features=384
@bias=(384)f32 @weight=(384,224)f32
#0=(1,224)f32 #1=(1,384)f32
```

先看前半部分：

```text
nn.Linear  fc  1 1  0 1
类型       名称 输入数/输出数 输入名/输出名
```

创建类型为 `nn.Linear`、名称为 `fc` 的 Operator。输入名 `0` 用于查找上一行已经创建的 Operand，输出名 `1` 用于创建新的 Operand：

```cpp
pnnx::Operator* fc = graph.new_operator("nn.Linear", "fc");

pnnx::Operand* value0 = graph.get_operand("0");
fc->inputs.push_back(value0);
value0->consumers.push_back(fc);

pnnx::Operand* value1 = graph.new_operand("1");
fc->outputs.push_back(value1);
value1->producer = fc;
```

`fc->inputs[0]` 与输入节点的 `outputs[0]` 指向同一个对象。两个节点通过共享 Operand 建立连接，不需要为这条连接额外复制一个张量。

再看配置参数：

```cpp
fc->params["bias"] = pnnx::Parameter(true);
fc->params["in_features"] = pnnx::Parameter(224);
fc->params["out_features"] = pnnx::Parameter(384);
```

Parameter 决定这个全连接层的配置。这里的 `bias` 是布尔值，表示是否启用偏置；`in_features` 和 `out_features` 是整数，分别表示输入和输出的特征数量。

带 `@` 的字段描述权重：

| 文件字段 | C++ 对象 | 形状 | 原始字节数 |
| --- | --- | --- | --- |
| @weight=(384,224)f32 | fc->attrs["weight"] | {384,224} | 344064 |
| @bias=(384)f32 | fc->attrs["bias"] | {384} | 1536 |

加载器去掉 `@` 得到属性名，再按“节点名.属性名”读取 bin 文件中的条目：

```text
fc.weight → fc->attrs["weight"].data
fc.bias   → fc->attrs["bias"].data
```

因此同一个节点可以同时有 `params["bias"]` 和 `attrs["bias"]`。前者表示“是否使用偏置”，后者保存“偏置张量的数值”，两者的含义不同。

最后，带 `#` 的字段补充操作数的描述：

```cpp
value0->shape = {1, 224};
value0->type = 1;

value1->shape = {1, 384};
value1->type = 1;
```

`#0` 和 `#1` 中的数字是操作数名称。例如 `#0` 对应名称为 `"0"` 的对象，不表示“当前节点第 0 个输出”。fc 的输出名称是 `"1"`，它的第一个输出仍然通过 `fc->outputs[0]` 访问。

这个全连接层对应的计算是：

```text
Y = X × Wᵀ + b

X：输入 (1,224)
W：权重 (384,224)
b：偏置 (384)，加到输出的每一行
Y：输出 (1,384)
```

224 个输入特征经过 384 组权重，得到 384 个输出特征。这里只是在解析模型、建立对象，Graph::load 不会执行这次矩阵运算。

### 输出节点

```text
pnnx.Output  pnnx_output_0  1 0 1  #1=(1,384)f32
```

`1 0` 表示一个输入、零个输出，后面的 `1` 是输入操作数名称。加载器查找 fc 已经创建的操作数 `"1"`，再将输出节点加入其 consumers：

```cpp
pnnx::Operator* output = graph.new_operator("pnnx.Output", "pnnx_output_0");
pnnx::Operand* value1 = graph.get_operand("1");

output->inputs.push_back(value1);
value1->consumers.push_back(output);
```

这一行不会创建新的 Operand，只标记模型输出的位置。`#1` 再次描述已有操作数的形状，也不会增加操作数数量。

### 加载后的对象关系

完整加载后，Graph 中保存的对象顺序与文件一致：

```text
graph.ops[0]      → pnnx_input_0
graph.ops[1]      → fc
graph.ops[2]      → pnnx_output_0

graph.operands[0] → 名称为 "0" 的 Operand
graph.operands[1] → 名称为 "1" 的 Operand
```

| Operand | producer | consumers | shape |
| --- | --- | --- | --- |
| "0" | pnnx_input_0 | fc | {1,224} |
| "1" | fc | pnnx_output_0 | {1,384} |

上面操作数的名称恰好与数组下标相同，但名称本质上是字符串。其他模型可能使用不同名称，应该使用 `get_operand(name)` 按名称查找。

四个类分别回答了四个问题：Operator 描述执行什么操作，Operand 描述张量如何在节点之间传递，Parameter 描述操作的配置，Attribute 保存操作需要的权重。Graph 将这些对象组织成整张计算图。

# Runtime 运行时类型

PNNX IR 用于描述模型文件；`mortis` 命名空间中的 `Runtime*` 类型用于保存运行时的节点、张量、配置和权重。统一入口为：

```cpp
#include "runtime/runtime_ir.hpp"
```

这些类型目前以头文件形式实现。使用 CMake 时链接 `mortis` 目标，可获得 IR、Tensor 以及所需依赖的包含路径和链接配置。

| 类型 | 头文件（位于 include/runtime/） | 用途 |
| --- | --- | --- |
| RuntimeDataType | runtime_datatype.hpp | 张量与权重的数据类型 |
| RuntimeParameter、RuntimeParameter* | runtime_parameter.hpp | 布尔、整数、浮点、字符串及数组配置 |
| RuntimeAttribute | runtime_attribute.hpp | 权重形状、类型和原始字节 |
| RuntimeOperand | runtime_operand.hpp | 操作数名称、形状和实际 Tensor 数据 |
| RuntimeOperator | runtime_operator.hpp | 节点信息、连接、参数、权重和计算层引用 |

## RuntimeParameter 配置转换

`RuntimeParameter` 具有虚析构函数，`type` 标记配置类型；具体子类型用 `value` 保存数值。支持 Bool、Int、Float、String、IntArray、FloatArray 和 StringArray。

```cpp
pnnx::Parameter source(224);
auto parameter = mortis::RuntimeParameter::FromPnnx(source);
auto features = std::dynamic_pointer_cast<mortis::RuntimeParameterInt>(parameter);
if (features) {
    int in_features = features->value;  // 224
}
```

`FromPnnx` 复制配置值；PNNX 的空参数转换为 Unknown 类型，未支持的参数类型抛出 `std::invalid_argument`。默认构造的具体参数值初始化为零、false 或空容器。

## RuntimeAttribute 权重读取

`weight_data` 保存原始字节，`shape` 保存形状，`type` 指定字节应如何解释。可从 PNNX 属性复制这些字段，然后调用 `get<T>()`：

```cpp
pnnx::Attribute source({2, 2}, {1.f, 2.f, 3.f, 4.f});
mortis::RuntimeAttribute weight;
weight.type = mortis::RuntimeDataType::kTypeFloat32;
weight.shape.assign(source.shape.begin(), source.shape.end());
weight.weight_data = source.data;

std::vector<float> values = weight.get<float>();
// values == {1.f, 2.f, 3.f, 4.f}
```

调用方应先检查来源属性的类型，再设置对应的 RuntimeDataType；此例已知来源为 float32。

`get<T>()` 检查请求类型、非负维度以及形状元素数与字节数是否一致，通过 `memcpy` 返回独立的数据副本，不改变元素顺序。类型或尺寸不匹配抛出 `std::invalid_argument`，形状乘积溢出抛出 `std::overflow_error`。

支持读取 `float`、`double`、`int32_t`、`int64_t`、`int16_t`、`int8_t` 和 `uint8_t`。Float16 目前只有枚举定义，尚无解码实现。空形状按一个标量处理，含零维度的形状对应零个元素。

```cpp
auto values = weight.get<float>(true);
// 成功读取后清空 weight_data，保留 shape 和 type。
```

默认不会清空原始字节；读取失败也不会清空。清空后若再次读取非空权重，会因尺寸不一致而报错。

## RuntimeOperand 张量数据

`RuntimeOperand` 的主要成员：

- `name`：操作数名称。
- `shapes`：操作数的形状描述，不会自动创建 Tensor。
- `datas`：`std::vector<std::shared_ptr<Tensor<float>>>`，保存实际张量，可用于存放各个样本的数据。
- `type`：数据类型，默认为 Unknown。当前 `datas` 的 Tensor 元素类型固定为 float。

## RuntimeOperator 节点与连接

`RuntimeOperator` 用 `name` 和 `type` 标识节点，其余成员如下：

| 成员 | 含义 |
| --- | --- |
| has_forward | 是否已完成前向计算，默认 false，需执行器维护 |
| layer | 计算层引用；Layer 提供前向计算接口 |
| input_operands | 按名称查找输入操作数 |
| input_operands_seq | 保留输入的原始顺序，允许同一个操作数重复出现 |
| output_operands | 单个输出操作数 |
| output_names | 输出连接名称列表，由构图逻辑填充 |
| output_operators | 后续节点的名称到节点引用的映射 |
| params | 配置名称到 RuntimeParameter 的映射 |
| attribute | 权重名称到 RuntimeAttribute 的映射 |

执行时应按 `input_operands_seq` 读取输入；`std::map` 的遍历顺序不能代表模型的输入顺序。成员间不会自动同步，构图时需要同时维护查找表、顺序列表与连接信息。

## 构建与测试

在项目根目录执行：

```shell
cmake -S . -B build/cmake
cmake --build build/cmake -j2
ctest --test-dir build/cmake --output-on-failure
```

只运行 Runtime 测试：

```shell
ctest --test-dir build/cmake -R '^runtime$' --output-on-failure
# 或直接运行 Google Test，查看各个用例
./build/cmake/test_runtime
```

测试位于 `test/test_runtime.cpp`，覆盖参数转换、权重读取与校验、读取后清空，以及重复输入引用的保存。

当前 Runtime 提供数据结构和辅助接口，已支持从 PNNX Graph 构建运行时图和 BFS 拓扑排序，尚未实现 Tensor 自动分配或算子计算。`RuntimeOperator` 目前只提供单输出字段，多输出支持需要进一步扩展。输出节点使用 shared_ptr 保存，构建含环连接时需考虑循环引用的释放问题。

## BFS 拓扑排序

`runtime/runtime_ir.hpp` 提供 `mortis::TopologicalSort(operators)`，传入包含整张图节点的 vector，返回按依赖排列的节点 vector。以 `output_operators` 为边，使用 Kahn 算法：统计入度，将零入度节点放入 FIFO 队列，每弹出一个节点便减少后继入度，新出现的零入度节点入队。平均时间和空间复杂度为 O(V + E)。

```cpp
std::vector<std::shared_ptr<mortis::RuntimeOperator>> nodes = {input, fc, output};
auto execution_order = mortis::TopologicalSort(nodes);
```

上例的节点及 output_operators 连接需提前创建。排序不执行计算，也不修改连接或 has_forward。支持分支汇合、不连通子图和空图；同一前驱对同一后继的多个名称只计一次依赖。初始零入度节点按传入顺序入队，后继按 output_operators 的 map 顺序处理。

空指针、重复节点或指向传入图外的连接抛出 std::invalid_argument；存在环（包括自环）抛出 std::runtime_error，不返回部分结果。运行时图构建见下节；算子执行尚未实现。

## RuntimeGraph 计算图构建

接口位于 `include/runtime/runtime_ir.hpp`，实现位于 `source/runtime/runtime_ir.cpp`，CMake 目标为 `mortis_runtime`（由 `mortis` 目标传递链接）。

```cpp
#include "runtime/runtime_ir.hpp"

mortis::RuntimeGraph runtime;
runtime.Load("artifacts/model.pnnx.param", "artifacts/model.pnnx.bin");
// 已有 PNNX 图时也可以调用 runtime.Build(graph)。
for (const auto& node : runtime.execution_order()) {
    // 按依赖顺序访问节点；此处尚未执行计算。
    const auto& name = node->name;
}
```

构建分为以下步骤：

1. 创建 RuntimeOperator，复制名称、类型、配置参数与权重。
2. 为每个 PNNX Operand 创建唯一 RuntimeOperand，复制类型和形状。
3. 根据节点 outputs 确认生产者，根据 inputs 建立输入列表和后继连接。同一个操作数在上下游共享同一对象；重复输入保留在 input_operands_seq 中，但节点依赖只统计一次。
4. 用 BFS（Kahn 算法）统计入度并生成执行顺序，包含输入、输出标记节点和不连通子图。
5. 全部成功后替换图状态；失败时抛出异常并保留之前成功构建的图。

`operators()` 返回原始节点顺序，`execution_order()` 返回拓扑顺序，`operands()` 提供按名称查找操作数的映射。`output_names` 保存后继节点名称。连接根据 inputs/outputs 推导，不依赖 PNNX consumers 缓存。生产者必须属于当前图，且与 Operand::producer 一致。

复制完成后可以销毁原 PNNX Graph，运行时元数据与权重仍有效。构建不会分配 Tensor、创建 Layer 或执行推理；datas 保持为空，has_forward 为 false。

空节点、重复节点或名称、缺失生产者、非法连接、未知的已超出枚举范围的数据类型和多输出节点抛出 std::invalid_argument；加载失败或有环抛出 std::runtime_error。当前仅接受数据类型编号 0 到 8，Unknown 可作为占位类型，Float16 暂无权重解码支持。空图合法。

验证：

```shell
cmake -S . -B build/cmake
cmake --build build/cmake -j2
ctest --test-dir build/cmake --output-on-failure
./build/cmake/test_runtime --gtest_filter='RuntimeGraph.*'
```

测试覆盖参数与权重复制、共享操作数、重复输入、源图释放后的独立性、环检测、失败后保留旧图、非法输入和空图。

## 算子基类（第五章）

参考本地 `course5_layerfac` 的接口，保留原代码 MIT 许可说明，适配到 mortis 命名空间：

- `layer/abstract/layer.hpp`：Layer 基类，包括名称、两种 Forward 接口和权重/偏置访问接口。
- `layer/abstract/non_param_layer.hpp`：NonParamLayer 是 Layer 的别名，用于无权重算子。
- `layer/abstract/param_layer.hpp`：ParamLayer 管理权重和偏置 Tensor，支持初始化空间、设置 Tensor 引用和按行主序填入连续 float 数组。
- `status_code.hpp`：推理与参数解析状态码；配置类型枚举仍定义在 runtime_parameter.hpp，避免重复定义。

节点通过 shared_ptr 持有 Layer，Layer 的 runtime_operator_ 通过 weak_ptr 指回节点，避免循环引用。绑定时调用 layer->set_runtime_operator(node)。无参 Forward() 按 input_operands_seq 顺序收集各输入的 datas，然后调用当前 Layer 的虚函数 Forward(inputs, outputs)，结果保存在节点 output_operands->datas 中。调用前需要准备输入及非空输出列表。

与参考代码一致，基类不是纯虚类；未覆盖的计算或权重接口通过 LOG(FATAL) 报错。具体算子覆盖带输入输出的 Forward 即可；若需直接调用派生对象的无参重载，应添加 using Layer::Forward（通过 Layer 指针调用不需要）。ParamLayer 的连续数组设置要求先初始化参数空间，元素总数必须匹配；空参数空间允许设置空数组。

此阶段只实现算子基类与参数管理，不自动创建具体算子或注册工厂，RuntimeGraph::Build 也不会自动绑定 layer。测试覆盖虚函数分派、节点引用释放以及权重和偏置填充。

## 算子注册工具

`layer/abstract/layer_factory.hpp` 提供 `LayerRegistererWrapper` 和简写宏 `MORTIS_REGISTER_LAYER`。Wrapper 构造时调用 RegisterCreator，宏为它生成具有文件内部链接的静态对象。放在算子 `.cpp` 的命名空间作用域，每行写一次：

```cpp
MORTIS_REGISTER_LAYER("your.OperatorType", YourLayer::GetInstance);
```

类型字符串必须与 PNNX 的节点 type 一致。GetInstance 必须符合 LayerRegisterer::Creator 签名。注册只保存创建函数；每次 CreateLayer 调用创建函数生成实例，再绑定节点弱引用。重复 key 会报错，不应同时使用手动注册和宏注册同一个类型。

宏不会强制链接静态库中的编译单元。仅含静态注册对象的文件仍需被显式链接或由初始化入口引用。内置 nn.Sigmoid 目前保留注册表中的显式函数引用，避免静态库裁剪，不能再次用宏注册相同 key。自定义注册在启动阶段完成，不支持并发修改注册表。

## ReLU 算子

`ReluLayer` 定义于 `include/layer/details/relu.hpp`，实现于 `source/layer/details/relu.cpp`，逐元素计算 `y = x > 0 ? x : 0`。作为无参数 CPU 算子，创建时无需读取权重。

内置注册 key 为 `nn.ReLU`，通过注册表显式引用 GetInstance，保证静态库链接时包含实现，不要再次用宏注册相同 key：

```cpp
node->type = "nn.ReLU";
node->layer = mortis::LayerRegisterer::CreateLayer(node);
```

Forward 要求输入非空，输出列表长度与输入相同；输出位置为空时自动创建同形状 Tensor，已有输出必须形状匹配。支持批量输入和同一个 Tensor 上的原地计算；通常输出独立时不会修改输入。当前不处理跨样本交叉别名。测试覆盖注册、正负值和零、形状、批量、原地计算及非法输入。RuntimeGraph::Build 尚不自动创建 Layer。

## Conv2d 卷积算子

`ConvolutionLayer` 位于 `include/layer/details/convolution.hpp` 和 `source/layer/details/convolution.cpp`，注册 key 为 `nn.Conv2d`。沿用第六章的参数化算子接口，目前采用 CPU 直接循环实现，不使用 CUDA 或 im2col/GEMM。

输入列表中的每个 Tensor 是一个 CHW 样本。支持多输入/输出通道、矩形卷积核、分别设置高宽的 stride、对称零 padding、dilation、groups（包括 depthwise）和可选 bias。计算采用深度学习中的互相关，不翻转卷积核。

权重从 PNNX 的 `[out_channels, in_channels/groups, kernel_h, kernel_w]` 行主序数据加载，每个输出通道存为一个 Tensor。偏置形状为 `[out_channels]`。

创建函数要求 in_channels、out_channels、groups 为整数；kernel_size、padding、stride、dilation 为长度为 2 的整数数组；bias 为布尔值，padding_mode 为字符串 zeros。验证通道整除关系、参数取值及 float32 权重和偏置的类型、形状、字节数，失败返回对应解析状态。暂不支持字符串 same/valid padding、reflect/replicate/circular padding 或量化。

输出高度为 `floor((H + 2*padding_h - dilation_h*(kernel_h-1) - 1)/stride_h) + 1`，宽度同理。输出列表长度必须等于输入样本数；空输出位置自动分配，已有 Tensor 必须匹配形状。先完成所有样本计算再写入输出，避免读写别名影响计算。构图仍不会自动创建或执行 Layer。

```cpp
node->type = "nn.Conv2d";
node->layer = mortis::LayerRegisterer::CreateLayer(node);
```

测试覆盖手算卷积结果、偏置、分组/深度卷积、空洞、padding、stride、批量、注册创建及非法参数。直接循环版本用于验证正确性，后续可优化为 im2col + GEMM。

## MaxPool2d 最大池化

`MaxPoolingLayer` 实现位于 `source/layer/details/maxpooling.cpp`，接口位于 `include/layer/details/maxpooling.hpp`，内置注册 key 为 `nn.MaxPool2d`。参考第六章，采用 CPU 滑动窗口，在每个通道独立取最大值，不改变通道数，不需要权重。

支持矩形 kernel/stride、对称 padding、dilation、ceil_mode 和批量。padding 视为负无穷，保证全负输入结果正确。默认输出尺寸向下取整；ceil_mode 向上取整并排除完全从右侧 padding 开始的窗口。输出列表长度需匹配输入，空输出位置自动分配，已有输出需形状一致。

GetInstance 要求 kernel_size、stride、padding 为长度为 2 的整数数组；dilation 可省略（默认 1），ceil_mode 可省略（默认 false）。不支持 return_indices=true，多输出图仍不支持。内置注册使用显式函数引用保证静态库链接。

测试覆盖全负数与 padding、ceil_mode、dilation、多通道、批量、注册及错误输入。平均池化和自适应池化不在本次实现范围内。
