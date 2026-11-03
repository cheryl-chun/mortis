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
