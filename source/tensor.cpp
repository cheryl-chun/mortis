#include "data/tensor.hpp"
#include <glog/logging.h>
#include <memory>
#include <numeric>

namespace mortis {
Tensor<float>::Tensor(uint32_t size) {
  data_ = arma::fcube(1, size, 1);
  this->raw_shapes_ = std::vector<uint32_t>{size};
}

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

uint32_t Tensor<float>::rows() const {
  CHECK(!this->data_.empty());
  return this->data_.n_rows;
}

uint32_t Tensor<float>::cols() const {
  CHECK(!this->data_.empty());
  return this->data_.n_cols;
}

uint32_t Tensor<float>::channels() const {
  CHECK(!this->data_.empty());
  return this->data_.n_slices;
}

uint32_t Tensor<float>::size() const {
  CHECK(!this->data_.empty());
  return this->data_.size();
}

// 把一维数组中的数据填入已有张量，张量的形状不变
void Tensor<float>::Fill(const std::vector<float>& values, bool row_major) {
  if (row_major) {
    const uint32_t rows = this->rows();
    const uint32_t cols = this->cols();
    // 每个通道的元素数量
    const uint32_t planes = rows * cols;
    const uint32_t channels = this->data_.n_slices;

    for (uint32_t i = 0; i < channels; ++i) {
      // 取得当前通道
      auto& channel_data = this->data_.slice(i);
      // 找到第 i 个通道的数据起始地址。
      // 从该地址复制数据，构造一个 cols × rows 的临时矩阵。
      const arma::fmat& channel_data_t = arma::fmat(values.data() + i * planes, this->cols(), this->rows());
      channel_data = channel_data_t.t();
    }
  }
}


void Tensor<float>::Fill(float value) {
  CHECK(!this->data_.empty());
  this->data_.fill(value);
}

void Tensor<float>::Reshape(const std::vector<uint32_t>& shapes, bool row_major) {
  CHECK(!this->data_.empty());
  CHECK(!shapes.empty());
  // 获取原始元素数量
  const uint32_t origin_size = this->size();
  // 计算新形状的元素数量
  // std::accumulate 是 C++ 标准库提供的累积计算函数
  const uint32_t current_size = std::accumulate(shapes.begin(), shapes.end(), 1, std::multiplies<>());
  CHECK(shapes.size() <= 3);
  CHECK(current_size == origin_size);

  std::vector<float> values;
  if (row_major) {
    values = this->values(true);
  }
  // 修改 Tensor 形状
  if (shapes.size() == 3) {
    this->data_.reshape(shapes.at(1), shapes.at(2), shapes.at(0));
    this->raw_shapes_ = {
      shapes.at(0),
      shapes.at(1),
      shapes.at(2)
    };
  }

  if (row_major) {
    this->Fill(values, true);
  }
}

const std::vector<uint32_t>& Tensor<float>::raw_shapes() const {
  CHECK(!this->raw_shapes_.empty());
  CHECK_LE(this->raw_shapes_.size(), 3);
  CHECK_GE(this->raw_shapes_.size(), 1);
  return this->raw_shapes_;
}

// 把张量中的所有元素复制到一维 std::vector<float> 中返回
std::vector<float> Tensor<float>::values(bool row_major) {
  CHECK_EQ(this->data_.empty(), false);
  std::vector<float> values(this->data_.size());

  if (!row_major) {
    std::copy(this->data_.mem, this->data_.mem + this->data_.size(),
              values.begin());
  } else {
    uint32_t index = 0;
    for (uint32_t c = 0; c < this->data_.n_slices; ++c) {
      // 取出当前通道并转置
      const arma::fmat& channel = this->data_.slice(c).t();
      // 按转置矩阵的列主序复制数据
      std::copy(channel.begin(), channel.end(), values.begin() + index);
      index += channel.size();
    }
    CHECK_EQ(index, values.size());
  }
  return values;
}

void Tensor<float>::Show() {
  for (uint32_t i = 0; i < this->channels(); ++i) {
    LOG(INFO) << "Channel: " << i;
    LOG(INFO) << "\n" << this->data_.slice(i);
  }
}

void Tensor<float>::Rand() {
  CHECK(!this->data_.empty());
  this->data_.randn();
}

float Tensor<float>::at(uint32_t channel, uint32_t row, uint32_t col) const {
  CHECK_LT(row, this->rows());
  CHECK_LT(col, this->cols());
  CHECK_LT(channel, this->channels());
  return this->data_.at(row, col, channel);
}

float& Tensor<float>::at(uint32_t channel, uint32_t row, uint32_t col) {
  CHECK_LT(row, this->rows());
  CHECK_LT(col, this->cols());
  CHECK_LT(channel, this->channels());
  return this->data_.at(row, col, channel);
}

void Tensor<float>::Flatten(bool row_major) {
  CHECK(!this->data_.empty());
  const uint32_t total_size = this->size();

  std::vector<float> values = this->values(row_major);

  this->data_.reshape(1, total_size, 1);
  this->raw_shapes_ = {total_size};

  if (row_major) {
    this->Fill(values, true);
  }
}

void Tensor<float>::Padding(const std::vector<uint32_t>& pads,
                            float padding_value) {
  CHECK(!this->data_.empty());
  CHECK_EQ(pads.size(), 4);
  // 四周填充的维度
  uint32_t pad_rows1 = pads.at(0);  // up
  uint32_t pad_rows2 = pads.at(1);  // bottom
  uint32_t pad_cols1 = pads.at(2);  // left
  uint32_t pad_cols2 = pads.at(3);  // right

  // 请补充代码

  // 原始 tensor 的维度
  const uint32_t channels = this->channels();
  const uint32_t rows = this->rows();
  const uint32_t cols = this->cols();

  const uint32_t new_rows = rows + pad_rows1 + pad_rows2;
  const uint32_t new_cols = cols + pad_cols1 + pad_cols2;

  arma::fcube padded_data(new_rows, new_cols, channels);
  padded_data.fill(padding_value);

  // 将原始 tensor 数据复制到新 Tensor 的中央区域
  padded_data.subcube(
    pad_rows1, pad_cols1, 0,
    pad_rows1 + rows - 1,
    pad_cols1 + cols - 1,
    channels - 1
  ) = this->data_;

  this->data_ = std::move(padded_data);

  // 更新形状
  if (this->raw_shapes_.size() == 3) {
    this->raw_shapes_ = {channels, new_rows, new_cols};
  } else {
    this->raw_shapes_ = {new_rows, new_cols};
  }
}

}