#include "data/tensor.hpp"
#include <glog/logging.h>
#include <gtest/gtest.h>

TEST(test_tensor, create_cube) {
    using namespace mortis;
    int32_t size = 27;

    std::vector<float> datas;
    for (int i = 0; i < size; ++i) {
        datas.push_back(float(i));
    }
    arma::Cube<float> cube(3, 3, 3);
    memcpy(cube.memptr(), datas.data(), size * sizeof(float));
    LOG(INFO) << cube;
}

// 创建一维张量
TEST(test_tensor, create_1dtensor) {
    using namespace mortis;
    Tensor<float> f1(1, 1, 4);
    Tensor<float> f2(4);
    ASSERT_EQ(f1.raw_shapes().size(), 1);
    ASSERT_EQ(f2.raw_shapes().size(), 1);
}

// 创建三维张量
TEST(test_tensor, create_3dtensor) {
    using namespace mortis;
    Tensor<float> f1(2, 3, 4);
    ASSERT_EQ(f1.raw_shapes().size(), 3);
    ASSERT_EQ(f1.size(), 24);
}

// 获取张量某个位置的元素
TEST(test_tensor_values, tensor_values1) {
    using namespace mortis;
    Tensor<float> f1(2, 3, 4);
    f1.Rand();
    f1.Show();
    LOG(INFO) << "Data in the (1, 1, 1): " << f1.at(1, 1, 1);
}

TEST(test_homework, homework1_flatten1) {
  using namespace mortis;
  Tensor<float> f1(2, 3, 4);
  f1.Flatten(true);
  ASSERT_EQ(f1.raw_shapes().size(), 1);
  ASSERT_EQ(f1.raw_shapes().at(0), 24);
}

TEST(test_homework, homework1_flatten2) {
  using namespace mortis;
  Tensor<float> f1(12, 24);
  f1.Flatten(true);
  ASSERT_EQ(f1.raw_shapes().size(), 1);
  ASSERT_EQ(f1.raw_shapes().at(0), 24 * 12);
}

TEST(test_homework, homework2_padding1) {
  using namespace mortis;
  Tensor<float> tensor(3, 4, 5);
  ASSERT_EQ(tensor.channels(), 3);
  ASSERT_EQ(tensor.rows(), 4);
  ASSERT_EQ(tensor.cols(), 5);

  tensor.Fill(1.f);
  tensor.Padding({1, 2, 3, 4}, 0);
  ASSERT_EQ(tensor.rows(), 7);
  ASSERT_EQ(tensor.cols(), 12);

  int index = 0;
  for (int c = 0; c < tensor.channels(); ++c) {
    for (int r = 0; r < tensor.rows(); ++r) {
      for (int c_ = 0; c_ < tensor.cols(); ++c_) {
        if ((r >= 2 && r <= 4) && (c_ >= 3 && c_ <= 7)) {
          ASSERT_EQ(tensor.at(c, r, c_), 1.f) << c << " "
                                              << " " << r << " " << c_;
        }
        index += 1;
      }
    }
  }
}

TEST(test_homework, homework2_padding2) {
  using namespace mortis;
  ftensor tensor(3, 4, 5);
  ASSERT_EQ(tensor.channels(), 3);
  ASSERT_EQ(tensor.rows(), 4);
  ASSERT_EQ(tensor.cols(), 5);

  tensor.Fill(1.f);
  tensor.Padding({2, 2, 2, 2}, 3.14f);
  ASSERT_EQ(tensor.rows(), 8);
  ASSERT_EQ(tensor.cols(), 9);

  int index = 0;
  for (int c = 0; c < tensor.channels(); ++c) {
    for (int r = 0; r < tensor.rows(); ++r) {
      for (int c_ = 0; c_ < tensor.cols(); ++c_) {
        if (c_ <= 1 || r <= 1) {
          ASSERT_EQ(tensor.at(c, r, c_), 3.14f);
        } else if (c >= tensor.cols() - 1 || r >= tensor.rows() - 1) {
          ASSERT_EQ(tensor.at(c, r, c_), 3.14f);
        }
        if ((r >= 2 && r <= 5) && (c_ >= 2 && c_ <= 6)) {
          ASSERT_EQ(tensor.at(c, r, c_), 1.f);
        }
        index += 1;
      }
    }
  }
}