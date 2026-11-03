CXX := g++
CPPFLAGS := -I. -DGLOG_USE_GLOG_EXPORT
CXXFLAGS := -std=c++17 -Wall -Wextra
LDLIBS := -lgtest_main -lgtest -lglog -larmadillo -pthread

TARGET := build/test_create_tensor

.PHONY: test clean test-ir

test-ir:
	cmake -S . -B build/cmake
	cmake --build build/cmake -j
	ctest --test-dir build/cmake --output-on-failure

$(TARGET): test/test_create_tensor.cpp source/tensor.cpp data/tensor.hpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) test/test_create_tensor.cpp source/tensor.cpp -o $@ $(LDLIBS)

test: $(TARGET)
	./$(TARGET) $(ARGS)

clean:
	rm -f $(TARGET)
