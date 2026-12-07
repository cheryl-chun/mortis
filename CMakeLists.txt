cmake_minimum_required(VERSION 3.16)
project(mortis LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_library(mortis_ir
    source/ir.cpp
    source/runtime/parameter.cpp
    source/runtime/attribute.cpp
    source/runtime/operand.cpp
    source/runtime/operator.cpp
    source/runtime/store_zip.cpp)
target_include_directories(mortis_ir PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mortis_ir PRIVATE -Wall -Wextra -Wpedantic)
find_package(Armadillo REQUIRED)
find_package(glog REQUIRED)
add_library(mortis_tensor source/tensor.cpp)
target_include_directories(mortis_tensor PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR} ${ARMADILLO_INCLUDE_DIRS})
target_link_libraries(mortis_tensor PUBLIC glog::glog ${ARMADILLO_LIBRARIES})
add_library(mortis_runtime source/runtime/runtime_ir.cpp
    source/layer/details/sigmoid.cpp
    source/layer/details/relu.cpp
    source/layer/details/convolution.cpp
    source/layer/details/maxpooling.cpp
    source/layer/abstract/layer_factory.cpp
    source/layer/abstract/layer.cpp
    source/layer/abstract/param_layer.cpp)
target_link_libraries(mortis_runtime PUBLIC mortis_ir mortis_tensor)
add_library(mortis INTERFACE)
target_link_libraries(mortis INTERFACE mortis_runtime)
include(CTest)
if(BUILD_TESTING)
    find_package(GTest REQUIRED)
    add_executable(test_ir test/test_ir.cpp)
    target_link_libraries(test_ir PRIVATE mortis_ir GTest::gtest_main)
    target_compile_definitions(test_ir PRIVATE MORTIS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME ir COMMAND test_ir)
endif()

if(BUILD_TESTING)
    add_executable(test_runtime test/test_runtime.cpp)
    target_link_libraries(test_runtime PRIVATE mortis GTest::gtest_main)
    add_test(NAME runtime COMMAND test_runtime)
endif()
