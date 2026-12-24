cmake_minimum_required(VERSION 3.18)
project(camera_perception LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)

find_package(ament_cmake REQUIRED)
find_package(OpenCV REQUIRED)

# Decoding of the model output, without CUDA: it is built and tested on every computer
add_library(mask_decoder STATIC src/mask_decoder.cpp)
set_target_properties(mask_decoder PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mask_decoder PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(mask_decoder PUBLIC ${OpenCV_LIBRARIES})

# Node: needs CUDA and TensorRT
include(CheckLanguage)
check_language(CUDA)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h)
find_library(TENSORRT_LIBRARY nvinfer)
if(CMAKE_CUDA_COMPILER AND TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)  # Turing (T1000). For another GPU: -DCMAKE_CUDA_ARCHITECTURES=86
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(rclcpp_components REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(cv_bridge REQUIRED)
  find_package(ament_index_cpp REQUIRED)

  add_library(camera_perception_core SHARED
    src/yolo26_tensorrt.cpp
    src/zed_perception_node.cpp
    src/debug_publisher.cpp
    src/cuda_kernels.cu
  )
  target_include_directories(camera_perception_core PUBLIC include ${TENSORRT_INCLUDE_DIR})
  ament_target_dependencies(camera_perception_core PUBLIC rclcpp rclcpp_components sensor_msgs cv_bridge ament_index_cpp)
  target_link_libraries(camera_perception_core PUBLIC mask_decoder CUDA::cudart ${TENSORRT_LIBRARY})

  rclcpp_components_register_node(camera_perception_core
    PLUGIN "ZedPerceptionNode"
    EXECUTABLE perception_node
  )
  install(TARGETS camera_perception_core
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
  )
else()
  message(WARNING "CUDA or TensorRT not found: the camera node is not built. "
                  "scripts/pytorch_mask_node.py publishes the same masks without them.")
endif()

install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/models)
  install(DIRECTORY models DESTINATION share/${PROJECT_NAME})  # engines are built on the target computer, not versioned
endif()
install(PROGRAMS
  scripts/pytorch_mask_node.py
  scripts/run_benchmarks.py
  scripts/compare_performance.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_mask_decoder test/test_mask_decoder.cpp)
  target_link_libraries(test_mask_decoder mask_decoder)
endif()

ament_package()
