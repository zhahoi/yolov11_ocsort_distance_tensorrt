cmake_minimum_required(VERSION 3.18)

# Jetson Xavier NX GPU 架构
set(CMAKE_CUDA_ARCHITECTURES 72)

# CUDA 编译器
set(CMAKE_CUDA_COMPILER /usr/local/cuda-12.6/bin/nvcc)

project(yolov11_ocsort LANGUAGES CXX CUDA)

# -------------------- 编译标准 --------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

add_definitions(-pthread)

# -------------------- OpenCV --------------------
find_package(OpenCV REQUIRED)

# -------------------- CUDA --------------------
find_package(CUDAToolkit REQUIRED)

# -------------------- Eigen --------------------
find_package(Eigen3 REQUIRED)

# -------------------- TensorRT --------------------
include_directories(
    /usr/include/aarch64-linux-gnu
    /usr/include/aarch64-linux-gnu/NvInfer
)

link_directories(
    /usr/lib/aarch64-linux-gnu
)

# ------------------ Include 目录 ------------------
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/detector/include
    ${OpenCV_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
)

# ------------------ OCSort 跟踪器库 ------------------
add_library(ocsort_tracker STATIC
    src/Association.cpp
    src/KalmanBoxTracker.cpp
    src/KalmanFilter.cpp
    src/lapjv.cpp
    src/OCSort.cpp
    src/Utilities.cpp
    src/distance_measurement.cpp
)

target_include_directories(ocsort_tracker PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${EIGEN3_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(ocsort_tracker PUBLIC
    ${OpenCV_LIBS}
    Eigen3::Eigen
)

# ------------------ YOLOv11 检测器库 ------------------
add_library(yolov11_detector STATIC
    detector/src/yolov11.cpp
    detector/src/preprocess.cu
    detector/src/postprocess.cu
)

set_target_properties(yolov11_detector PROPERTIES
    CUDA_STANDARD 17
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(yolov11_detector PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/detector/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(yolov11_detector PUBLIC
    ${OpenCV_LIBS}
    CUDA::cudart
    nvinfer
    nvinfer_plugin
)

# ------------------ 主程序 ------------------
add_executable(${PROJECT_NAME}
    main.cpp
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ------------------ 链接库 ------------------
target_link_libraries(${PROJECT_NAME} PRIVATE
    yolov11_detector
    ocsort_tracker
    ${OpenCV_LIBS}
    CUDA::cudart
    nvinfer
    nvinfer_plugin
    Eigen3::Eigen
    pthread
)

# ------------------ OpenCV 版本宏 ------------------
if(OpenCV_VERSION VERSION_GREATER_EQUAL 4.7.0)
    target_compile_definitions(${PROJECT_NAME} PRIVATE BATCHED_NMS)
    target_compile_definitions(yolov11_detector PRIVATE BATCHED_NMS)
endif()

# ------------------ 编译优化 ------------------
target_compile_options(${PROJECT_NAME} PRIVATE
    -Wall
    -Wextra
    -O3
)

target_compile_options(yolov11_detector PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)