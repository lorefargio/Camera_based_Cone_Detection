#include "yolo26_tensorrt.hpp"

#include "cuda_kernels.hpp"

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace camera_perception {

namespace {

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << msg << std::endl;
    }
} g_logger;

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

double msSince(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

Yolo26nSeg::Yolo26nSeg(const std::string& engine_path) {
    try {
        loadEngine(engine_path);
        allocate();
    } catch (...) {
        release();  // the destructor does not run
        throw;
    }
}

Yolo26nSeg::~Yolo26nSeg() { release(); }

void Yolo26nSeg::release() {
    if (stream_) cudaStreamSynchronize(stream_);
    for (void* buffer : {input_.device, detections_.device, prototypes_.device, d_prototypes_hwc_, d_image_, d_semantic_, d_instance_}) cudaFree(buffer);
    for (cudaEvent_t event : events_) if (event) cudaEventDestroy(event);
    if (stream_) cudaStreamDestroy(stream_);
}

void Yolo26nSeg::describe(Tensor& tensor, const char* name) {
    if (!tensor.name.empty()) throw std::runtime_error(std::string("The engine has two tensors with the role of ") + name);
    tensor.name = name;
    tensor.dims = engine_->getTensorShape(name);
    const nvinfer1::DataType type = engine_->getTensorDataType(name);
    if (type != nvinfer1::DataType::kHALF && type != nvinfer1::DataType::kFLOAT) {
        throw std::runtime_error(std::string("Tensor ") + name + " is neither FP16 nor FP32");
    }
    tensor.fp16 = type == nvinfer1::DataType::kHALF;
    tensor.bytes = tensor.fp16 ? 2 : 4;
    for (int i = 0; i < tensor.dims.nbDims; ++i) {
        if (tensor.dims.d[i] <= 0) throw std::runtime_error(std::string("Tensor ") + name + " has a dynamic shape: export the model with a fixed size");
        tensor.bytes *= static_cast<size_t>(tensor.dims.d[i]);
    }
    tensor.host.resize(tensor.bytes);
}

void Yolo26nSeg::loadEngine(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    const std::vector<char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (data.empty()) throw std::runtime_error("Cannot read the engine file: " + path);

    runtime_.reset(nvinfer1::createInferRuntime(g_logger));
    if (runtime_) engine_.reset(runtime_->deserializeCudaEngine(data.data(), data.size()));
    if (!engine_) throw std::runtime_error("Invalid engine: it must be built on this GPU with this version of TensorRT: " + path);
    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("Cannot create the TensorRT context");

    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        const nvinfer1::Dims dims = engine_->getTensorShape(name);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) describe(input_, name);
        else if (dims.nbDims == 3) describe(detections_, name);
        else if (dims.nbDims == 4) describe(prototypes_, name);
    }
    const bool valid = input_.dims.nbDims == 4 && input_.dims.d[0] == 1 && input_.dims.d[1] == 3 &&
                       detections_.dims.nbDims == 3 && detections_.dims.d[0] == 1 && detections_.dims.d[2] == kDetectionSize &&
                       prototypes_.dims.nbDims == 4 && prototypes_.dims.d[0] == 1 && prototypes_.dims.d[1] == kMaskCoefficients;
    if (!valid) throw std::runtime_error("Unexpected engine: 1x3xHxW -> 1xNx38, 1x32xHxW required (YOLO26-seg exported end-to-end)");
    input_size_ = cv::Size(static_cast<int>(input_.dims.d[3]), static_cast<int>(input_.dims.d[2]));
    prototype_size_ = cv::Size(static_cast<int>(prototypes_.dims.d[3]), static_cast<int>(prototypes_.dims.d[2]));
}

void Yolo26nSeg::allocate() {
    check(cudaStreamCreate(&stream_), "Stream");
    for (cudaEvent_t& event : events_) check(cudaEventCreate(&event), "Event");
    for (Tensor* tensor : {&input_, &detections_, &prototypes_}) {
        check(cudaMalloc(&tensor->device, tensor->bytes), "GPU memory");
        if (!context_->setTensorAddress(tensor->name.c_str(), tensor->device)) throw std::runtime_error("Cannot bind tensor " + tensor->name);
    }
    check(cudaMalloc(&d_prototypes_hwc_, prototypes_.bytes), "GPU memory");
}

void Yolo26nSeg::resizeImageBuffers(const cv::Size& size) {
    if (size == image_size_) return;
    image_size_ = cv::Size();
    for (void** buffer : {&d_image_, &d_semantic_, &d_instance_}) {
        check(cudaFree(*buffer), "GPU memory");
        *buffer = nullptr;
    }
    const size_t pixels = static_cast<size_t>(size.area());
    check(cudaMalloc(&d_image_, pixels * 3), "GPU memory");
    check(cudaMalloc(&d_semantic_, pixels), "GPU memory");
    check(cudaMalloc(&d_instance_, pixels), "GPU memory");
    image_size_ = size;
}

std::vector<Detection> Yolo26nSeg::run(const cv::Mat& bgr, const SegmentationOptions& options, Masks& masks) {
    CV_Assert(!bgr.empty() && bgr.type() == CV_8UC3);
    const cv::Mat image = bgr.isContinuous() ? bgr : bgr.clone();
    SegmentationTimes times;

    // 1. Pre-processing
    check(cudaEventRecord(events_[0], stream_), "Event");
    if (options.use_cuda_kernels) {
        resizeImageBuffers(image.size());
        check(cudaMemcpyAsync(d_image_, image.data, image.total() * image.elemSize(), cudaMemcpyHostToDevice, stream_), "Image upload");
        launch_preprocess(static_cast<const uint8_t*>(d_image_), input_.device, image.cols, image.rows, input_size_.width, input_size_.height,
                          image.channels(), input_.fp16, stream_);
        check(cudaGetLastError(), "Pre-processing kernel");
    } else {
        const auto start = std::chrono::steady_clock::now();
        const cv::Mat blob = networkInput(image, input_size_, input_.type());
        std::memcpy(input_.host.data(), blob.data, input_.bytes);
        times.preprocess = msSince(start);
        check(cudaMemcpyAsync(input_.device, input_.host.data(), input_.bytes, cudaMemcpyHostToDevice, stream_), "Input upload");
    }
    check(cudaEventRecord(events_[1], stream_), "Event");

    // 2. Inference
    if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT inference failed");
    check(cudaEventRecord(events_[2], stream_), "Event");
    check(cudaMemcpyAsync(detections_.host.data(), detections_.device, detections_.bytes, cudaMemcpyDeviceToHost, stream_), "Detection download");
    check(cudaStreamSynchronize(stream_), "Inference");

    float preprocess_ms = 0.0f, inference_ms = 0.0f;
    check(cudaEventElapsedTime(&preprocess_ms, events_[0], events_[1]), "Event");
    check(cudaEventElapsedTime(&inference_ms, events_[1], events_[2]), "Event");
    times.preprocess += preprocess_ms;
    times.inference = inference_ms;

    // 3. Masks. The host clock includes everything up to the masks being in host memory.
    const auto start = std::chrono::steady_clock::now();
    const cv::Mat raw(static_cast<int>(detections_.dims.d[1]), kDetectionSize, detections_.type(), detections_.host.data());
    const std::vector<Detection> detections = decodeDetections(raw, options.conf_threshold, image.size(), input_size_);
    times.masks_on_gpu = options.use_cuda_kernels &&
                         (!options.adaptive_postprocess || detections.size() >= static_cast<size_t>(std::max(0, options.adaptive_threshold)));
    if (times.masks_on_gpu) {
        launch_reformat_prototypes(prototypes_.device, d_prototypes_hwc_, prototype_size_.width, prototype_size_.height, kMaskCoefficients, prototypes_.fp16, stream_);
        launch_postprocess_mask(detections_.device, d_prototypes_hwc_, static_cast<uint8_t*>(d_semantic_), static_cast<uint8_t*>(d_instance_),
                                image.cols, image.rows, input_size_.width, input_size_.height, prototype_size_.width, prototype_size_.height,
                                raw.rows, options.conf_threshold, detections_.fp16, prototypes_.fp16, stream_);
        check(cudaGetLastError(), "Mask kernel");
        Masks out{cv::Mat(image.size(), CV_8U), cv::Mat(image.size(), CV_8U)};
        check(cudaMemcpyAsync(out.semantic.data, d_semantic_, image.total(), cudaMemcpyDeviceToHost, stream_), "Mask download");
        check(cudaMemcpyAsync(out.instance.data, d_instance_, image.total(), cudaMemcpyDeviceToHost, stream_), "Mask download");
        check(cudaStreamSynchronize(stream_), "Mask kernel");
        masks = out;
    } else if (detections.empty()) {
        masks = Masks{cv::Mat::zeros(image.size(), CV_8U), cv::Mat::zeros(image.size(), CV_8U)};
    } else {
        check(cudaMemcpyAsync(prototypes_.host.data(), prototypes_.device, prototypes_.bytes, cudaMemcpyDeviceToHost, stream_), "Prototype download");
        check(cudaStreamSynchronize(stream_), "Prototype download");
        const cv::Mat prototypes(kMaskCoefficients, prototype_size_.area(), prototypes_.type(), prototypes_.host.data());
        masks = composeMasks(detections, prototypes, prototype_size_, image.size());
    }
    times.postprocess = msSince(start);
    times_ = times;
    return detections;
}

} // namespace camera_perception
