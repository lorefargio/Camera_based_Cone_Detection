#pragma once

#include "mask_decoder.hpp"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <string>
#include <vector>

namespace camera_perception {

/// Options that can change while the node is running.
struct SegmentationOptions {
    float conf_threshold = 0.6f;
    bool use_cuda_kernels = true;      ///< false: pre- and post-processing on the CPU
    bool adaptive_postprocess = true;  ///< masks on the CPU when there are few detections
    int adaptive_threshold = 15;       ///< detections from which the GPU is used
};

/// Times of the last image (ms). They do not overlap.
struct SegmentationTimes {
    double preprocess = 0.0;
    double inference = 0.0;
    double postprocess = 0.0;
    bool masks_on_gpu = false;
};

/**
 * @class Yolo26nSeg
 * @brief YOLO26n-seg with TensorRT. Every error of CUDA or TensorRT throws std::runtime_error, so that
 *        the masks of a previous image are never returned as new.
 */
class Yolo26nSeg {
public:
    explicit Yolo26nSeg(const std::string& engine_path);
    ~Yolo26nSeg();
    Yolo26nSeg(const Yolo26nSeg&) = delete;
    Yolo26nSeg& operator=(const Yolo26nSeg&) = delete;

    /// Detections and masks of a BGR image.
    std::vector<Detection> run(const cv::Mat& bgr, const SegmentationOptions& options, Masks& masks);

    const SegmentationTimes& times() const { return times_; }

private:
    struct Tensor {
        std::string name;
        nvinfer1::Dims dims{};
        bool fp16 = false;
        size_t bytes = 0;
        void* device = nullptr;
        std::vector<char> host;
        int type() const { return fp16 ? CV_16F : CV_32F; }
    };

    void loadEngine(const std::string& path);
    void describe(Tensor& tensor, const char* name);
    void allocate();
    void resizeImageBuffers(const cv::Size& size);
    void release();

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    Tensor input_, detections_, prototypes_;
    cv::Size input_size_, prototype_size_;
    void* d_prototypes_hwc_ = nullptr;
    // Allocated for the size of the image
    cv::Size image_size_;
    void* d_image_ = nullptr;
    void* d_semantic_ = nullptr;
    void* d_instance_ = nullptr;

    cudaStream_t stream_ = nullptr;
    cudaEvent_t events_[3] = {};  ///< start, end of pre-processing, end of inference
    SegmentationTimes times_;
};

} // namespace camera_perception
