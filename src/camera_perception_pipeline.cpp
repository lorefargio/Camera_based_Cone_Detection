#include "camera_perception_pipeline.hpp"
#include <iostream>

namespace camera_perception {

CameraPerceptionPipeline::CameraPerceptionPipeline() {}

CameraPerceptionPipeline::~CameraPerceptionPipeline() {
    if (d_mask_canvas_) {
        cudaFree(d_mask_canvas_);
        d_mask_canvas_ = nullptr;
    }
}

void CameraPerceptionPipeline::initialize(const CameraPipelineConfig& config) {
    yolo_ = std::make_unique<Yolo26nSeg>(
        config.engine_path, 
        config.conf_threshold, 
        config.nms_threshold, 
        config.use_cuda_kernels);
}

std::vector<DetectedCone> CameraPerceptionPipeline::run(
    const cv::Mat& frame, 
    const CameraPipelineConfig& config,
    std::vector<uint8_t>& mask_data_out) {

    if (frame.empty() || !yolo_) return std::vector<DetectedCone>();

    // 1. Manage device memory buffer dynamically (only needed if GPU execution is possible)
    if (config.use_cuda_kernels) {
        size_t required_size = frame.total();
        if (d_mask_canvas_ == nullptr || canvas_size_ != required_size) {
            if (d_mask_canvas_) {
                cudaFree(d_mask_canvas_);
            }
            canvas_size_ = required_size;
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&d_mask_canvas_), canvas_size_);
            if (err != cudaSuccess) {
                std::cerr << "CUDA error allocating mask canvas: " << cudaGetErrorString(err) << std::endl;
                return std::vector<DetectedCone>();
            }
        }
    }

    // 2. Perform inference & segmentation (automatically choosing CPU/GPU post-process)
    return yolo_->detect_and_segment(frame, d_mask_canvas_, mask_data_out, config);
}

} // namespace camera_perception
