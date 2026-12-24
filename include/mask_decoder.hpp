#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <vector>

namespace camera_perception {

/// Values of a row of the detection output: x0, y0, x1, y1, confidence, class, mask coefficients.
constexpr int kMaskCoefficients = 32;
constexpr int kDetectionSize = 6 + kMaskCoefficients;
/// Rows used for the masks. The model sorts them by confidence. Same value in cuda_kernels.cu.
constexpr int kMaxDetections = 128;

/// A cone in the image. class_id follows the names stored in the model:
/// 0 blue, 1 knocked over, 2 large orange, 3 orange, 4 yellow.
struct Detection {
    int row = 0;                 ///< in the model output; the value in the instance mask is row + 1
    int class_id = 0;
    float confidence = 0.0f;
    cv::Rect2f box;              ///< in image pixels
    float coefficients[kMaskCoefficients] = {};
};

/// mono8 masks at image resolution. 0 = background. Where cones overlap the highest confidence wins.
struct Masks {
    cv::Mat semantic;            ///< class_id + 1
    cv::Mat instance;            ///< row + 1
};

/**
 * @brief Reads the detections above a confidence threshold.
 * @param output Detection tensor, N x 38, CV_32F or CV_16F.
 * @param input_size Size of the network input: the image was stretched to it, not letterboxed.
 */
std::vector<Detection> decodeDetections(const cv::Mat& output, float conf_threshold, const cv::Size& image_size, const cv::Size& input_size);

/**
 * @brief Draws the masks on the CPU, with the same result as the CUDA kernel.
 * @param prototypes Prototype tensor, 32 x (height * width), CV_32F or CV_16F.
 */
Masks composeMasks(const std::vector<Detection>& detections, const cv::Mat& prototypes, const cv::Size& prototype_size, const cv::Size& image_size);

/// Network input (planar RGB, 0-1) computed on the CPU. type is CV_32F or CV_16F.
cv::Mat networkInput(const cv::Mat& bgr, const cv::Size& input_size, int type);

} // namespace camera_perception
