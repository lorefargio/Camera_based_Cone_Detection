#pragma once

#include "mask_decoder.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <condition_variable>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace camera_perception {

/**
 * @class DebugPublisher
 * @brief Draws and publishes the debug images in a background thread. Only the latest frame is kept:
 *        if the drawing is slower than the camera, frames are skipped.
 */
class DebugPublisher {
public:
    explicit DebugPublisher(rclcpp::Node* node);
    ~DebugPublisher();

    /// True if somebody is subscribed to one of the debug topics.
    bool requested() const;
    void submit(const std_msgs::msg::Header& header, const cv::Mat& bgr, const cv::Mat& semantic, const std::vector<Detection>& detections);

private:
    struct Frame {
        std_msgs::msg::Header header;
        cv::Mat image;
        cv::Mat semantic;
        std::vector<Detection> detections;
    };
    void workerLoop();
    void publish(Frame& frame);

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr mask_pub_;
    std::optional<Frame> pending_;
    std::mutex mutex_;
    std::condition_variable condition_;
    bool stop_ = false;
    std::thread thread_;
};

} // namespace camera_perception
