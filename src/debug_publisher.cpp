#include "debug_publisher.hpp"

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>

namespace camera_perception {

namespace {

const cv::Scalar kClassColors[] = {
    {255, 0, 0},      // blue
    {255, 0, 255},    // knocked over
    {0, 0, 255},      // large orange
    {0, 165, 255},    // orange
    {0, 255, 255},    // yellow
};
constexpr int kClasses = 5;

cv::Scalar classColor(int class_id) { return class_id >= 0 && class_id < kClasses ? kClassColors[class_id] : cv::Scalar(255, 255, 255); }

} // namespace

DebugPublisher::DebugPublisher(rclcpp::Node* node)
    : image_pub_(node->create_publisher<sensor_msgs::msg::Image>("/perception/debug_image", 10)),
      mask_pub_(node->create_publisher<sensor_msgs::msg::Image>("/perception/debug_mask_canvas", 10)),
      thread_(&DebugPublisher::workerLoop, this) {}

DebugPublisher::~DebugPublisher() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    condition_.notify_all();
    thread_.join();
}

bool DebugPublisher::requested() const {
    return image_pub_->get_subscription_count() > 0 || mask_pub_->get_subscription_count() > 0;
}

void DebugPublisher::submit(const std_msgs::msg::Header& header, const cv::Mat& bgr, const cv::Mat& semantic, const std::vector<Detection>& detections) {
    Frame frame{header, bgr.clone(), semantic, detections};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pending_ = std::move(frame);
    }
    condition_.notify_one();
}

void DebugPublisher::workerLoop() {
    while (true) {
        std::optional<Frame> frame;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            condition_.wait(lock, [this] { return pending_ || stop_; });
            if (stop_) return;
            frame.swap(pending_);
        }
        publish(*frame);
    }
}

void DebugPublisher::publish(Frame& frame) {
    if (image_pub_->get_subscription_count() > 0) {
        for (const auto& d : frame.detections) {
            cv::rectangle(frame.image, d.box, classColor(d.class_id), 2);
        }
        image_pub_->publish(*cv_bridge::CvImage(frame.header, "bgr8", frame.image).toImageMsg());
    }
    if (mask_pub_->get_subscription_count() > 0) {
        cv::Mat colored = cv::Mat::zeros(frame.semantic.size(), CV_8UC3);
        for (int class_id = 0; class_id < kClasses; ++class_id) colored.setTo(kClassColors[class_id], frame.semantic == class_id + 1);
        mask_pub_->publish(*cv_bridge::CvImage(frame.header, "bgr8", colored).toImageMsg());
    }
}

} // namespace camera_perception
