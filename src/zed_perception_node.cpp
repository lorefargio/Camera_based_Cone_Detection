#include "zed_perception_node.hpp"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <cv_bridge/cv_bridge.h>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/image_encodings.hpp>

#include <chrono>
#include <filesystem>

ZedPerceptionNode::ZedPerceptionNode(const rclcpp::NodeOptions& options) : Node("zed_perception_node", options) {
    // Described in config/camera_perception.yaml
    const std::string engine_path = declare_parameter("engine_path", "models/yolo26_fp16.engine");
    const std::string image_topic = declare_parameter("image_topic", "/zed/zed_node/rgb/color/rect/image");
    const std::string stats_path = declare_parameter("stats_path", "");
    options_.conf_threshold = static_cast<float>(declare_parameter("conf_threshold", 0.6));
    options_.use_cuda_kernels = declare_parameter("use_cuda_kernels", true);
    options_.adaptive_postprocess = declare_parameter("adaptive_postprocess", true);
    options_.adaptive_threshold = static_cast<int>(declare_parameter("adaptive_threshold", 15));
    parameter_handle_ = add_on_set_parameters_callback([this](const auto& parameters) { return onParameters(parameters); });

    yolo_ = std::make_unique<camera_perception::Yolo26nSeg>(findEngine(engine_path));
    // The first inferences allocate memory and are slow: do them before the first image arrives
    camera_perception::Masks masks;
    for (int i = 0; i < 5; ++i) yolo_->run(cv::Mat::zeros(540, 960, CV_8UC3), options_, masks);

    if (!stats_path.empty()) {
        stats_.open(stats_path);
        if (!stats_) RCLCPP_ERROR(get_logger(), "Cannot write %s", stats_path.c_str());
        stats_ << "timestamp,latency_ms,hz,detections,masks_on_gpu,preprocess_ms,inference_ms,postprocess_ms\n";
    }

    semantic_pub_ = create_publisher<sensor_msgs::msg::Image>("/perception/camera_mask_canvas", 10);
    instance_pub_ = create_publisher<sensor_msgs::msg::Image>("/perception/camera_instance_mask", 10);
    debug_ = std::make_unique<camera_perception::DebugPublisher>(this);
    // Only the newest image matters: a queue would add latency
    image_sub_ = create_subscription<sensor_msgs::msg::Image>(image_topic, rclcpp::QoS(1),
        [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { onImage(msg); });
    RCLCPP_INFO(get_logger(), "Ready, waiting for images on %s", image_topic.c_str());
}

std::string ZedPerceptionNode::findEngine(const std::string& path) {
    if (std::filesystem::exists(path) || std::filesystem::path(path).is_absolute()) return path;
    return ament_index_cpp::get_package_share_directory("camera_perception") + "/" + path;
}

rcl_interfaces::msg::SetParametersResult ZedPerceptionNode::onParameters(const std::vector<rclcpp::Parameter>& parameters) {
    rcl_interfaces::msg::SetParametersResult result;
    result.successful = true;
    for (const auto& p : parameters) {
        if (p.get_name() == "conf_threshold") options_.conf_threshold = static_cast<float>(p.as_double());
        else if (p.get_name() == "use_cuda_kernels") options_.use_cuda_kernels = p.as_bool();
        else if (p.get_name() == "adaptive_postprocess") options_.adaptive_postprocess = p.as_bool();
        else if (p.get_name() == "adaptive_threshold") options_.adaptive_threshold = static_cast<int>(p.as_int());
        else if (p.get_name() == "engine_path" || p.get_name() == "image_topic" || p.get_name() == "stats_path") {
            result.successful = false;
            result.reason = p.get_name() + " can only be set at startup";
        }
    }
    return result;
}

void ZedPerceptionNode::onImage(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
    const auto start = std::chrono::steady_clock::now();
    camera_perception::Masks masks;
    std::vector<camera_perception::Detection> detections;
    cv_bridge::CvImageConstPtr image;
    try {
        image = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
        detections = yolo_->run(image->image, options_, masks);
    } catch (const std::exception& e) {
        // No mask at all is better than the mask of another image
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "Image skipped: %s", e.what());
        return;
    }
    const double latency = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    // The instance mask goes first: the fusion can run as soon as the semantic one arrives
    const auto publish = [&msg](const auto& publisher, const cv::Mat& mask) {
        auto out = std::make_unique<sensor_msgs::msg::Image>();
        cv_bridge::CvImage(msg->header, "mono8", mask).toImageMsg(*out);
        publisher->publish(std::move(out));
    };
    publish(instance_pub_, masks.instance);
    publish(semantic_pub_, masks.semantic);
    if (debug_->requested()) debug_->submit(msg->header, image->image, masks.semantic, detections);

    const auto& times = yolo_->times();
    if (stats_.is_open()) {
        stats_ << rclcpp::Time(msg->header.stamp).nanoseconds() << ',' << latency << ',' << 1000.0 / latency << ',' << detections.size() << ','
               << times.masks_on_gpu << ',' << times.preprocess << ',' << times.inference << ',' << times.postprocess << '\n';
    }
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000, "%zu cones, %.2f ms (pre %.2f, inference %.2f, masks %.2f on the %s)",
                         detections.size(), latency, times.preprocess, times.inference, times.postprocess, times.masks_on_gpu ? "GPU" : "CPU");
}

RCLCPP_COMPONENTS_REGISTER_NODE(ZedPerceptionNode)
