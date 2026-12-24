#pragma once

#include "debug_publisher.hpp"
#include "yolo26_tensorrt.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include <fstream>
#include <memory>
#include <string>

/**
 * @class ZedPerceptionNode
 * @brief ROS 2 interface of the segmentation: publishes a semantic and an instance mask for every image.
 */
class ZedPerceptionNode : public rclcpp::Node {
public:
    explicit ZedPerceptionNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());

private:
    void onImage(const sensor_msgs::msg::Image::ConstSharedPtr& msg);
    rcl_interfaces::msg::SetParametersResult onParameters(const std::vector<rclcpp::Parameter>& parameters);
    static std::string findEngine(const std::string& path);

    camera_perception::SegmentationOptions options_;
    std::unique_ptr<camera_perception::Yolo26nSeg> yolo_;
    std::unique_ptr<camera_perception::DebugPublisher> debug_;

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr semantic_pub_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr instance_pub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    OnSetParametersCallbackHandle::SharedPtr parameter_handle_;
    std::ofstream stats_;
};
