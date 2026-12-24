#!/usr/bin/env python3
"""Publishes the same masks as the TensorRT node, using the PyTorch model.

Two uses:
  - run the fusion on a computer without an NVIDIA GPU;
  - PyTorch baseline of run_benchmarks.py (with -p output_csv:=file.csv).

    python3 pytorch_mask_node.py --ros-args -p model_path:=best_yolo26.pt

Topics (mono8, same header as the image):
  /perception/camera_mask_canvas    0 = background, otherwise class_id + 1
  /perception/camera_instance_mask  0 = background, otherwise index of the detection (1-255)
"""
import csv
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


def network_input(image, size, letterbox):
    """Resizes the image as the network expects. Returns it with the scale and offset of each axis."""
    height, width = image.shape[:2]
    if not letterbox:
        return cv2.resize(image, (size, size)), (size / width, size / height), (0, 0)
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    left, top = (size - new_width) // 2, (size - new_height) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + new_height, left:left + new_width] = cv2.resize(image, (new_width, new_height))
    return canvas, (scale, scale), (left, top)


def compose_masks(masks, classes, scores, shape, scale, offset):
    """Semantic and instance canvas at image resolution. The highest confidence wins where cones overlap."""
    height, width = shape
    semantic = np.zeros((height, width), np.uint8)
    instance = np.zeros((height, width), np.uint8)
    # Image pixel -> mask pixel, nearest neighbour
    cols = np.clip(((np.arange(width) + 0.5) * scale[0] + offset[0]).astype(int), 0, masks.shape[2] - 1) if len(masks) else None
    rows = np.clip(((np.arange(height) + 0.5) * scale[1] + offset[1]).astype(int), 0, masks.shape[1] - 1) if len(masks) else None
    order = np.argsort(scores)[-255:]  # lowest confidence first, so that the best one is written last
    for rank, i in enumerate(order):
        # Only the part of the image covered by the mask
        used_rows, used_cols = np.flatnonzero(masks[i].any(axis=1)), np.flatnonzero(masks[i].any(axis=0))
        if len(used_rows) == 0:
            continue
        r0, r1 = np.searchsorted(rows, [used_rows[0], used_rows[-1] + 1])
        c0, c1 = np.searchsorted(cols, [used_cols[0], used_cols[-1] + 1])
        inside = masks[i][np.ix_(rows[r0:r1], cols[c0:c1])] > 0
        semantic[r0:r1, c0:c1][inside] = classes[i] + 1
        instance[r0:r1, c0:c1][inside] = len(order) - rank
    return semantic, instance


class MaskGenerator:
    def __init__(self, model_path, conf=0.6, size=640, letterbox=False):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf, self.size, self.letterbox = conf, size, letterbox
        self.speed = {}

    def __call__(self, image):
        start = time.perf_counter()
        net_image, scale, offset = network_input(image, self.size, self.letterbox)
        resize_ms = (time.perf_counter() - start) * 1e3
        # The input is already square, so rect=False keeps the 640x640 input of the TensorRT engine
        result = self.model.predict(net_image, imgsz=self.size, conf=self.conf, rect=False, verbose=False)[0]
        self.speed = dict(result.speed)
        self.speed['preprocess'] += resize_ms
        start = time.perf_counter()
        if result.masks is None:
            masks, classes, scores = np.zeros((0, 1, 1), np.uint8), [], np.zeros(0)
        else:
            masks = result.masks.data.cpu().numpy().astype(np.uint8)
            classes = result.boxes.cls.cpu().numpy().astype(int)
            scores = result.boxes.conf.cpu().numpy()
        semantic, instance = compose_masks(masks, classes, scores, image.shape[:2], scale, offset)
        self.speed['postprocess'] += (time.perf_counter() - start) * 1e3
        return semantic, instance, len(scores)


class PyTorchMaskNode(Node):
    def __init__(self):
        super().__init__('pytorch_mask_node')
        self.bridge = CvBridge()
        self.generator = MaskGenerator(
            self.declare_parameter('model_path', 'best_yolo26.pt').value,
            self.declare_parameter('conf_threshold', 0.6).value,
            letterbox=self.declare_parameter('letterbox', False).value)
        image_topic = self.declare_parameter('image_topic', '/zed/zed_node/rgb/color/rect/image').value
        output_csv = self.declare_parameter('output_csv', '').value

        self.generator(np.zeros((540, 960, 3), np.uint8))  # warm-up, not measured
        self.stats_file = open(output_csv, 'w', newline='', encoding='utf-8') if output_csv else None
        if self.stats_file:
            self.stats = csv.writer(self.stats_file)
            self.stats.writerow(['timestamp', 'latency_ms', 'hz', 'detections', 'preprocess_ms', 'inference_ms', 'postprocess_ms'])

        self.semantic_pub = self.create_publisher(Image, '/perception/camera_mask_canvas', 10)
        self.instance_pub = self.create_publisher(Image, '/perception/camera_instance_mask', 10)
        self.create_subscription(Image, image_topic, self.on_image, 1)
        self.get_logger().info(f'Ready, waiting for images on {image_topic}')

    def on_image(self, msg):
        start = time.perf_counter()
        semantic, instance, count = self.generator(self.bridge.imgmsg_to_cv2(msg, 'bgr8'))
        latency = (time.perf_counter() - start) * 1e3
        if not rclpy.ok():
            return  # Ctrl+C during the inference
        # The instance mask goes first: the fusion runs when the semantic one arrives
        for publisher, mask in ((self.instance_pub, instance), (self.semantic_pub, semantic)):
            out = self.bridge.cv2_to_imgmsg(mask, 'mono8')
            out.header = msg.header
            publisher.publish(out)
        if self.stats_file:
            speed = self.generator.speed
            self.stats.writerow([msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec, latency, 1e3 / latency, count,
                                 speed['preprocess'], speed['inference'], speed['postprocess']])
        self.get_logger().info(f'{latency:.1f} ms, {count} cones', throttle_duration_sec=2.0)


def main():
    rclpy.init()
    node = PyTorchMaskNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node.stats_file:
            node.stats_file.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
