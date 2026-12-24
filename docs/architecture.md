# Camera Pipeline Architecture

```mermaid
graph TD
    A[ZED image] --> B[ZedPerceptionNode]
    B --> C[Pre-processing: resize, RGB, 0-1]
    C --> D[TensorRT inference]
    D --> E[Detections on the CPU]
    E -->|many| F[Masks with the CUDA kernels]
    E -->|few| G[Masks on the CPU]
    F --> H[Semantic and instance masks]
    G --> H
    H --> I[lidar_camera_fusion]
    H -.->|with subscribers| J[DebugPublisher thread]
```

| Topic | Type | Content |
| :--- | :--- | :--- |
| `/perception/camera_mask_canvas` | `Image` mono8 | 0 = background, otherwise class + 1 |
| `/perception/camera_instance_mask` | `Image` mono8 | 0 = background, otherwise a different value for each cone |
| `/perception/debug_image`, `/perception/debug_mask_canvas` | `Image` bgr8 | only with subscribers |

The masks have the header of the image. Classes, in the order stored in the model:

| Class | 0 | 1 | 2 | 3 | 4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Name | `blue_cone` | `knocked_over` | `large_orange_cone` | `orange_cone` | `yellow_cone` |
| Mask value | 1 | 2 | 3 | 4 | 5 |

## Components

*   **`mask_decoder`** ([mask_decoder.hpp](../include/mask_decoder.hpp)): decodes the output of the model and draws the masks on
    the CPU. No CUDA or ROS: it is built and tested on every computer.
*   **`cuda_kernels`** ([cuda_kernels.cu](../src/cuda_kernels.cu)): the same operations on the GPU.
*   **`Yolo26nSeg`** ([yolo26_tensorrt.hpp](../include/yolo26_tensorrt.hpp)): engine, GPU memory and execution. No ROS.
*   **`DebugPublisher`** ([debug_publisher.hpp](../include/debug_publisher.hpp)): draws the debug images in its own thread.
*   **`ZedPerceptionNode`** ([zed_perception_node.hpp](../include/zed_perception_node.hpp)): parameters and topics.

The engine must have a fixed input `1x3xHxW` and the outputs `1xNx38` (box, confidence, class, 32 coefficients) and
`1x32xHxW` (prototypes), in FP16 or FP32. Other shapes are rejected at startup.
