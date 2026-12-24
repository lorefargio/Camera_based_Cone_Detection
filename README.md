# Camera-Based Cone Detection: TensorRT yolo26 Segmentation

A high-performance visual perception node designed to detect and segment traffic cones for Formula Student Autonomous racing. The system acts as a high-speed mask provider, supplying precise real-time semantic segmentation maps for downstream LiDAR-Camera fusion.

---

## 1. Documentation

*   **[Architecture](docs/architecture.md)**: data flow, topics, classes, requirements of the engine.
*   **[CUDA kernels](docs/cuda_optimizations.md)**: pre-processing, prototype layout, masks with shared memory.
*   **[Threads and streams](docs/concurrency.md)**: synchronisation, and what each time measures.

> The code was revised in December 2026 on a computer without an NVIDIA GPU. The decoding and the arithmetic of the kernels are
> tested on the CPU; the node itself **still has to be built and run on the target computer**.

---

## 2. Build

*   ROS 2 Humble, OpenCV
*   CUDA Toolkit and TensorRT. Without them the package is built without the node: tests and scripts still work.

```bash
colcon build --packages-select camera_perception --cmake-args -DCMAKE_BUILD_TYPE=Release
```

The kernels are compiled for Turing GPUs (T1000). For another one add, for example, `-DCMAKE_CUDA_ARCHITECTURES=86`.
The TensorRT engine must be built on the computer that runs it: put it in `models/` before building, or use `engine_path:=<file>`.

---

## 3. Run

```bash
# Images from a bag or from a ZED node that is already running
ros2 launch camera_perception camera_perception_launch.py

# Also starts the ZED driver
ros2 launch camera_perception camera_perception_launch.py use_zed:=true
```

The parameters are in [config/camera_perception.yaml](config/camera_perception.yaml), and each one is also a launch argument.

### Without an NVIDIA GPU

`pytorch_mask_node.py` publishes the same topics with the PyTorch model (`pip install ultralytics`):

```bash
ros2 run camera_perception pytorch_mask_node.py --ros-args -p model_path:=best_yolo26.pt
```

---

## 4. Benchmarks

```bash
ros2 run camera_perception run_benchmarks.py <bag> <engine> --pt best_yolo26.pt --output benchmark_results
```

The same bag is played for each configuration:

| Name | Inference | Pre- and post-processing |
| :--- | :--- | :--- |
| `trt_cpu` | TensorRT | CPU |
| `trt_cuda` | TensorRT | CUDA kernels |
| `trt_adaptive` | TensorRT | CUDA, masks on the CPU with few detections |
| `pytorch` | PyTorch | CPU |
