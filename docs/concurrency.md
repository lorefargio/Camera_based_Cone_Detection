# Threads and Stream Synchronisation

## Threads

*   **Executor**: receives an image, runs the pipeline and publishes the two masks. The queue has one image: if the pipeline
    is slower than the camera, old images are skipped instead of adding latency.
*   **`DebugPublisher`**: draws and publishes the debug images. It keeps only the latest frame, and receives it after the masks
    are published, so it never delays them.

## CUDA stream

All the GPU work is queued on one stream, which the CPU waits for twice:

```
pre-processing -> inference -> download of the detections | sync | kernels -> download of the masks | sync
```

The first wait is needed to count the detections and choose where the masks are drawn. With `adaptive_postprocess` and
fewer than `adaptive_threshold` detections, the prototypes are downloaded instead and the masks are drawn on the CPU.

## Times

Pre-processing and inference on the GPU are measured with CUDA events. `postprocess_ms` is measured by the CPU from the
first wait to the masks in host memory, and already includes the kernels. Before December 2026 the time of the
kernels was added to it a second time, so the post-processing times of the thesis with CUDA kernels are overestimated.
