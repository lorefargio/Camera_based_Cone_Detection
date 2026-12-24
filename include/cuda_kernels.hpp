#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

// Every call only queues the work on the stream.
extern "C" void launch_preprocess(const uint8_t* src, void* dst, int src_w, int src_h, int dst_w, int dst_h, int channels, bool is_fp16, cudaStream_t stream);
extern "C" void launch_reformat_prototypes(const void* src, void* dst, int w, int h, int channels, bool is_fp16, cudaStream_t stream);
extern "C" void launch_postprocess_mask(const void* detections, const void* prototypes_hwc, uint8_t* semantic, uint8_t* instance,
                                        int canvas_w, int canvas_h, int input_w, int input_h, int proto_w, int proto_h,
                                        int num_detections, float conf_threshold, bool detections_fp16, bool prototypes_fp16, cudaStream_t stream);
