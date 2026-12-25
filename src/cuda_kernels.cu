// The kernels are also compiled for the CPU by test/test_mask_decoder.cpp, which defines HOST_KERNEL_TEST
// and replaces the CUDA keywords: that is how they are tested without a GPU.
#ifndef HOST_KERNEL_TEST
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>
#include <stdint.h>
#endif

#define MAX_DETECTIONS_SHARED 128  // kMaxDetections
#define MASK_COEFFICIENTS 32       // kMaskCoefficients
#define DETECTION_SIZE 38          // kDetectionSize

/**
 * @brief Resizes (bilinear, stretching the image), converts BGR(A) to planar RGB and scales to 0-1.
 */
template <typename T>
__global__ void preprocess_kernel(const uint8_t* src, T* dst, int src_w, int src_h, int dst_w, int dst_h, int channels) {
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dst_w || dy >= dst_h) return;

    // Pixel centres at half-integer coordinates, like cv::resize
    const float sx = fminf(fmaxf((dx + 0.5f) * src_w / dst_w - 0.5f, 0.0f), src_w - 1.0f);
    const float sy = fminf(fmaxf((dy + 0.5f) * src_h / dst_h - 0.5f, 0.0f), src_h - 1.0f);
    const int x0 = (int)sx, y0 = (int)sy;
    const int x1 = x0 + 1 < src_w ? x0 + 1 : x0;
    const int y1 = y0 + 1 < src_h ? y0 + 1 : y0;
    const float wx = sx - x0, wy = sy - y0;

    for (int c = 0; c < 3; ++c) {
        const int from = 2 - c;  // BGR to RGB
        const float p00 = src[(y0 * src_w + x0) * channels + from];
        const float p01 = src[(y0 * src_w + x1) * channels + from];
        const float p10 = src[(y1 * src_w + x0) * channels + from];
        const float p11 = src[(y1 * src_w + x1) * channels + from];
        const float value = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) + wy * ((1.0f - wx) * p10 + wx * p11);
        dst[c * dst_w * dst_h + dy * dst_w + dx] = (T)(value / 255.0f);
    }
}

/**
 * @brief Prototypes from CHW to HWC, so that the 32 values of a pixel are contiguous in memory.
 */
template <typename T>
__global__ void reformat_prototypes_kernel(const T* src, T* dst, int w, int h, int channels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    for (int c = 0; c < channels; ++c) dst[(y * w + x) * channels + c] = src[c * (w * h) + (y * w + x)];
}

/**
 * @brief Draws the semantic (class + 1) and instance (row + 1) masks.
 *
 * Every block loads the detections in shared memory once, instead of reading them for each pixel.
 * Where cones overlap the highest confidence wins; the first row wins a tie. composeMasks() does the
 * same on the CPU.
 */
template <typename D, typename P>
__global__ void postprocess_mask_kernel(const D* detections, const P* prototypes_hwc, uint8_t* semantic, uint8_t* instance,
                                        int canvas_w, int canvas_h, int input_w, int input_h, int proto_w, int proto_h,
                                        int num_detections, float conf_threshold) {
    __shared__ float s_coeffs[MAX_DETECTIONS_SHARED][MASK_COEFFICIENTS];
    __shared__ float s_boxes[MAX_DETECTIONS_SHARED][5];
    __shared__ uint8_t s_classes[MAX_DETECTIONS_SHARED];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;
    const int count = num_detections < MAX_DETECTIONS_SHARED ? num_detections : MAX_DETECTIONS_SHARED;
    const float scale_x = (float)canvas_w / input_w;
    const float scale_y = (float)canvas_h / input_h;

    for (int i = tid; i < count; i += threads_per_block) {
        const D* row = detections + i * DETECTION_SIZE;
        s_boxes[i][0] = (float)row[0] * scale_x;
        s_boxes[i][1] = (float)row[1] * scale_y;
        s_boxes[i][2] = (float)row[2] * scale_x;
        s_boxes[i][3] = (float)row[3] * scale_y;
        s_boxes[i][4] = (float)row[4];
        s_classes[i] = (uint8_t)((float)row[5] + 0.5f);
        for (int c = 0; c < MASK_COEFFICIENTS; ++c) s_coeffs[i][c] = (float)row[6 + c];
    }
    __syncthreads();

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= canvas_w || y >= canvas_h) return;

    const P* prototype = prototypes_hwc + ((y * proto_h / canvas_h) * proto_w + x * proto_w / canvas_w) * MASK_COEFFICIENTS;
    int best = -1;
    for (int i = 0; i < count; ++i) {
        const float* box = s_boxes[i];
        if (!(box[4] >= conf_threshold) || (best >= 0 && box[4] <= s_boxes[best][4])) continue;
        if (x < box[0] || x > box[2] || y < box[1] || y > box[3]) continue;
        float logit = 0.0f;
        for (int c = 0; c < MASK_COEFFICIENTS; ++c) logit += s_coeffs[i][c] * (float)prototype[c];
        if (logit > 0.0f) best = i;  // sigmoid(logit) > 0.5
    }
    semantic[y * canvas_w + x] = best >= 0 ? s_classes[best] + 1 : 0;
    instance[y * canvas_w + x] = best + 1;
}

#ifndef HOST_KERNEL_TEST
#include "cuda_kernels.hpp"

static dim3 gridFor(int w, int h, dim3 block) { return dim3((w + block.x - 1) / block.x, (h + block.y - 1) / block.y); }

extern "C" void launch_preprocess(const uint8_t* src, void* dst, int src_w, int src_h, int dst_w, int dst_h, int channels, bool is_fp16, cudaStream_t stream) {
    const dim3 block(16, 16), grid = gridFor(dst_w, dst_h, block);
    if (is_fp16) preprocess_kernel<half><<<grid, block, 0, stream>>>(src, (half*)dst, src_w, src_h, dst_w, dst_h, channels);
    else preprocess_kernel<float><<<grid, block, 0, stream>>>(src, (float*)dst, src_w, src_h, dst_w, dst_h, channels);
}

extern "C" void launch_reformat_prototypes(const void* src, void* dst, int w, int h, int channels, bool is_fp16, cudaStream_t stream) {
    const dim3 block(16, 16), grid = gridFor(w, h, block);
    if (is_fp16) reformat_prototypes_kernel<half><<<grid, block, 0, stream>>>((const half*)src, (half*)dst, w, h, channels);
    else reformat_prototypes_kernel<float><<<grid, block, 0, stream>>>((const float*)src, (float*)dst, w, h, channels);
}

template <typename D, typename P>
static void launchMask(const void* detections, const void* prototypes_hwc, uint8_t* semantic, uint8_t* instance,
                       int canvas_w, int canvas_h, int input_w, int input_h, int proto_w, int proto_h,
                       int num_detections, float conf_threshold, cudaStream_t stream) {
    const dim3 block(16, 16), grid = gridFor(canvas_w, canvas_h, block);
    postprocess_mask_kernel<D, P><<<grid, block, 0, stream>>>((const D*)detections, (const P*)prototypes_hwc, semantic, instance,
        canvas_w, canvas_h, input_w, input_h, proto_w, proto_h, num_detections, conf_threshold);
}

extern "C" void launch_postprocess_mask(const void* detections, const void* prototypes_hwc, uint8_t* semantic, uint8_t* instance,
                                        int canvas_w, int canvas_h, int input_w, int input_h, int proto_w, int proto_h,
                                        int num_detections, float conf_threshold, bool detections_fp16, bool prototypes_fp16, cudaStream_t stream) {
    auto launch = detections_fp16 ? (prototypes_fp16 ? launchMask<half, half> : launchMask<half, float>)
                                  : (prototypes_fp16 ? launchMask<float, half> : launchMask<float, float>);
    launch(detections, prototypes_hwc, semantic, instance, canvas_w, canvas_h, input_w, input_h, proto_w, proto_h,
           num_detections, conf_threshold, stream);
}
#endif
