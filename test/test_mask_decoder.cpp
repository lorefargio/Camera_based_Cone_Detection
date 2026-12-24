#include <gtest/gtest.h>

#include "host_kernels.hpp"
#include "mask_decoder.hpp"

#include <algorithm>

using namespace camera_perception;

namespace {

const cv::Size kInput(640, 640), kProto(160, 160), kImage(960, 540);

struct ModelOutput {
    cv::Mat detections, prototypes;  ///< CV_32F
};

/// Random overlapping detections, sorted by confidence like those of the model.
ModelOutput randomOutput(int count, uint64_t seed) {
    cv::RNG rng(seed);
    ModelOutput out{cv::Mat::zeros(300, kDetectionSize, CV_32F), cv::Mat(kMaskCoefficients, kProto.area(), CV_32F)};
    rng.fill(out.prototypes, cv::RNG::NORMAL, 0.0, 1.0);
    std::vector<float> scores(300, 0.0f);
    for (int i = 0; i < count; ++i) scores[i] = std::round(rng.uniform(0.3f, 1.0f) * 32.0f) / 32.0f;  // with ties
    std::sort(scores.rbegin(), scores.rend());
    for (int i = 0; i < 300; ++i) {
        float* row = out.detections.ptr<float>(i);
        row[0] = rng.uniform(-10.0f, 600.0f);
        row[1] = rng.uniform(-10.0f, 600.0f);
        row[2] = row[0] + rng.uniform(5.0f, 200.0f);
        row[3] = row[1] + rng.uniform(5.0f, 200.0f);
        row[4] = scores[i];
        row[5] = static_cast<float>(rng.uniform(0, 5));
        for (int c = 0; c < kMaskCoefficients; ++c) row[6 + c] = static_cast<float>(rng.gaussian(1.0));
    }
    return out;
}

cv::Mat as(const cv::Mat& m, int type) {
    cv::Mat out;
    m.convertTo(out, type);
    return out;
}

Masks onCpu(const ModelOutput& out, float conf, int type) {
    return composeMasks(decodeDetections(as(out.detections, type), conf, kImage, kInput), as(out.prototypes, type), kProto, kImage);
}

template <typename T>
Masks onKernel(const ModelOutput& out, float conf, int type) {
    const cv::Mat detections = as(out.detections, type), prototypes = as(out.prototypes, type);
    cv::Mat hwc(kProto.area(), kMaskCoefficients, type);
    host::forEachBlock(kProto.width, kProto.height, [&] {
        host::reformat_prototypes_kernel(prototypes.ptr<T>(), hwc.ptr<T>(), kProto.width, kProto.height, kMaskCoefficients);
    });
    Masks masks{cv::Mat(kImage, CV_8U), cv::Mat(kImage, CV_8U)};
    host::forEachBlock(kImage.width, kImage.height, [&] {
        host::postprocess_mask_kernel(detections.ptr<T>(), hwc.ptr<T>(), masks.semantic.data, masks.instance.data, kImage.width, kImage.height,
                                      kInput.width, kInput.height, kProto.width, kProto.height, detections.rows, conf);
    });
    return masks;
}

int differentPixels(const cv::Mat& a, const cv::Mat& b) { return cv::countNonZero(a != b); }

} // namespace

TEST(MaskDecoder, SameMasksFromKernelAndCpu) {
    // Regression: where cones overlapped the CPU kept the last one, the kernel the most confident.
    for (int count : {3, 40}) {
        const ModelOutput out = randomOutput(count, 7 + count);
        const Masks cpu = onCpu(out, 0.5f, CV_32F), gpu = onKernel<float>(out, 0.5f, CV_32F);
        EXPECT_GT(cv::countNonZero(cpu.semantic), 1000);
        EXPECT_EQ(differentPixels(cpu.semantic, gpu.semantic), 0);
        EXPECT_EQ(differentPixels(cpu.instance, gpu.instance), 0);
        const Masks cpu16 = onCpu(out, 0.5f, CV_16F), gpu16 = onKernel<cv::float16_t>(out, 0.5f, CV_16F);
        EXPECT_EQ(differentPixels(cpu16.semantic, gpu16.semantic), 0);
        EXPECT_EQ(differentPixels(cpu16.instance, gpu16.instance), 0);
    }
}

TEST(MaskDecoder, HighestConfidenceWins) {
    ModelOutput out{cv::Mat::zeros(300, kDetectionSize, CV_32F), cv::Mat::ones(kMaskCoefficients, kProto.area(), CV_32F)};
    const float rows[2][7] = {{100, 100, 200, 200, 0.9f, 4, 1}, {150, 100, 250, 200, 0.7f, 0, 1}};
    for (int i = 0; i < 2; ++i) std::copy(rows[i], rows[i] + 7, out.detections.ptr<float>(i));
    const Masks masks = onCpu(out, 0.5f, CV_32F);
    const auto at = [](const cv::Mat& m, float u, float v) { return static_cast<int>(m.at<uint8_t>(cvRound(v * 540 / 640), cvRound(u * 960 / 640))); };
    EXPECT_EQ(at(masks.semantic, 175, 150), 5);
    EXPECT_EQ(at(masks.instance, 175, 150), 1);
    EXPECT_EQ(at(masks.semantic, 230, 150), 1);
    EXPECT_EQ(at(masks.instance, 230, 150), 2);
    EXPECT_EQ(at(masks.semantic, 300, 150), 0);
}

TEST(MaskDecoder, NothingAboveTheThreshold) {
    const Masks masks = onCpu(randomOutput(0, 1), 0.5f, CV_32F);
    EXPECT_EQ(masks.semantic.size(), kImage);
    EXPECT_EQ(cv::countNonZero(masks.semantic) + cv::countNonZero(masks.instance), 0);
}

TEST(NetworkInput, KernelMatchesOpenCV) {
    cv::Mat image(kImage, CV_8UC3);
    cv::RNG rng(3);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    const cv::Mat cpu = networkInput(image, kInput, CV_32F);
    std::vector<float> kernel(3 * kInput.area());
    host::forEachBlock(kInput.width, kInput.height, [&] {
        host::preprocess_kernel(image.data, kernel.data(), image.cols, image.rows, kInput.width, kInput.height, 3);
    });
    double worst = 0.0;
    for (size_t i = 0; i < kernel.size(); ++i) worst = std::max(worst, static_cast<double>(std::abs(kernel[i] - cpu.ptr<float>()[i])));
    EXPECT_LT(worst, 1.6 / 255.0);  // cv::resize rounds to integers
}

TEST(NetworkInput, HalfPrecisionOfBlack) {
    // Regression: the manual conversion turned 0 into 2.0, so black pixels became the brightest ones.
    const cv::Mat half = networkInput(cv::Mat::zeros(kImage, CV_8UC3), kInput, CV_16F);
    EXPECT_EQ(cv::norm(as(half, CV_32F), cv::NORM_INF), 0.0);
    const cv::Mat white = networkInput(cv::Mat(kImage, CV_8UC3, cv::Scalar::all(255)), kInput, CV_16F);
    EXPECT_NEAR(cv::mean(as(white, CV_32F))[0], 1.0, 1e-3);
}
