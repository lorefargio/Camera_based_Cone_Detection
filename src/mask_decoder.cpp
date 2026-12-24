#include "mask_decoder.hpp"

#include <opencv2/dnn.hpp>

#include <algorithm>
#include <cmath>

namespace camera_perception {

std::vector<Detection> decodeDetections(const cv::Mat& output, float conf_threshold, const cv::Size& image_size, const cv::Size& input_size) {
    CV_Assert(output.cols == kDetectionSize);
    cv::Mat rows;
    output.rowRange(0, std::min(output.rows, kMaxDetections)).convertTo(rows, CV_32F);
    const float scale_x = static_cast<float>(image_size.width) / static_cast<float>(input_size.width);
    const float scale_y = static_cast<float>(image_size.height) / static_cast<float>(input_size.height);

    std::vector<Detection> detections;
    for (int i = 0; i < rows.rows; ++i) {
        const float* row = rows.ptr<float>(i);
        if (!(row[4] >= conf_threshold)) continue;
        Detection d;
        d.row = i;
        d.confidence = row[4];
        d.class_id = static_cast<int>(std::lround(row[5]));
        d.box = cv::Rect2f(cv::Point2f(row[0] * scale_x, row[1] * scale_y), cv::Point2f(row[2] * scale_x, row[3] * scale_y));
        std::copy(row + 6, row + kDetectionSize, d.coefficients);
        detections.push_back(d);
    }
    return detections;
}

Masks composeMasks(const std::vector<Detection>& detections, const cv::Mat& prototypes, const cv::Size& prototype_size, const cv::Size& image_size) {
    CV_Assert(prototypes.rows == kMaskCoefficients && prototypes.cols == prototype_size.area());
    Masks masks{cv::Mat::zeros(image_size, CV_8U), cv::Mat::zeros(image_size, CV_8U)};
    if (detections.empty()) return masks;

    // Highest confidence first: a pixel already taken is not overwritten
    std::vector<const Detection*> order;
    for (const auto& d : detections) order.push_back(&d);
    std::stable_sort(order.begin(), order.end(), [](const Detection* a, const Detection* b) { return a->confidence > b->confidence; });

    cv::Mat protos;
    prototypes.convertTo(protos, CV_32F);
    std::vector<float> logits(prototype_size.width);

    for (const Detection* d : order) {
        const int x0 = std::max(0, static_cast<int>(std::ceil(d->box.x)));
        const int y0 = std::max(0, static_cast<int>(std::ceil(d->box.y)));
        const int x1 = std::min(image_size.width - 1, static_cast<int>(std::floor(d->box.br().x)));
        const int y1 = std::min(image_size.height - 1, static_cast<int>(std::floor(d->box.br().y)));
        if (x1 < x0) continue;
        const int px0 = x0 * prototype_size.width / image_size.width, px1 = x1 * prototype_size.width / image_size.width;

        int current_row = -1;
        for (int y = y0; y <= y1; ++y) {
            // A prototype row covers several image rows: its logits are computed once
            const int py = y * prototype_size.height / image_size.height;
            if (py != current_row) {
                current_row = py;
                std::fill(logits.begin() + px0, logits.begin() + px1 + 1, 0.0f);
                for (int c = 0; c < kMaskCoefficients; ++c) {
                    const float* proto = protos.ptr<float>(c) + py * prototype_size.width;
                    for (int px = px0; px <= px1; ++px) logits[px] += d->coefficients[c] * proto[px];
                }
            }
            uint8_t* semantic = masks.semantic.ptr<uint8_t>(y);
            uint8_t* instance = masks.instance.ptr<uint8_t>(y);
            for (int x = x0; x <= x1; ++x) {
                // sigmoid(logit) > 0.5
                if (instance[x] == 0 && logits[x * prototype_size.width / image_size.width] > 0.0f) {
                    semantic[x] = static_cast<uint8_t>(d->class_id + 1);
                    instance[x] = static_cast<uint8_t>(d->row + 1);
                }
            }
        }
    }
    return masks;
}

cv::Mat networkInput(const cv::Mat& bgr, const cv::Size& input_size, int type) {
    cv::Mat blob = cv::dnn::blobFromImage(bgr, 1.0 / 255.0, input_size, cv::Scalar(), true, false, CV_32F);
    if (type == CV_32F) return blob;
    // convertTo needs a 2D matrix
    cv::Mat converted;
    blob.reshape(1, 3).convertTo(converted, type);
    return converted;
}

} // namespace camera_perception
