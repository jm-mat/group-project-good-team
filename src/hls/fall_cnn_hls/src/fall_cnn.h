#pragma once

#include <cstdint>

// The trained model accepts one 32x32 grayscale image.
constexpr int FALL_CNN_IMAGE_SIZE = 32;
constexpr int FALL_CNN_IMAGE_PIXELS = 32 * 32;
constexpr int FALL_CNN_NUM_CLASSES = 3;

// Class-score outputs are scaled before being returned as integers so that
// the existing RTL argmax can compare them without floating-point hardware.
constexpr float FALL_CNN_OUTPUT_SCALE = 1024.0f;

/**
 * @brief Run one inference using the trained FallCNN architecture.
 *
 * The input is a flattened 32x32 grayscale image with bytes in the range
 * 0..255. The function applies the same normalization used by PyTorch:
 * (pixel / 255 - 0.5) / 0.5.
 *
 * The output scores are scaled integer logits. The largest score is the
 * predicted class:
 *   class 0 = irrelevant
 *   class 1 = safe
 *   class 2 = unsafe
 *
 * The function is intended to be selected as the Vitis HLS top function.
 * HLS automatically generates the ap_start/ap_done control interface.
 */
void fall_cnn(
    const std::uint8_t input_image[FALL_CNN_IMAGE_PIXELS],
    std::int32_t class_scores[FALL_CNN_NUM_CLASSES]
);
