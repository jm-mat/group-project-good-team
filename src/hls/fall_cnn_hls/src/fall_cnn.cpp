#include "fall_cnn.h"

#include <cstdint>

#ifndef __SYNTHESIS__
#include <iostream>
#endif

#include "biases.h"
#include "weights.h"
#include <ap_fixed.h>

using activation_t = ap_fixed<16, 8>;
using accumulator_t = ap_fixed<32, 12>;
using weight_t = ap_fixed<16, 8>;

namespace {

#ifndef __SYNTHESIS__
template <int H, int W, int C>
void print_tensor_stats(
    const char* name,
    const activation_t tensor[H][W][C]
) {
    activation_t minimum = tensor[0][0][0];
    activation_t maximum = tensor[0][0][0];
    ap_fixed<48, 24> sum = 0;

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < C; ++c) {
                const activation_t value = tensor[y][x][c];
                if (value < minimum) minimum = value;
                if (value > maximum) maximum = value;
                sum += value;
            }
        }
    }

    std::cout << name
              << ": min=" << minimum
              << ", max=" << maximum
              << ", mean=" << (sum / (H * W * C))
              << ", first=" << tensor[0][0][0]
              << ", " << tensor[0][0][1]
              << ", " << tensor[0][0][2]
              << "\n";
}

template <int N>
void print_vector_stats(
    const char* name,
    const activation_t values[N]
) {
    activation_t minimum = values[0];
    activation_t maximum = values[0];
    ap_fixed<48, 24> sum = 0;

    for (int index = 0; index < N; ++index) {
        if (values[index] < minimum) minimum = values[index];
        if (values[index] > maximum) maximum = values[index];
        sum += values[index];
    }

    std::cout << name
              << ": min=" << minimum
              << ", max=" << maximum
              << ", mean=" << (sum / N)
              << ", first=" << values[0]
              << ", " << (N > 1 ? values[1] : values[0])
              << ", " << (N > 2 ? values[2] : values[0])
              << "\n";
}
#endif

template <int H, int W, int IN_CHANNELS, int OUT_CHANNELS, int STRIDE>
void conv3x3(
    const activation_t input[H][W][IN_CHANNELS],
    activation_t output[H / STRIDE][W / STRIDE][OUT_CHANNELS],
    const weight_t weights[],
    const float biases[]
) {
#pragma HLS INLINE
    constexpr int OUTPUT_H = H / STRIDE;
    constexpr int OUTPUT_W = W / STRIDE;

    for (int oy = 0; oy < OUTPUT_H; ++oy) {
        for (int ox = 0; ox < OUTPUT_W; ++ox) {
            for (int oc = 0; oc < OUT_CHANNELS; ++oc) {
                accumulator_t accumulator = 0;

                for (int ic = 0; ic < IN_CHANNELS; ++ic) {
                    for (int ky = 0; ky < 3; ++ky) {
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iy = oy * STRIDE + ky - 1;
                            const int ix = ox * STRIDE + kx - 1;

                            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                                const int weight_index =
                                    (((oc * IN_CHANNELS + ic) * 3 + ky) * 3)
                                    + kx;

                                accumulator +=
                                    static_cast<accumulator_t>(
                                        input[iy][ix][ic]
                                    ) * static_cast<accumulator_t>(
                                        weights[weight_index]
                                    );
                            }
                        }
                    }
                }

                output[oy][ox][oc] = static_cast<activation_t>(
                    accumulator + static_cast<accumulator_t>(biases[oc])
                );
            }
        }
    }
}

template <int H, int W, int C>
void relu(activation_t data[H][W][C]) {
#pragma HLS INLINE
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < C; ++c) {
                if (data[y][x][c] < 0) data[y][x][c] = 0;
            }
        }
    }
}

template <int INPUT_H, int INPUT_W, int C>
void max_pool_2x2(
    const activation_t input[INPUT_H][INPUT_W][C],
    activation_t output[INPUT_H / 2][INPUT_W / 2][C]
) {
#pragma HLS INLINE
    for (int y = 0; y < INPUT_H / 2; ++y) {
        for (int x = 0; x < INPUT_W / 2; ++x) {
            for (int c = 0; c < C; ++c) {
                activation_t maximum = input[y * 2][x * 2][c];
                for (int ky = 0; ky < 2; ++ky) {
                    for (int kx = 0; kx < 2; ++kx) {
                        const activation_t value =
                            input[y * 2 + ky][x * 2 + kx][c];
                        if (value > maximum) maximum = value;
                    }
                }
                output[y][x][c] = maximum;
            }
        }
    }
}

template <int H, int W, int C>
void add_residual(
    const activation_t main_path[H][W][C],
    const activation_t shortcut[H][W][C],
    activation_t output[H][W][C]
) {
#pragma HLS INLINE
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < C; ++c) {
                output[y][x][c] =
                    main_path[y][x][c] + shortcut[y][x][c];
            }
        }
    }
}

template <int H, int W, int C>
void copy_tensor(
    const activation_t input[H][W][C],
    activation_t output[H][W][C]
) {
#pragma HLS INLINE
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < C; ++c) {
                output[y][x][c] = input[y][x][c];
            }
        }
    }
}

template <int INPUT_H, int INPUT_W, int IN_C,
          int OUTPUT_H, int OUTPUT_W, int OUT_C>
void shortcut_1x1(
    const activation_t input[INPUT_H][INPUT_W][IN_C],
    activation_t output[OUTPUT_H][OUTPUT_W][OUT_C],
    const weight_t weights[],
    const float biases[]
) {
#pragma HLS INLINE
    for (int oy = 0; oy < OUTPUT_H; ++oy) {
        for (int ox = 0; ox < OUTPUT_W; ++ox) {
            for (int oc = 0; oc < OUT_C; ++oc) {
                accumulator_t accumulator = 0;

                for (int ic = 0; ic < IN_C; ++ic) {
                    const int weight_index = oc * IN_C + ic;
                    accumulator += static_cast<accumulator_t>(
                        input[oy * (INPUT_H / OUTPUT_H)]
                             [ox * (INPUT_W / OUTPUT_W)][ic]
                    ) * static_cast<accumulator_t>(weights[weight_index]);
                }

                output[oy][ox][oc] = static_cast<activation_t>(
                    accumulator + static_cast<accumulator_t>(biases[oc])
                );
            }
        }
    }
}

template <int IN_FEATURES, int OUT_FEATURES>
void dense(
    const activation_t input[IN_FEATURES],
    activation_t output[OUT_FEATURES],
    const weight_t weights[],
    const float biases[]
) {
#pragma HLS INLINE
    for (int out = 0; out < OUT_FEATURES; ++out) {
        accumulator_t accumulator = 0;
        for (int in = 0; in < IN_FEATURES; ++in) {
            accumulator += static_cast<accumulator_t>(input[in])
                * static_cast<accumulator_t>(
                    weights[out * IN_FEATURES + in]
                );
        }
        output[out] = static_cast<activation_t>(
            accumulator + static_cast<accumulator_t>(biases[out])
        );
    }
}

void global_average_pool(
    const activation_t input[4][4][32],
    activation_t output[32]
) {
#pragma HLS INLINE
    for (int c = 0; c < 32; ++c) {
        accumulator_t sum = 0;
        for (int y = 0; y < 4; ++y) {
            for (int x = 0; x < 4; ++x) {
                sum += input[y][x][c];
            }
        }
        output[c] = static_cast<activation_t>(sum / 16);
    }
}

void residual_block_8(
    const activation_t input[32][32][8],
    activation_t output[32][32][8]
) {
    activation_t conv1[32][32][8];
    activation_t conv2[32][32][8];
    activation_t shortcut[32][32][8];

    conv3x3<32, 32, 8, 8, 1>(
        input, conv1, block1_conv1_weights, block1_conv1_bias
    );
    relu<32, 32, 8>(conv1);
    conv3x3<32, 32, 8, 8, 1>(
        conv1, conv2, block1_conv2_weights, block1_conv2_bias
    );
    copy_tensor<32, 32, 8>(input, shortcut);
    add_residual<32, 32, 8>(conv2, shortcut, output);
    relu<32, 32, 8>(output);
}

void residual_block_16(
    const activation_t input[8][8][16],
    activation_t output[8][8][16]
) {
    activation_t conv1[8][8][16];
    activation_t conv2[8][8][16];
    activation_t shortcut[8][8][16];

    conv3x3<8, 8, 16, 16, 1>(
        input, conv1, block3_conv1_weights, block3_conv1_bias
    );
    relu<8, 8, 16>(conv1);
    conv3x3<8, 8, 16, 16, 1>(
        conv1, conv2, block3_conv2_weights, block3_conv2_bias
    );
    copy_tensor<8, 8, 16>(input, shortcut);
    add_residual<8, 8, 16>(conv2, shortcut, output);
    relu<8, 8, 16>(output);
}

void residual_block_32(
    const activation_t input[4][4][32],
    activation_t output[4][4][32]
) {
    activation_t conv1[4][4][32];
    activation_t conv2[4][4][32];
    activation_t shortcut[4][4][32];

    conv3x3<4, 4, 32, 32, 1>(
        input, conv1, block5_conv1_weights, block5_conv1_bias
    );
    relu<4, 4, 32>(conv1);
    conv3x3<4, 4, 32, 32, 1>(
        conv1, conv2, block5_conv2_weights, block5_conv2_bias
    );
    copy_tensor<4, 4, 32>(input, shortcut);
    add_residual<4, 4, 32>(conv2, shortcut, output);
    relu<4, 4, 32>(output);
}

}  // namespace

void fall_cnn(
    const std::uint8_t input_image[FALL_CNN_IMAGE_PIXELS],
    std::int32_t class_scores[FALL_CNN_NUM_CLASSES]
) {
#pragma HLS INTERFACE ap_ctrl_hs port=return

    activation_t input[32][32][1];
    activation_t stem_output[32][32][8];
    activation_t block1_output[32][32][8];
    activation_t pooled1[16][16][8];
    activation_t block2_output[8][8][16];
    activation_t block3_output[8][8][16];
    activation_t block4_output[4][4][32];
    activation_t block5_output[4][4][32];
    activation_t pooled_features[32];
    activation_t dense1_output[16];
    activation_t final_scores[3];

    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            const int index = y * 32 + x;
            const accumulator_t pixel =
                static_cast<accumulator_t>(input_image[index]);
            const accumulator_t normalized_pixel =
                (pixel - accumulator_t(127.5))
                / accumulator_t(127.5);
            input[y][x][0] =
                static_cast<activation_t>(normalized_pixel);
        }
    }

    conv3x3<32, 32, 1, 8, 1>(
        input, stem_output, stem_0_weights, stem_0_bias
    );
    relu<32, 32, 8>(stem_output);

#ifndef __SYNTHESIS__
    print_tensor_stats<32, 32, 8>("stem", stem_output);
#endif

    residual_block_8(stem_output, block1_output);

#ifndef __SYNTHESIS__
    print_tensor_stats<32, 32, 8>("block1", block1_output);
#endif

    max_pool_2x2<32, 32, 8>(block1_output, pooled1);

#ifndef __SYNTHESIS__
    print_tensor_stats<16, 16, 8>("pool1", pooled1);
#endif

    conv3x3<16, 16, 8, 16, 2>(
        pooled1, block2_output, block2_conv1_weights, block2_conv1_bias
    );
    relu<8, 8, 16>(block2_output);

    activation_t block2_conv2_output[8][8][16];
    activation_t block2_shortcut_output[8][8][16];
    conv3x3<8, 8, 16, 16, 1>(
        block2_output,
        block2_conv2_output,
        block2_conv2_weights,
        block2_conv2_bias
    );
    shortcut_1x1<16, 16, 8, 8, 8, 16>(
        pooled1,
        block2_shortcut_output,
        block2_shortcut_0_weights,
        block2_shortcut_0_bias
    );
    add_residual<8, 8, 16>(
        block2_conv2_output,
        block2_shortcut_output,
        block3_output
    );
    relu<8, 8, 16>(block3_output);

#ifndef __SYNTHESIS__
    print_tensor_stats<8, 8, 16>("block2", block3_output);
#endif

    activation_t block3_refined[8][8][16];
    residual_block_16(block3_output, block3_refined);

#ifndef __SYNTHESIS__
    print_tensor_stats<8, 8, 16>("block3", block3_refined);
#endif

    activation_t block4_conv1_output[4][4][32];
    activation_t block4_conv2_output[4][4][32];
    activation_t block4_shortcut_output[4][4][32];

    conv3x3<8, 8, 16, 32, 2>(
        block3_refined,
        block4_conv1_output,
        block4_conv1_weights,
        block4_conv1_bias
    );
    relu<4, 4, 32>(block4_conv1_output);
    conv3x3<4, 4, 32, 32, 1>(
        block4_conv1_output,
        block4_conv2_output,
        block4_conv2_weights,
        block4_conv2_bias
    );
    shortcut_1x1<8, 8, 16, 4, 4, 32>(
        block3_refined,
        block4_shortcut_output,
        block4_shortcut_0_weights,
        block4_shortcut_0_bias
    );
    add_residual<4, 4, 32>(
        block4_conv2_output,
        block4_shortcut_output,
        block4_output
    );
    relu<4, 4, 32>(block4_output);

#ifndef __SYNTHESIS__
    print_tensor_stats<4, 4, 32>("block4", block4_output);
#endif

    residual_block_32(block4_output, block5_output);

#ifndef __SYNTHESIS__
    print_tensor_stats<4, 4, 32>("block5", block5_output);
#endif

    global_average_pool(block5_output, pooled_features);

#ifndef __SYNTHESIS__
    print_vector_stats<32>("global_average_pool", pooled_features);
#endif

    dense<32, 16>(
        pooled_features,
        dense1_output,
        classifier_1_weights,
        classifier_1_bias
    );
    for (int index = 0; index < 16; ++index) {
        if (dense1_output[index] < 0) dense1_output[index] = 0;
    }

#ifndef __SYNTHESIS__
    print_vector_stats<16>("classifier_1_relu", dense1_output);
#endif

    dense<16, 3>(
        dense1_output,
        final_scores,
        classifier_4_weights,
        classifier_4_bias
    );

#ifndef __SYNTHESIS__
    print_vector_stats<3>("classifier_output", final_scores);
#endif

    for (int class_index = 0; class_index < 3; ++class_index) {
        class_scores[class_index] = static_cast<std::int32_t>(
            final_scores[class_index]
            * static_cast<accumulator_t>(FALL_CNN_OUTPUT_SCALE)
        );
    }
}
