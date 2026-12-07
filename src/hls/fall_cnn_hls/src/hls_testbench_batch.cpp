// Batch HLS C simulation testbench for fall_cnn.
//
// The Python exporter creates this directory and manifest:
//   ../../../test_vectors/batch/
//
// The testbench runs every exported image in one C Simulation and reports:
//   1. HLS accuracy against the real dataset labels.
//   2. Agreement between HLS and the Python quantized model.

#include "fall_cnn.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

constexpr int NUMBER_OF_CLASSES = 3;

constexpr int MAX_IMAGES = 1000000;

const char* MANIFEST_PATH =
    "../../../test_vectors/batch/manifest.csv";

const char* VECTOR_DIRECTORY =
    "../../../test_vectors/batch/";

bool load_image(
    const std::string& filename,
    std::uint8_t image[FALL_CNN_IMAGE_PIXELS]
) {
    std::ifstream file(filename, std::ios::binary);

    if (!file.is_open()) {
        return false;
    }

    for (int index = 0; index < FALL_CNN_IMAGE_PIXELS; ++index) {
        char byte = 0;
        file.read(&byte, 1);

        if (!file) {
            return false;
        }

        image[index] = static_cast<std::uint8_t>(
            static_cast<unsigned char>(byte)
        );
    }

    return true;
}

int select_class(const std::int32_t scores[NUMBER_OF_CLASSES]) {
    int predicted_class = 0;

    if (scores[1] > scores[predicted_class]) {
        predicted_class = 1;
    }

    if (scores[2] > scores[predicted_class]) {
        predicted_class = 2;
    }

    return predicted_class;
}

}  // namespace

int main() {
    std::ifstream manifest(MANIFEST_PATH);

    if (!manifest.is_open()) {
        std::cerr << "ERROR: could not open manifest:\n"
                  << MANIFEST_PATH << "\n";
        return 1;
    }

    // Skip the CSV header.
    std::string line;
    std::getline(manifest, line);

    int confusion_matrix[NUMBER_OF_CLASSES][NUMBER_OF_CLASSES] = {};
    int total_images = 0;
    int hls_correct = 0;
    int hls_python_matches = 0;
    int unsafe_total = 0;
    int unsafe_correct = 0;
    int mismatch_count = 0;

    while (std::getline(manifest, line)) {
        if (line.empty()) {
            continue;
        }

        std::stringstream row(line);
        std::string file_name;
        std::string true_class_text;
        std::string python_class_text;
        std::string class_name;

        std::getline(row, file_name, ',');
        std::getline(row, true_class_text, ',');
        std::getline(row, python_class_text, ',');
        std::getline(row, class_name, ',');

        const int true_class = std::stoi(true_class_text);
        const int python_class = std::stoi(python_class_text);

        std::uint8_t image[FALL_CNN_IMAGE_PIXELS] = {};
        std::int32_t class_scores[NUMBER_OF_CLASSES] = {};

        const std::string image_path =
            std::string(VECTOR_DIRECTORY) + file_name;

        if (!load_image(image_path, image)) {
            std::cerr << "ERROR: could not load image:\n"
                      << image_path << "\n";
            return 1;
        }

        fall_cnn(image, class_scores);

        std::cout << "HLS scores: "
                  << class_scores[0] << ", "
                  << class_scores[1] << ", "
                  << class_scores[2] << "\n";

        const int hls_class = select_class(class_scores);

        confusion_matrix[true_class][hls_class]++;
        total_images++;

        if (total_images % 2 == 0) {
            std::cout << "Processed "
                      << total_images
                      << " images\n"
                      << std::flush;
        }


        if (hls_class == true_class) {
            hls_correct++;
        }

        if (true_class == 2) {
            unsafe_total++;
            if (hls_class == 2) {
                unsafe_correct++;
            }
        }

        if (total_images >= MAX_IMAGES) {
            break;
        }

        if (hls_class == python_class) {
            hls_python_matches++;
        } else {
            mismatch_count++;

            if (mismatch_count <= 20) {
                std::cout << "HLS/Python mismatch: "
                          << file_name
                          << " true=" << true_class
                          << " python=" << python_class
                          << " hls=" << hls_class
                          << "\n";
            }
        }
    }

    if (total_images == 0) {
        std::cerr << "ERROR: manifest contained no test images.\n";
        return 1;
    }

    std::cout << "\n===== Batch HLS Results =====\n";
    std::cout << "Total images: " << total_images << "\n";
    std::cout << "HLS correct: " << hls_correct << "\n";
    std::cout << "HLS accuracy: "
              << (100.0 * hls_correct / total_images)
              << "%\n";
    std::cout << "HLS/Python matches: " << hls_python_matches << "\n";
    std::cout << "HLS/Python agreement: "
              << (100.0 * hls_python_matches / total_images)
              << "%\n";
    std::cout << "Unsafe correct: " << unsafe_correct
              << " / " << unsafe_total << "\n";
    std::cout << "Unsafe recall: "
              << (unsafe_total > 0
                      ? 100.0 * unsafe_correct / unsafe_total
                      : 0.0)
              << "%\n";

    std::cout << "\nConfusion matrix: rows=true, columns=HLS prediction\n";
    std::cout << "              irrelevant safe unsafe\n";

    for (int row = 0; row < NUMBER_OF_CLASSES; ++row) {
        std::cout << "class " << row << "        ";

        for (int column = 0; column < NUMBER_OF_CLASSES; ++column) {
            std::cout << confusion_matrix[row][column] << "        ";
        }

        std::cout << "\n";
    }

    // Return success so C Simulation completes and prints the full report.
    // The metrics above determine whether the fixed-point implementation is
    // accurate enough for the project.
    return 0;
}
