#pragma once
#include <string>
#include <vector>
#include <cstdint>

struct MnistData {
    int n = 0, rows = 0, cols = 0;
    std::vector<uint8_t> images;  // n*rows*cols
    std::vector<uint8_t> labels;  // n
};

MnistData load_mnist(const std::string& image_path, const std::string& label_path);
