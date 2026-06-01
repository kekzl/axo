#include "io.h"
#include <fstream>

void append_spikes(const std::string& path, const std::vector<unsigned char>& spikes) {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    f.write(reinterpret_cast<const char*>(spikes.data()), spikes.size());
}

void write_weights(const std::string& path, const std::vector<float>& W,
                   int n_post, int n_pre) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    int32_t hdr[2] = { n_post, n_pre };
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(W.data()), W.size() * sizeof(float));
}
