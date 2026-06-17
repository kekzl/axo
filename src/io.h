#pragma once
#include <string>
#include <vector>
#include <cstdint>

// Appends a spike frame (n unsigned char) to a file.
void append_spikes(const std::string& path, const std::vector<unsigned char>& spikes);

// Writes a weight matrix as float32 [n_post*n_pre] + 2 int32 header (n_post,n_pre).
void write_weights(const std::string& path, const std::vector<float>& W,
                   int n_post, int n_pre);
