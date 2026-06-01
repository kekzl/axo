#pragma once
#include <string>
#include <vector>
#include <cstdint>

// Hängt einen Spike-Frame (n unsigned char) an eine Datei an.
void append_spikes(const std::string& path, const std::vector<unsigned char>& spikes);

// Schreibt eine Gewichtsmatrix als float32 [n_post*n_pre] + 2 int32-Header (n_post,n_pre).
void write_weights(const std::string& path, const std::vector<float>& W,
                   int n_post, int n_pre);
