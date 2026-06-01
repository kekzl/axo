#include "mnist.h"
#include <fstream>
#include <stdexcept>

static uint32_t read_be_u32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) |
           (uint32_t(b[2]) << 8)  |  uint32_t(b[3]);
}

MnistData load_mnist(const std::string& image_path, const std::string& label_path) {
    MnistData d;
    std::ifstream img(image_path, std::ios::binary);
    std::ifstream lbl(label_path, std::ios::binary);
    if (!img || !lbl) throw std::runtime_error("MNIST-Dateien nicht gefunden: " + image_path);

    if (read_be_u32(img) != 2051u) throw std::runtime_error("falscher Image-Magic");
    d.n    = (int)read_be_u32(img);
    d.rows = (int)read_be_u32(img);
    d.cols = (int)read_be_u32(img);

    if (read_be_u32(lbl) != 2049u) throw std::runtime_error("falscher Label-Magic");
    int nl = (int)read_be_u32(lbl);
    if (nl != d.n) throw std::runtime_error("Bild/Label-Anzahl ungleich");

    d.images.resize((size_t)d.n * d.rows * d.cols);
    img.read(reinterpret_cast<char*>(d.images.data()), d.images.size());
    d.labels.resize(d.n);
    lbl.read(reinterpret_cast<char*>(d.labels.data()), d.labels.size());
    return d;
}
