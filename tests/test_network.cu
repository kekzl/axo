#include "check.h"
#include "network.cuh"
#include "config.cuh"
#include <vector>

int main() {
    // 2 pre, 1 post. Starkes Gewicht -> ein pre-Spike treibt post über Schwelle.
    NetParams np; np.n_pre = 2; np.n_post = 1;
    np.lif.v_thresh = 0.05f;   // niedrige Schwelle, damit ein Schritt reicht
    Network net(np);
    std::vector<float> W = { 2.0f, 2.0f };
    net.set_weights(W);

    std::vector<unsigned char> pre = {1, 0};
    net.step_with_pre_spikes(pre, /*learn=*/false);

    auto post = net.post_spikes();
    // I_post = 2.0; v += (1/20)*(-0+2.0)=0.1 >= 0.05 -> Spike
    CHECK(post.size() == 1);
    CHECK(post[0] == 1);
    REPORT();
}
