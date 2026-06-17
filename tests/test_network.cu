#include "check.h"
#include "network.cuh"
#include "config.cuh"
#include <vector>

int main() {
    // 2 pre, 1 post. Strong weight -> a single pre-spike drives post over threshold.
    NetParams np; np.n_pre = 2; np.n_post = 1;
    np.lif.v_thresh = 0.05f;   // low threshold, so a single step suffices
    Network net(np);
    std::vector<float> W = { 2.0f, 2.0f };
    net.set_weights(W);

    std::vector<unsigned char> pre = {1, 0};
    net.step_with_pre_spikes(pre, /*learn=*/false);

    auto post = net.post_spikes();
    // I_post = 2.0; v += (1/20)*(-0+2.0)=0.1 >= 0.05 -> Spike
    CHECK(post.size() == 1);
    CHECK(post[0] == 1);

    {
        // 4 pre, 1 post, learning on. pre0..1 always fire correlated with post,
        // pre2..3 never. Expectation: W[0],W[1] grow, W[2],W[3] do not.
        NetParams np; np.n_pre = 4; np.n_post = 1;
        np.lif.v_thresh = 0.05f;            // fires easily
        np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.01f; np.stdp.w_max = 1.0f;
        np.stdp.tau_pre = 20.0f; np.stdp.tau_post = 20.0f;
        Network net2(np);
        std::vector<float> W0 = {0.3f, 0.3f, 0.3f, 0.3f};
        net2.set_weights(W0);
        std::vector<unsigned char> pre = {1, 1, 0, 0};
        for (int t = 0; t < 200; ++t) net2.step_with_pre_spikes(pre, /*learn=*/true);
        auto W = net2.get_weights();
        CHECK(W[0] > W0[0]);    // strengthened (causally correlated)
        CHECK(W[1] > W0[1]);
        CHECK_NEAR(W[2], 0.3, 1e-6);   // never active -> unchanged
        CHECK_NEAR(W[3], 0.3, 1e-6);
    }

    {
        // R-STDP mode: a learning step does NOT change W directly; apply_reward does,
        // and only at active (eligible) synapses.
        NetParams np; np.n_pre = 4; np.n_post = 1; np.lif.v_thresh = 0.05f;
        np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.0f; np.stdp.w_max = 1.0f;
        Network net(np);
        std::vector<float> W0 = {0.3f, 0.3f, 0.3f, 0.3f};
        net.set_weights(W0);
        net.set_rstdp_mode(true, /*elig_decay=*/0.99f, /*lr=*/0.5f);
        net.clear_eligibility();
        std::vector<unsigned char> pre = {1, 1, 0, 0};
        for (int t = 0; t < 50; ++t) net.step_with_pre_spikes(pre, /*learn=*/true);
        auto W1 = net.get_weights();
        CHECK_NEAR(W1[0], 0.3, 1e-6);   // in R-STDP mode no direct W update
        CHECK_NEAR(W1[1], 0.3, 1e-6);
        net.apply_reward(+1.0f);
        auto W2 = net.get_weights();
        CHECK(W2[0] > 0.3);             // active synapses strengthened
        CHECK(W2[1] > 0.3);
        CHECK_NEAR(W2[2], 0.3, 1e-6);   // never active -> no eligibility -> unchanged
        CHECK_NEAR(W2[3], 0.3, 1e-6);
    }

    REPORT();
}
