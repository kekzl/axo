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

    {
        // 4 pre, 1 post, Lernen an. pre0..1 feuern immer mit post korreliert,
        // pre2..3 nie. Erwartung: W[0],W[1] wachsen, W[2],W[3] nicht.
        NetParams np; np.n_pre = 4; np.n_post = 1;
        np.lif.v_thresh = 0.05f;            // feuert leicht
        np.stdp.a_plus = 0.02f; np.stdp.a_minus = 0.01f; np.stdp.w_max = 1.0f;
        np.stdp.tau_pre = 20.0f; np.stdp.tau_post = 20.0f;
        Network net2(np);
        std::vector<float> W0 = {0.3f, 0.3f, 0.3f, 0.3f};
        net2.set_weights(W0);
        std::vector<unsigned char> pre = {1, 1, 0, 0};
        for (int t = 0; t < 200; ++t) net2.step_with_pre_spikes(pre, /*learn=*/true);
        auto W = net2.get_weights();
        CHECK(W[0] > W0[0]);    // verstärkt (kausal korreliert)
        CHECK(W[1] > W0[1]);
        CHECK_NEAR(W[2], 0.3, 1e-6);   // nie aktiv -> unverändert
        CHECK_NEAR(W[3], 0.3, 1e-6);
    }

    {
        // R-STDP-Modus: Lernschritt ändert W NICHT direkt; apply_reward schon,
        // und nur an aktiven (eligible) Synapsen.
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
        CHECK_NEAR(W1[0], 0.3, 1e-6);   // im R-STDP-Modus kein direktes W-Update
        CHECK_NEAR(W1[1], 0.3, 1e-6);
        net.apply_reward(+1.0f);
        auto W2 = net.get_weights();
        CHECK(W2[0] > 0.3);             // aktive Synapsen verstärkt
        CHECK(W2[1] > 0.3);
        CHECK_NEAR(W2[2], 0.3, 1e-6);   // nie aktiv -> keine Eligibility -> unverändert
        CHECK_NEAR(W2[3], 0.3, 1e-6);
    }

    REPORT();
}
