#include "network.cuh"
#include "neuron.cuh"
#include "encoder.cuh"
#include "synapse.cuh"
#include "cuda_check.cuh"
#include <cmath>

Network::Network(NetParams params) : p_(params) {
    const int npre = p_.n_pre, npost = p_.n_post;
    CUDA_CHECK(cudaMalloc(&d_W_, (size_t)npost * npre * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_elig_, (size_t)npost * npre * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mod_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_theta_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_I_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_post_trace_, npost * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pre_trace_, npre * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rates_, npre * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pre_, npre));
    CUDA_CHECK(cudaMalloc(&d_post_, npost));
    CUDA_CHECK(cudaMemset(d_elig_, 0, (size_t)npost * npre * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_v_, 0, npost * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_theta_, 0, npost * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_post_, 0, npost));
    CUDA_CHECK(cudaMemset(d_post_trace_, 0, npost * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_pre_trace_, 0, npre * sizeof(float)));
}

Network::~Network() {
    cudaFree(d_W_); cudaFree(d_elig_); cudaFree(d_mod_); cudaFree(d_v_); cudaFree(d_theta_); cudaFree(d_I_);
    cudaFree(d_post_trace_); cudaFree(d_pre_trace_); cudaFree(d_rates_);
    cudaFree(d_pre_); cudaFree(d_post_);
}

void Network::set_weights(const std::vector<float>& W) {
    CUDA_CHECK(cudaMemcpy(d_W_, W.data(), W.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
}

std::vector<float> Network::get_weights() const {
    std::vector<float> W((size_t)p_.n_post * p_.n_pre);
    CUDA_CHECK(cudaMemcpy(W.data(), d_W_, W.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return W;
}

std::vector<unsigned char> Network::post_spikes() const {
    std::vector<unsigned char> s(p_.n_post);
    CUDA_CHECK(cudaMemcpy(s.data(), d_post_, p_.n_post, cudaMemcpyDeviceToHost));
    return s;
}

void Network::run_step(bool learn) {
    // 1) Strom aus pre-Spikes
    synapse_current(d_W_, d_pre_, d_I_, p_.n_post, p_.n_pre);
    // 2) laterale Hemmung anhand vorheriger post-Spikes (Phase 2 aktiv via w_inh)
    lateral_inhibition(d_I_, d_post_, p_.n_post, p_.w_inh);
    // 3) Neuronen-Update -> neue post-Spikes
    lif_update(d_v_, d_theta_, d_I_, d_post_, p_.n_post, p_.lif);
    // 4) Traces aktualisieren
    trace_update(d_pre_trace_, d_pre_, p_.n_pre, expf(-p_.lif.dt / p_.stdp.tau_pre));
    trace_update(d_post_trace_, d_post_, p_.n_post, expf(-p_.lif.dt / p_.stdp.tau_post));
    // 5) Plastizität: R-STDP (Eligibility) oder direktes STDP
    if (learn) {
        if (rstdp_mode_)
            rstdp_accumulate(d_elig_, d_pre_, d_post_, d_pre_trace_, d_post_trace_,
                             p_.n_post, p_.n_pre, p_.stdp, elig_decay_);
        else
            stdp_update(d_W_, d_pre_, d_post_, d_pre_trace_, d_post_trace_,
                        p_.n_post, p_.n_pre, p_.stdp);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    ++step_;
}

void Network::normalize() {
    normalize_weights(d_W_, p_.n_post, p_.n_pre, p_.w_norm);
    CUDA_CHECK(cudaDeviceSynchronize());
}

std::vector<float> Network::get_theta() const {
    std::vector<float> t(p_.n_post);
    CUDA_CHECK(cudaMemcpy(t.data(), d_theta_, p_.n_post * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return t;
}

void Network::set_theta(const std::vector<float>& theta) {
    CUDA_CHECK(cudaMemcpy(d_theta_, theta.data(), p_.n_post * sizeof(float),
                          cudaMemcpyHostToDevice));
}

void Network::set_rstdp_mode(bool on, float elig_decay, float lr) {
    rstdp_mode_ = on; elig_decay_ = elig_decay; lr_ = lr;
}

void Network::clear_eligibility() {
    CUDA_CHECK(cudaMemset(d_elig_, 0, (size_t)p_.n_post * p_.n_pre * sizeof(float)));
}

void Network::apply_reward(float d) {
    reward_update(d_W_, d_elig_, p_.n_post, p_.n_pre, lr_, d, p_.stdp.w_max);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void Network::apply_reward_vec(const std::vector<float>& d_per_post) {
    CUDA_CHECK(cudaMemcpy(d_mod_, d_per_post.data(), p_.n_post * sizeof(float),
                          cudaMemcpyHostToDevice));
    reward_update_vec(d_W_, d_elig_, d_mod_, p_.n_post, p_.n_pre, lr_, p_.stdp.w_max);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void Network::step_with_pre_spikes(const std::vector<unsigned char>& pre, bool learn) {
    CUDA_CHECK(cudaMemcpy(d_pre_, pre.data(), p_.n_pre, cudaMemcpyHostToDevice));
    run_step(learn);
}

void Network::step_with_rates(const std::vector<float>& rates_hz, bool learn) {
    CUDA_CHECK(cudaMemcpy(d_rates_, rates_hz.data(), p_.n_pre * sizeof(float),
                          cudaMemcpyHostToDevice));
    poisson_encode(d_rates_, d_pre_, p_.n_pre, p_.lif.dt, seed_, step_);
    run_step(learn);
}
