// Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// CRUSOE PATCH (see ../Dockerfile.ngc2606 header comment for full provenance):
// this is DeepSeek DeepEP hybrid-ep's csrc/kernels/runtime.cu with
// check_rc_layout_compatibility() added and called from
// deep_ep::internode::init(), porting upstream PR #696's runtime host/device
// NVSHMEM-version compatibility guard. Copied over the freshly-cloned
// hybrid-ep source by Dockerfile.ngc2606's build (COPY, not a runtime patch
// step) — diff against a fresh `git clone --branch hybrid-ep` checkout before
// assuming this still matches upstream if hybrid-ep moves.
#include <vector>
#include <cstring>
#include <sstream>

#include "configs.cuh"
#include "exception.cuh"
#include "launch.cuh"
#include "utils.cuh"

#ifndef DISABLE_NVSHMEM
#include "nvshmem.h"
#include "ibgda_device.cuh"

namespace {

constexpr bool uses_qp_major_rc_layout(int major, int minor, int patch) {
    return major > 3 or (major == 3 and minor > 5) or (major == 3 and minor == 5 and patch >= 19);
}

constexpr bool kCompileTimeUsesQpMajorRcLayout =
    uses_qp_major_rc_layout(NVSHMEM_VENDOR_MAJOR_VERSION, NVSHMEM_VENDOR_MINOR_VERSION, NVSHMEM_VENDOR_PATCH_VERSION);

// Ported from upstream PR #696: reject a compiled/loaded NVSHMEM pairing that
// crosses the 3.5.19 RC QP layout transition, since ibgda_get_rc's layout
// choice above is fixed at compile time and cannot adapt to a mismatched
// runtime library.
void check_rc_layout_compatibility() {
    int runtime_major, runtime_minor, runtime_patch;
    nvshmemx_vendor_get_version_info(&runtime_major, &runtime_minor, &runtime_patch);
    if (kCompileTimeUsesQpMajorRcLayout == uses_qp_major_rc_layout(runtime_major, runtime_minor, runtime_patch))
        return;

    std::stringstream ss;
    ss << "DeepEP was compiled with NVSHMEM " << NVSHMEM_VENDOR_MAJOR_VERSION << "." << NVSHMEM_VENDOR_MINOR_VERSION << "."
       << NVSHMEM_VENDOR_PATCH_VERSION << ", but loaded NVSHMEM " << runtime_major << "." << runtime_minor << "." << runtime_patch
       << "; these versions use incompatible IBGDA RC QP layouts. Recompile DeepEP "
          "against the loaded NVSHMEM library.";
    throw EPException("NVSHMEM", __FILE__, __LINE__, ss.str());
}

}  // namespace
#endif

namespace deep_ep {

namespace intranode {

template<int kNumRanks>
__global__ void barrier(int** barrier_signal_ptrs, int rank) {
    barrier_block<kNumRanks>(barrier_signal_ptrs, rank);
}

void barrier(int** barrier_signal_ptrs, int rank, int num_ranks, cudaStream_t stream) {
#define BARRIER_LAUNCH_CASE(ranks) \
    LAUNCH_KERNEL(&cfg, barrier<ranks>, barrier_signal_ptrs, rank); \
    break

    SETUP_LAUNCH_CONFIG(1, 32, stream);
    SWITCH_RANKS(BARRIER_LAUNCH_CASE);
#undef BARRIER_LAUNCH_CASE
}

} // namespace intranode

namespace internode {

#ifndef DISABLE_NVSHMEM
nvshmem_team_t cpu_rdma_team = NVSHMEM_TEAM_INVALID;
nvshmem_team_config_t cpu_rdma_team_config;

std::vector<uint8_t> get_unique_id() {
    nvshmemx_uniqueid_t unique_id;
    nvshmemx_get_uniqueid(&unique_id);
    std::vector<uint8_t> result(sizeof(nvshmemx_uniqueid_t));
    std::memcpy(result.data(), &unique_id, sizeof(nvshmemx_uniqueid_t));
    return result;
}

int init(const std::vector<uint8_t> &root_unique_id_val, int rank, int num_ranks, bool low_latency_mode,bool disable_nvlink_for_normal_mode) {
    // NVSHMEM permits an older device module to load against a newer host
    // library; reject that when it crosses the 3.5.19 RC QP layout transition.
    check_rc_layout_compatibility();

    nvshmemx_uniqueid_t root_unique_id;
    nvshmemx_init_attr_t attr;
    std::memcpy(&root_unique_id, root_unique_id_val.data(), sizeof(nvshmemx_uniqueid_t));
    nvshmemx_set_attr_uniqueid_args(rank, num_ranks, &root_unique_id, &attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID, &attr);

    // Create sub-RDMA teams
    // NOTES: if `num_ranks <= NUM_MAX_NVL_PEERS` then only low-latency kernels are used
    if ((low_latency_mode or disable_nvlink_for_normal_mode) and num_ranks > NUM_MAX_NVL_PEERS) {
        EP_HOST_ASSERT(cpu_rdma_team == NVSHMEM_TEAM_INVALID);
        EP_HOST_ASSERT(num_ranks % NUM_MAX_NVL_PEERS == 0);
        EP_HOST_ASSERT(nvshmem_team_split_strided(NVSHMEM_TEAM_WORLD, rank % NUM_MAX_NVL_PEERS, NUM_MAX_NVL_PEERS,
                                                  num_ranks / NUM_MAX_NVL_PEERS, &cpu_rdma_team_config, 0, &cpu_rdma_team) == 0);
        EP_HOST_ASSERT(cpu_rdma_team != NVSHMEM_TEAM_INVALID);
    }

    nvshmem_barrier_all();
    return nvshmem_my_pe();
}

void* alloc(size_t size, size_t alignment) {
    return nvshmem_align(alignment, size);
}

void free(void* ptr) {
    nvshmem_free(ptr);
}

void barrier() {
    nvshmem_barrier_all();
}

void finalize() {
    if (cpu_rdma_team != NVSHMEM_TEAM_INVALID) {
        nvshmem_team_destroy(cpu_rdma_team);
        cpu_rdma_team = NVSHMEM_TEAM_INVALID;
    }
    nvshmem_finalize();
}
#endif

} // namespace internode

} // namespace deep_ep
