// moe_kernels.cu
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <vector>

// ----------------------------
// CUDA Kernels
// ----------------------------

__global__ void scatter_to_experts_kernel(
    const float* __restrict__ recv_buf,
    const int* __restrict__ recv_meta,
    float* __restrict__ expert_x,
    int* __restrict__ expert_meta,
    int* __restrict__ expert_num_tokens,
    int total_recv,
    int hidden_dim,
    int num_local_experts,
    int max_recv,
    int META_DIM
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_recv) return;

    int global_eid = recv_meta[i * META_DIM];
    int local_eid = global_eid % num_local_experts;
    int token_idx = atomicAdd(&expert_num_tokens[local_eid], 1);

    if (token_idx < max_recv) {
        for (int d = 0; d < hidden_dim; ++d) {
            expert_x[(local_eid * max_recv + token_idx) * hidden_dim + d] =
                recv_buf[i * hidden_dim + d];
        }
        for (int m = 0; m < META_DIM; ++m) {
            expert_meta[(local_eid * max_recv + token_idx) * META_DIM + m] =
                recv_meta[i * META_DIM + m];
        }
    }
}

__global__ void combine_scatter_reduce_kernel(
    const float* __restrict__ recv_buf,
    const int* __restrict__ recv_meta,
    const float* __restrict__ weights,
    float* __restrict__ out_tokens,
    int total_recv,
    int num_tokens,
    int top_k,
    int hidden_dim,
    int META_DIM
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total_recv) return;

    int src_token = recv_meta[i * META_DIM + 2];
    int src_k = recv_meta[i * META_DIM + 3];

    if (src_token < 0 || src_token >= num_tokens || src_k < 0 || src_k >= top_k) return;

    float w = weights[src_token * top_k + src_k];

    for (int d = 0; d < hidden_dim; ++d) {
        float val = recv_buf[i * hidden_dim + d] * w;
        atomicAdd(&out_tokens[src_token * hidden_dim + d], val);
    }
}

// ----------------------------
// C++ Wrappers
// ----------------------------

void scatter_to_experts_cuda(
    torch::Tensor recv_buf,
    torch::Tensor recv_meta,
    torch::Tensor expert_x,
    torch::Tensor expert_meta,
    torch::Tensor expert_num_tokens
) {
    int total_recv = recv_buf.size(0);
    int hidden_dim = recv_buf.size(1);
    int num_local_experts = expert_x.size(0);
    int max_recv = expert_x.size(1);
    int META_DIM = recv_meta.size(1);

    auto stream = c10::cuda::getCurrentCUDAStream();
    expert_num_tokens.zero_();

    if (total_recv == 0) return;

    int block_size = 256;
    int grid_size = (total_recv + block_size - 1) / block_size;

    scatter_to_experts_kernel<<<grid_size, block_size, 0, stream>>>(
        recv_buf.data_ptr<float>(),
        recv_meta.data_ptr<int>(),
        expert_x.data_ptr<float>(),
        expert_meta.data_ptr<int>(),
        expert_num_tokens.data_ptr<int>(),
        total_recv,
        hidden_dim,
        num_local_experts,
        max_recv,
        META_DIM
    );

    C10_CUDA_CHECK(cudaGetLastError());
}

void combine_scatter_reduce_cuda(
    torch::Tensor recv_buf,
    torch::Tensor recv_meta,
    torch::Tensor weights,
    torch::Tensor out_tokens
) {
    int total_recv = recv_buf.size(0);
    int hidden_dim = recv_buf.size(1);
    int num_tokens = out_tokens.size(0);
    int top_k = weights.size(1);
    int META_DIM = recv_meta.size(1);

    if (total_recv == 0) return;

    auto stream = c10::cuda::getCurrentCUDAStream();

    int block_size = 256;
    int grid_size = (total_recv + block_size - 1) / block_size;

    combine_scatter_reduce_kernel<<<grid_size, block_size, 0, stream>>>(
        recv_buf.data_ptr<float>(),
        recv_meta.data_ptr<int>(),
        weights.data_ptr<float>(),
        out_tokens.data_ptr<float>(),
        total_recv,
        num_tokens,
        top_k,
        hidden_dim,
        META_DIM
    );

    C10_CUDA_CHECK(cudaGetLastError());
}

// ----------------------------
// Python Binding
// ----------------------------

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("scatter_to_experts_cuda", &scatter_to_experts_cuda, "Scatter tokens to experts (CUDA)");
    m.def("combine_scatter_reduce_cuda", &combine_scatter_reduce_cuda, "Combine expert outputs (CUDA)");
}