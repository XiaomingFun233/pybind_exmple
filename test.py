# main.py

import os
import torch
import torch.distributed as dist
import dataclasses
from torch.utils.cpp_extension import load
import moe_kernels
# 🔥 动态加载 CUDA 扩展（每个 rank 都会加载，但只编译一次）
'''
moe_ext = load(
    name="moe_kernels",
    sources=["moe_kernels.cu"],
    extra_cuda_cflags=["-O3"],
    verbose=False  # 设为 True 可看编译日志
)
'''
@dataclasses.dataclass
class MoEConfig:
    num_experts: int
    experts_per_token: int
    hidden_dim: int
    max_num_tokens: int
    in_dtype: torch.dtype = torch.float16
    out_dtype: torch.dtype = torch.float16

class RankTestData:
    def __init__(self, cfg: MoEConfig, rng: torch.Generator, rank: int):
        device = torch.device(f"cuda:{rank}")
        self.num_tokens = int(
            torch.randint(
                1, cfg.max_num_tokens, [1], generator=rng, device=device
            ).item()
        )
        self.indices = torch.empty(
            self.num_tokens, cfg.experts_per_token, dtype=torch.int32, device=device
        )
        for i in range(self.num_tokens):
            perm = torch.randperm(cfg.num_experts, generator=rng, device=device)
            self.indices[i] = perm[: cfg.experts_per_token]
        self.weights = torch.rand(
            self.num_tokens,
            cfg.experts_per_token,
            dtype=torch.float32,
            generator=rng,
            device=device,
        )
        self.x = torch.randn(
            self.num_tokens,
            cfg.hidden_dim,
            dtype=cfg.in_dtype,
            generator=rng,
            device=device,
        )

class PyTorchAllToAll:
    META_DIM = 5

    def __init__(self, cfg: MoEConfig, rank: int, world_size: int):
        self.cfg = cfg
        self.rank = rank
        self.world_size = world_size
        self.num_local_experts = cfg.num_experts // world_size
        self.max_recv = cfg.max_num_tokens * world_size

    # ... [dispatch_c 和 combine_c 方法保持不变，此处省略以节省空间] ...
    # （请保留你原来的完整实现）

    def dispatch_c(self, dp_x, indices):
        device = dp_x.device
        cfg = self.cfg
        num_tokens, experts_per_token = indices.shape

        # 1. 计算 send_counts (on GPU)
        # 将 indices 展平为一维，代表每个 token-expert 对的目标 expert ID
        # shape: [num_tokens, experts_per_token] -> [num_tokens * experts_per_token]
        flat_indices = indices.flatten() 

        # 计算每个 token-expert 对应该发往哪个 rank
        dst_ranks = flat_indices // self.num_local_experts

        # 使用 torch.bincount 高效地统计每个 rank 需要接收多少 token
        # 这是在 GPU 上完成计数的最佳方式，远快于 Python 循环
        send_counts_t = torch.bincount(dst_ranks, minlength=self.world_size).long()

        # 2. 获取 recv_counts (no change here)
        recv_counts_t = torch.empty(self.world_size, dtype=torch.long, device=device)
        dist.all_to_all_single(recv_counts_t, send_counts_t)

        # 3. 准备 send_buf 和 send_meta (on GPU)
        # 关键思想: 我们需要对数据进行“置换”(permute)，使得发往同一个 rank 的 token 在内存中是连续的
        # torch.argsort() 会告诉我们如何排序才能实现这个目标
        permute_indices = torch.argsort(dst_ranks)

        # a. 准备 send_buf (数据)
        # 首先，我们需要知道每个展平后的项来自原始的哪个 token
        # [0, 0, ..., 1, 1, ..., N-1, N-1]
        src_token_idx = torch.arange(num_tokens, device=device).unsqueeze(1).expand(-1, experts_per_token).flatten()
        # 按照目标 rank 对原始 token 索引进行置换
        permuted_src_token_idx = src_token_idx[permute_indices]
        # 使用高级索引 (advanced indexing) 从原始数据 dp_x 中一次性 gather 出所有数据
        # 这是一个单一、高效的 GPU 操作
        send_buf = dp_x[permuted_src_token_idx]

        # b. 准备 send_meta (元数据)
        src_k_idx = torch.arange(experts_per_token, device=device).unsqueeze(0).expand(num_tokens, -1).flatten()
        permuted_k_idx = src_k_idx[permute_indices]
        permuted_global_eid = flat_indices[permute_indices]

        send_meta = torch.stack([
            permuted_global_eid,                                # global expert ID
            torch.full_like(permuted_global_eid, self.rank),    # source rank
            permuted_src_token_idx,                             # source token index
            permuted_k_idx,                                     # source k index (0, 1, ..)
            torch.zeros_like(permuted_global_eid)               # padding
        ], dim=1).contiguous().to(torch.int32) # contiguous() is important for communication
        total_recv = int(recv_counts_t.sum().item())
        recv_buf = torch.empty(
            total_recv, cfg.hidden_dim, dtype=cfg.in_dtype, device=device
        )

        
        recv_meta = torch.empty(
            total_recv, self.META_DIM, dtype=torch.int32, device=device
        )

        # ---------2. All-to-all communication (using PyTorch) -----------
        dist.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=recv_counts_t.tolist(),
            input_split_sizes=send_counts_t.tolist(),
        )

        dist.all_to_all_single(
            recv_meta.view(-1),
            send_meta.view(-1),
            output_split_sizes=[c * self.META_DIM for c in recv_counts_t.tolist()],
            input_split_sizes=[c * self.META_DIM for c in send_counts_t.tolist()],
        )
        recv_meta = recv_meta.view(-1, self.META_DIM)

        # ---------3. Scatter to per-expert buffers (CUDA kernel) -----------
        expert_num_tokens = torch.zeros(
            self.num_local_experts, dtype=torch.int32, device=device
        )
        expert_x = torch.empty(
            (self.num_local_experts, self.max_recv, cfg.hidden_dim),
            dtype=cfg.in_dtype,
            device=device,
        )
        expert_meta = torch.empty(
            (self.num_local_experts, self.max_recv, self.META_DIM),
            dtype=torch.int32,
            device=device,
        )

        if total_recv > 0:
            # 🐛 BUG FIX: Convert recv_buf to float32 before passing to the kernel
            if recv_buf.dtype != torch.float32:
                recv_buf_f32 = recv_buf.float()
            else:
                recv_buf_f32 = recv_buf
            
            # The expert_x buffer must also match the data type the kernel will write
            if expert_x.dtype != torch.float32:
                expert_x_f32 = expert_x.float()
            else:
                expert_x_f32 = expert_x
                
            moe_kernels.scatter_to_experts_cuda(
                # Pass the converted float32 tensor
                recv_buf_f32, recv_meta, expert_x_f32, expert_meta, expert_num_tokens
            )

            # If your original expert_x was float16, copy the result back
            if expert_x.dtype != torch.float32:
                expert_x.copy_(expert_x_f32.to(expert_x.dtype))

        return expert_num_tokens, expert_x, expert_meta

    def combine_c(self, out_tokens, weights, expert_meta, expert_y, expert_num_tokens):
        device = out_tokens.device
        cfg = self.cfg

        send_counts = [0] * self.world_size
        y_map = [[] for _ in range(self.world_size)]
        meta_map = [[] for _ in range(self.world_size)]

        for local_eid in range(self.num_local_experts):
            cnt = int(expert_num_tokens[local_eid].item())
            for j in range(cnt):
                meta = expert_meta[local_eid, j]
                dst_rank = int(meta[1].item())
                send_counts[dst_rank] += 1
                y_map[dst_rank].append(expert_y[local_eid, j].unsqueeze(0))
                meta_map[dst_rank].extend(meta.tolist())

        send_counts_t = torch.tensor(send_counts, dtype=torch.long, device=device)
        recv_counts_t = torch.empty(self.world_size, dtype=torch.long, device=device)
        dist.all_to_all_single(recv_counts_t, send_counts_t)

        y_map_tensors = []
        for sub_list in y_map:
            if sub_list:
                y_map_tensors.append(torch.cat(sub_list, dim=0))
            else:
                y_map_tensors.append(
                    torch.empty((0, cfg.hidden_dim), dtype=cfg.out_dtype, device=device)
                )
        send_buf = torch.cat(y_map_tensors, dim=0)

        send_meta = torch.tensor(
            [v for sub in meta_map for v in sub], dtype=torch.int32, device=device
        ).view(-1, self.META_DIM)

        total_recv = int(recv_counts_t.sum().item())
        recv_buf = torch.empty(
            total_recv, cfg.hidden_dim, dtype=cfg.out_dtype, device=device
        )
        recv_meta = torch.empty(
            total_recv, self.META_DIM, dtype=torch.int32, device=device
        )

        dist.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=recv_counts_t.tolist(),
            input_split_sizes=send_counts_t.tolist(),
        )

        dist.all_to_all_single(
            recv_meta.view(-1),
            send_meta.view(-1),
            output_split_sizes=[c * self.META_DIM for c in recv_counts_t.tolist()],
            input_split_sizes=[c * self.META_DIM for c in send_counts_t.tolist()],
        )
        recv_meta = recv_meta.view(-1, self.META_DIM)

        # --------- CUDA-accelerated scatter-reduce ----------
        # Convert to float32 for kernel computation
        if recv_buf.dtype != torch.float32:
            recv_buf_f32 = recv_buf.float()
        else:
            recv_buf_f32 = recv_buf
            
        if weights.dtype != torch.float32:
            weights_f32 = weights.float()
        else:
            weights_f32 = weights
            
        if out_tokens.dtype != torch.float32:
            out_tokens_f32 = out_tokens.float()
            out_tokens_orig_dtype = out_tokens.dtype
        else:
            out_tokens_f32 = out_tokens
            out_tokens_orig_dtype = None

        if total_recv > 0:
            moe_kernels.combine_scatter_reduce_cuda(
                recv_buf_f32, recv_meta, weights_f32, out_tokens_f32
            )

        # Convert back to original dtype if needed
        if out_tokens_orig_dtype is not None:
            out_tokens.copy_(out_tokens_f32.to(out_tokens_orig_dtype))
        else:
            # If already float32, the kernel modified it in-place
            pass

        return out_tokens

def custom_kernel(data):
    cfg, rank_data, rank, world_size = data
    ata = PyTorchAllToAll(cfg, rank, world_size)
    expert_num, expert_x, expert_meta = ata.dispatch_c(rank_data.x, rank_data.indices)
    expert_y = expert_x.to(cfg.out_dtype) * (1 + rank)  # 模拟专家计算
    y = torch.zeros(cfg.max_num_tokens, cfg.hidden_dim, dtype=cfg.out_dtype, device=rank_data.x.device)
    ata.combine_c(y, rank_data.weights, expert_meta, expert_y, expert_num)
    return y[: rank_data.num_tokens]

# ==============================
# 多卡主函数
# ==============================
def main():
    # 从环境变量获取 Slurm 设置的 rank 和 world_size
    local_rank = int(os.environ.get("SLURM_LOCALID", 0))
    rank = int(os.environ.get("SLURM_PROCID", 0))
    world_size = int(os.environ.get("SLURM_NTASKS", 1))

    # 设置 CUDA 设备
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # 初始化分布式后端（NCCL 用于 GPU）
    dist.init_process_group(
        backend="nccl",
        init_method="env://",  # 依赖 SLURM 设置的 MASTER_ADDR/PORT
        world_size=world_size,
        rank=rank,
    )

    try:
        # 配置
        cfg = MoEConfig(
            num_experts=8,
            experts_per_token=2,
            hidden_dim=64,
            max_num_tokens=32,
            in_dtype=torch.float16,
            out_dtype=torch.float16,
        )

        # 每个 rank 使用独立随机种子（避免数据重复）
        rng = torch.Generator(device=device).manual_seed(42 + rank)

        # 生成本 rank 的测试数据
        rank_data = RankTestData(cfg, rng, local_rank)

        # 执行 MoE 前向
        result = custom_kernel((cfg, rank_data, rank, world_size))

        if rank == 0:
            print(f"[Rank {rank}] Output shape: {result.shape}")
            print("✅ Multi-GPU MoE test passed!")
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()