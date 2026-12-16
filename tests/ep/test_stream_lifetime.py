"""
Outputs of a synchronous dispatch with `allocate_on_comm_stream=True` are consumed on the compute stream, so their
memory must not be reused by a later communication stream allocation before the compute stream is done with them.

The compute stream is held back with a stream memory operation rather than a sleep kernel: a spinning kernel keeps
an SM busy, and the communication kernels then do not start until it ends.

Runs on a single GPU by default: `python tests/ep/test_stream_lifetime.py`
"""
import argparse
import ctypes
import os
import torch
import torch.distributed as dist

import deep_ep
from deep_ep.utils.envs import dist_print, init_dist


def stall_current_stream(flag: torch.Tensor):
    """Hold back the current stream until the host sets the pinned `flag` to 1, without occupying any SM."""
    libcuda = ctypes.CDLL('libcuda.so.1')
    libcuda.cuStreamWaitValue32_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
    stream = torch.cuda.current_stream().cuda_stream
    # `flags=0` is `CU_STREAM_WAIT_VALUE_GEQ`
    error = libcuda.cuStreamWaitValue32_v2(stream, flag.data_ptr(), 1, 0)
    assert error == 0, f'cuStreamWaitValue32 failed with CUDA error {error}'


def test(local_rank: int, num_local_ranks: int):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    num_tokens, hidden, num_topk, num_experts_per_rank = 1024, 7168, 4, 8
    num_experts = num_ranks * num_experts_per_rank
    buffer = deep_ep.EPBuffer(group, num_max_tokens_per_rank=num_tokens, hidden=hidden, num_topk=num_topk,
                              allow_hybrid_mode=False, explicitly_destroy=True)

    # Every token selects `num_topk` experts on every rank in turn
    topk_idx = torch.arange(num_topk, dtype=torch.int64, device='cuda') % num_experts_per_rank
    topk_idx = topk_idx + (torch.arange(num_tokens, device='cuda')[:, None] % num_ranks) * num_experts_per_rank
    topk_idx = topk_idx.to(deep_ep.topk_idx_t)
    topk_weights = torch.ones((num_tokens, num_topk), dtype=torch.float, device='cuda')
    x_old = torch.full((num_tokens, hidden), 1, dtype=torch.bfloat16, device='cuda')
    x_new = torch.full((num_tokens, hidden), 2, dtype=torch.bfloat16, device='cuda')

    def dispatch(x, previous_event, async_with_compute_stream):
        recv_x, _, _, _, event = buffer.dispatch(
            x, topk_idx=topk_idx, topk_weights=topk_weights, num_experts=num_experts,
            previous_event=previous_event, allocate_on_comm_stream=True,
            async_with_compute_stream=async_with_compute_stream)
        return recv_x, event

    # JIT-compile both paths first, so nothing is compiled while the compute stream is held back
    for async_with_compute_stream in (False, True):
        _, event = dispatch(x_old, None, async_with_compute_stream)
        if async_with_compute_stream:
            event.current_stream_wait()
        torch.cuda.synchronize()

    flag = torch.zeros(1, dtype=torch.int32, device='cpu').pin_memory()
    side_stream = torch.cuda.Stream()
    for iteration in range(5):
        dist.barrier()
        torch.cuda.synchronize()
        recv_x, _ = dispatch(x_old, buffer.capture(), False)
        expected = recv_x.clone()
        snapshot = torch.empty_like(recv_x)
        torch.cuda.synchronize()

        previous_event = buffer.capture()
        flag.zero_()
        stall_current_stream(flag)
        try:
            # Still reads `recv_x` on the compute stream, once the host releases it
            snapshot.copy_(recv_x)
            del recv_x

            # Waits for `previous_event` only, so it runs while the compute stream is held back
            recv_x, event = dispatch(x_new, previous_event, True)
            with torch.cuda.stream(side_stream):
                event.current_stream_wait()
            side_stream.synchronize()
        finally:
            flag.fill_(1)
        torch.cuda.synchronize()
        num_corrupted = (snapshot != expected).sum().item()
        assert num_corrupted == 0, \
            f'rank {rank_idx}, iteration {iteration}: {num_corrupted} of {snapshot.numel()} elements were ' \
            f'overwritten while the compute stream was still reading them'
        del recv_x, expected, snapshot

    dist_print('Passed')
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test memory lifetime of dispatch outputs across streams')
    parser.add_argument('--num-processes', type=int, default=1)
    args = parser.parse_args()

    # The communication stream has to make progress while the compute stream is held back, which deadlocks if they
    # share a hardware queue
    os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '8'
    torch.multiprocessing.spawn(test, args=(args.num_processes, ), nprocs=args.num_processes)
