---
title: "DeepEP kernels"
date: 2025-11-18
tags: [moe, gpu, communication, expert-parallelism, all-to-all, nvshmem, cuda-kernels, token-dispatch, top-k-routing]
summary: "Breaking down the CUDA code for DeepSeek's DeepEP kernels"
---

## DeepEP kernels

The DeepEP kernels <a href="#ref-1">[1]</a>, built for the DeepSeek V3 MoE implementation <a href="#ref-2">[2]</a>, attempt to reduce the synchronisation cost of doing an all-to-all across many ranks and nodes both before and after performing the expert computation in the MoE layers.

They also provide support for FP8 scale factors and quantisation but I won’t discuss that here.

The DeepEP kernels operate on a restricted and static “SM budget”: a number of SMs are allocated to the comms kernels and the rest remain free to do expert GEMMs and attention. The number of SMs that are pinned can be tuned for a given GPU architecture operating on a given MoE architecture. The objective for training is to saturate bandwidth with the amount of data that is packed and sent over the various domains (NVLink / Infiniband (or other) RDMA over the NIC).

When the all-to-all is a bottleneck, we’re making a compromise between peak FLOPs and higher effective throughput (because you are regardless “taking away” some SMs that could be doing compute!).

There are quite a few kernels in the box that deal with optimising MoEs for both training/prefill cases and for inference cases, but they boil down to two main concepts: dispatch and combine.

### Dispatch

As in, the dispatching of tokens from a given rank to the experts those tokens are destined for on other ranks or the same rank, where the other ranks may be on the same node or on different nodes.

The dispatch kernel forms “queue-pairs” of streaming multiprocessors where one SM handles sending tokens and one SM handles receiving tokens. Each device involved in the dispatch has a group of SMs dedicated to either sending or receiving. Each of these pairs makes up a “channel” of communication.

The send side:

- Packs and counts local token-rows (i.e., the token feature vector) chosen by the MoE router into a per-peer send buffer. Each of these send buffers goes to a different EP rank (peer).

- Computes write offsets for each peer that it needs to send to and additional sideband metadata that is needed for sorting tokens (token ID, expert ID, slot for expert)

- If target expert is on node, use symmetric memory access to send directly to the node containing the expert. If the target expert is off-node, copy once from NVLink into an RDMA staging region through “asymmetric domain forwarding” (discussed later).

The receive side:

- For a given expert on this GPU, forms a contiguous per-expert mini-batch.

- SM90 path enables using the Tensor Memory Accelerator (TMA) (Note, TMA is a Hopper+ feature: <a href="#ref-3">[3]</a>) so the receive side can load token vectors directly into SM local caches for faster access.

- Forms a reverse-scatter map to link each token-row back to the slot that chose the expert.

Here, I’ll discuss in detail the <strong>intra-node</strong> <strong>dispatch</strong> kernel, and use the concepts to explain the <strong>combine</strong> kernel and later elaborate a bit on what the inter-node dispatch is doing that is different to intra-node. I won’t talk about low latency kernels for inference here.

#### Kernel layout

Both the dispatch and combine kernels run on a 1D launch grid.

The configs define a number of compile time template macros which are static at runtime that are used for partitioning:

```
kNumRanks: Total number of ranks (size of the EP group)
kNumThreads: Total number of threads per block
kNumTMABytesPerWarp: The chunk size for writing to tensor memory per active warp per channel.
```

- `kNumThreads` is a `constexpr` set to 768. This size is likely chosen to keep enough warps going per channel to saturate the bandwidth over the link.

- Adding more SMs doesn’t necessarily contribute to improved performance if we are already maximising the bandwidth of transfers.

- Reminder: 1 warp = 32 threads, H100 threads per SM = 2048. So 1 block = 24 warps.

> I have tried gradually increasing the comms dedicated SMs for intranode runs with DeepEP in TorchTitan, and performance saturates around a certain size (~24 SMs for H100) and does not improve at the point at which bandwidth is maximised.

The launch grid is configured based on the number of channels opened between pairs of SMs. This depends on the number of ranks participating in the kernel.

```c
#define SETUP_LAUNCH_CONFIG(num_sms, num_threads, stream)                       \
    cudaLaunchConfig_t cfg = {(num_sms), (num_threads), 0, stream, nullptr, 0}; \
```

The `gridSize.x` comes from the number of SMs being used `num_sms` . The `blockSize.x` is a constant pre-defined number of threads for the dispatch (768), or a warp-group of 24.

This group of warps, also called a CTA (co-operative thread array), is further partitioned so that warps are divided equally amongst `kNumRanks`, to dedicate an equal number of workers for sending to each rank and receiving from each rank.

The number of <strong>channels</strong> opened is `num_sms/2`: on each rank, half the SMs are dedicated to sending and half to receiving. So SM 0 (block 0) stores to SM 1 (block 1) over all the ranks it stores to.

Example of 4 ranks, 24 SMs from the perspective of rank 0:

```
RANK 0 SMs[0, 2, 4, ..., 22] 
  -> for SM[0]:
    warps 0-5  [keep] on RANK 0  | channel = 0 <-> 1 [0]
    warps 6-11  store on RANK 1  | channel = 0 <-> 1 [0]
    warps 12-17 store on RANK 2  | channel = 0 <-> 1 [0]
    warps 18-23 store on RANK 3  | channel = 0 <-> 1 [0]
  -> for SM[2]:
    warps 0-5  [keep] on RANK 0  | channel = 2 <-> 3 [1]
    warps 6-11  store on RANK 1  | channel = 2 <-> 3 [1]
    warps 12-17 store on RANK 2  | channel = 2 <-> 3 [1]
    warps 18-23 store on RANK 3  | channel = 2 <-> 3 [1]
RANK 0 SMs[1, 3, 5, ..., 23]
  -> for SM[1]:
    warps 0-5   [keep]  from RANK 0 | channel = 0 <-> 1 [0]
    warps 6-11  receive from RANK 1 | channel = 0 <-> 1 [0]
    warps 12-17 receive from RANK 2 | channel = 0 <-> 1 [0]
    warps 18-23 receive from RANK 3 | channel = 0 <-> 1 [0]
  -> for SM[3]:
    warps 0-5   [keep]  from RANK 0 | channel = 2 <-> 3 [1]
    warps 6-11  receive from RANK 1 | channel = 2 <-> 3 [1]
    warps 12-17 receive from RANK 2 | channel = 2 <-> 3 [1]
    warps 18-23 receive from RANK 3 | channel = 2 <-> 3 [1]
```

Below is nanobanana (Gemini) trying to visualise the same information, I think it did a decent enough job:

<figure>

![image-20251127-000205.png](image-20251127-000205.png)

<figcaption>Receiver/sender/channel data over ranks for rank 0</figcaption>
</figure>

The TMA chunk size `kNumTMABytesPerWarp` is based on how much of a token’s hidden vector can be moved at once to a buffer in tensor memory.

> I don’t have a great justification for why these exact numbers are chosen here, but it is very likely that they are a result of tuning these choices for optimal performance. Optimal performance in this case means saturating the bandwidth of small-chunk transfers across the NVLink domain, which doesn’t necessarily require throwing all threads at the problem or more fine-grained blocking per SM.

#### Arguments

The kernel is launched with a <em>lot</em> of arguments:

```
template <int kNumRanks, int kNumThreads, int kNumTMABytesPerWarp>
__global__ void __launch_bounds__(kNumThreads, 1) dispatch(
		int4* recv_x,
	  float* recv_x_scales,
		int* recv_src_idx,
		topk_idx_t* recv_topk_idx,
		float* recv_topk_weights,
		int* recv_channel_offset,
		int* send_head,
		const int4* x,
		const float* x_scales,
		const topk_idx_t* topk_idx,
		const float* topk_weights,
		const bool* is_token_in_rank,
		const int* channel_prefix_matrix,
		int num_tokens,
		int num_worst_tokens,
		int hidden_int4,
		int num_topk,
		int num_experts,
		int num_scales,
		int scale_token_stride,
		int scale_hidden_stride,
		void** buffer_ptrs,
		int rank,
		int num_max_send_tokens,
		int num_recv_buffer_tokens)
```

Trying very hard to not lose sight of the fact that this is a pure communication kernel: all we’re really doing is sending data from one place to another place. But we want to send a lot of data from lots of places to lots of other places, and <strong>keep track</strong> of that data.

Its more logistics than maths, so the meat is really in the metadata. Understanding what all of these arguments represent goes a long way to understanding what the kernel is doing overall.

Before we get into what these arguments are, lets look at the Python API which calls the kernel. In our PyTorch model, this hooks into our MoE module at the point where we call our grouped experts. Prior to calling the dispatch, from the perspective of a single rank, we currently hold all of the token hidden states after the attention layer on this rank and call the `dispatch` forward pass:

```python
def dispatch(
  x, # [T, D]
  topk_idx: torch.Tensor, # [T, K]
  topk_weights: torch.Tensor, # [T, K]
  num_experts: int, # scalar == K
  previous_event: EventOverlap | None
):  
  ...
```

- `x` : Tensor of token hidden states on this rank.

- `topk_idx`: The indices of the top K experts for each token vector (from the router)

- `topk_weights`: The scores of the top K experts for each token vector (from the router)

- `num_experts` The total number of experts for the model.

- `previous_event`: A <strong>previous event</strong> handle: when using asynchronous processing, we are managing two CUDA streams on a single device, a compute stream and a communications stream. The event handle is a stream handle returned by the previous kernel launched asynchronously (which could be a `dispatch`, a `combine` or the backwards variant of either) - this lets the kernel launch know about data dependencies, i.e., if it needs to set a wait handle before it begins processing data. The `EventOverlap` is a Python wrapper over the CUDA event handle.

With this high level call to the dispatch, we actually call two kernels (this is in DeepEP’s Python wrapper `deep_ep/buffer.py`

```python
# Calculate layout before actual dispatch
num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, previous_event = \\
      _buffer.get_dispatch_layout(topk_idx, num_experts,
                                    previous_event=previous_event, async_finish=True,
                                  allocate_on_comm_stream=previous_event is not None)
# Do MoE dispatch
# NOTES: the CPU will wait for GPU's signal to arrive, so this is not compatible with CUDA graph
# Unless you specify `num_worst_tokens`, but this flag is for intranode only
# For more advanced usages, please refer to the docs of the `dispatch` function
recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event = \\
    _buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights,
                     num_tokens_per_rank=num_tokens_per_rank, num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                     is_token_in_rank=is_token_in_rank, num_tokens_per_expert=num_tokens_per_expert,
                     previous_event=previous_event, async_finish=True,
                     allocate_on_comm_stream=True)
# For event management, please refer to the docs of the `EventOverlap` class
return recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event
```

The `get_dispatch_layout` kernel takes the experts and the top-K expert indices for those experts, and returns some counts:

- `num_tokens_per_rank`: Number of tokens each rank receives from the tokens on this rank, as a list.

- `num_tokens_per_rdma_rank` : Number of tokens every other node receives from the tokens on this rank, as a list.

- `num_tokens_per_expert` : A tensor specifying the number of tokens each expert that tokens on this rank are routed to receives.

- `is_token_in_rank` : A mask for tokens on this rank, which specifies for all other ranks that a particular SM will send to whether a token needs to be routed to that rank or not.

- `previous_event` : An event handle to pass to `previous_event` for synchronising dependent streams (discussed earlier).

Then, we pass all of these arguments, <strong>as well as</strong> the arguments to the dispatch forward (`x` , `topk_idx` , `topk_weights` ) into the `dispatch` kernel.

The wrapper returns:

- `recv_x`: The received tokens for the experts on this rank.

- `recv_topk_weights`: The expert weights for the tokens on this rank, with the experts not on this rank set to `-1`

- `num_recv_tokens_per_expert_list`: The number of tokens each expert on this rank computes.

- `event` : An event handle to pass to `previous_event` for synchronising dependent streams (discussed earlier).

There is also the inconspicuous looking `handle`, which turns out to be extremely important. The `handle` is a tuple of metadata tensors (in case you didn’t have enough arguments already) that, if passed, means the dispatch can skip recomputing. The handle is like a routing plan for which tokens go where, once the dispatch computes the handle, a subsequent kernel using the same routing information can reuse it. The handle contains:

- `rank_prefix_matrix` : A global matrix of token offsets from source rank to destination rank, i.e., the cumulative number of tokens sent between each, where rows are source ranks and columns are destination ranks. This provides an offset for how many tokens a receiver rank will access in terms of the total number of tokens that each destination rank will receive. For example:

```
Rank_prefix:

   d0  d1  d2  d3
s0 100 100 220  50
s1 200 150 250 600
s2 300 160 400 700
s3 500 600 500 800
```

Where for a given <em>destination</em> (receiving) rank, we can obtain the upper bound tokens that need to be transferred from a given source rank to a given destination rank. So rank 0 receives 100 tokens from rank 0, 100 tokens from rank 1, 100 from rank 2 and 200 from rank 3. Hence, rank 0 receives a total of 500 tokens, split in this matrix over source ranks those 500 tokens originate on.

- `channel_prefix_matrix`: A per-rank matrix, where each block (SM) contains how many tokens for a given destination rank are cumulatively processed up to a given channel. This is a mapping of `num_ranks x num_channels` and for a given destination rank `r` the `channel_prefix_matrix[r, c]` gives the total number of tokens sent to a given rank by channels 0 to `c` on a given rank. Notably, this matrix is only for the senders on one rank, and each rank contains its own `channel_prefix_matrix` For example:

```
Rank 0 channel_prefix:

   ch0 ch1 ch2 ch3 (given 8 SMs)
d0 20  30  80  100
d1 30  50  60  100
d2 80  120 180 220
d3 20  30  40  50
```

So we could say: block 3 (SM 3) for destination rank 0 is in channel 1, and block 2 (sender) in the same channel needs to send tokens 20 to 30 (10 tokens) to that channel for that destination rank. This defines the workload size for the warp groups per sender.

This channel-prefix is set by the <em>sender</em>, as in, the sender contains the relevant channels, and inserts the token offsets for tokens sent within that channel to a given rank. This is used to set the `channel_start/end_offset` (which we will see later) which are used by the relevant warp group in the destination rank after determining the token offset from the `rank_prefix_matrix` .

> These two matrices are a little confusing, so this is an attempt to explain this from the perspective of an anthropomorphised thread:
> 
> “I'm on rank <strong>N</strong>, so I access the tokens in column <strong>N</strong> of the `rank_prefix_matrix` (lets call it <em><strong>R</strong></em>). On this rank, I'm in a warp group concerned with loading source rank <strong>M</strong>, so I access tokens starting from the offset <em><strong>R</strong></em><strong>\[M,N\]</strong>. The warp group I am in is on an SM in channel <strong>K</strong>, so I need to access `channel_prefix_matrix` (lets call it <em><strong>C</strong></em>) in column <strong>K</strong>, and because I live on rank <strong>J</strong>, from which I need to access tokens from offset <em><strong>C</strong></em><strong>\[J,K\] </strong>where tokens starting from <em><strong>C</strong></em><strong>\[J,K\]</strong> <strong>⊆</strong> <em><strong>R</strong></em><strong>\[M,N\]</strong>”.

- `recv_channel_prefix_matrix`: This is the `channel_prefix_matrix` start offset for the receiver side of the channel. Given a destination rank (which is the current rank) for a fixed source rank, which is a channel `c` on a given SM, the kernel can obtain the start index for the tokens by `recv_channel_prefix_matrix[src_rank, c]`

- `recv_src_idx`: The original position of the token on the source rank that produced it. This is a vector of size `num_recv_tokens` .

- `is_token_in_rank`: This is part of the `get_dispatch_layout` call (essentially tells us whether a given token on this rank needs to be routed to a given destination or not).

- `send_head`: This is a `num_tokens x num_ranks` matrix which maps the source token index to the tail index of the <strong>ring buffer </strong>for this destination rank and channel, the ring buffer is explained a bit further down the page.

All of this is required in some combinaion for the receiver side of the dispatch and the `combine` kernel called after the expert compute, which uses the same routing information to copy processed tokens back to their original token position as the `dispatch` uses to send tokens to their ranks.

As for the actual CUDA kernel we started looking at, its arguments become a little more straightforward once we know what all of the above things are. The first group of non-const pointers:

```c
		int4* recv_x,
	    float* recv_x_scales,
		int* recv_src_idx,
		topk_idx_t* recv_topk_idx,
		float* recv_topk_weights,
```

are essentially pointers to the contiguous output buffers for the tokens received on this rank. `int4` is a 128-bit element (The naming is confusing, this does <strong>not</strong> refer to a 4-bit integer) which is a packed chunk of 4 int32 elements within which we pack the bits for 8 BF16 elements, this keeps memory accesses 16-byte aligned for vectorised access. The sender does not use these variables, they exist for the receiver to store into.

Note: we don’t actually care about floating point structure in this kernel because it is a communication kernel, we just need to stream the bits through.

```c
		int* recv_channel_offset,
```

This is a pointer to an object created by the receiver end of the dispatch, which fills this offsets based on the source rank it received tokens from, for the channel receiving those tokens. It will come up later.

```c
		int* send_head,
```

Is the pointer to the `send_head` map accessed by the sender to fill with tail indices upon producing to the ring buffer in symmetric memory.

```
	const int4* x,
	const float* x_scales,
	const topk_idx_t* topk_idx,
	const float* topk_weights,
	const bool* is_token_in_rank,
	const int* channel_prefix_matrix,
```

These are the sender-side variables, which are passed directly when calling the dispatch kernel. Except for the `channel_prefix_matrix` which is part of the handle.

```
		int num_tokens,
		int num_worst_tokens,
		int hidden_int4,
		int num_topk,
		int num_experts,
		int num_scales,
		int scale_token_stride,
		int scale_hidden_stride,
		void** buffer_ptrs,
		int rank,
		int num_max_send_tokens,
		int num_recv_buffer_tokens)
```

With the exception of `buffer_ptrs` , this is all scalar per-rank metadata:

- `num_tokens`: number of tokens on rank.

- `num_worst_tokens`: this is a slightly confusing optional argument, which can be used to induce each rank to allocate fixed-size (`num_worst_tokens`) buffers instead of dynamically sized buffers based on the maximum tokens any rank can receive. This essentially removes dynamic sizing over calls to the kernel, and means all `recv_x` tensors are the same size (with padding) across ranks. This makes the kernel amenable to CUDA graphs, which can make things faster. However, this isn’t currently compatible with inter-node EP.

- `hidden_int4`: hidden dimension size in units of `int4`

- `num_topk` : number of experts per token

- `num_experts` : total experts over all ranks

- `num_scales` : number of scale values per token for FP8

- `scale_token_stride` / `scale_hidden_stride` : strides describing the layout of `x_scales`

- `buffer_ptrs` : This is an array of base pointers to the intranode symmetric buffers. There is one per rank and the buffer holds the queue metadata, the `rank_prefix_matrix`, the ring buffers per-channel for the token data and required metadata.

- `rank`: which rank is being used.

- `num_max_send_tokens` : This is the size of one chunk in the ring buffer, or the number of tokens a sender block can enqueue before setting a new `tail_idx` in the `send_head`.

- `num_recv_buffer_tokens` : The capacity of the per-channel ring buffer for the receiver. This is the size of the symmetric memory buffer. The destination slot is determined by incrementing the tail index monotonically, and then using a modulo with this argument to wrap around to the current position in the ring buffer, as well as to check if there is space in the ring buffer to write to.

#### The ring buffer

Lets expand a bit on the ring buffer implementation. This exists in GPU-shared symmetric memory, and every channel opened from one rank to another rank over a pair of SMs shares a symmetric ring buffer, to which the sender SM stores and the receiver SM pops.

For every `channel, destination rank` pair, there is a chunk of memory in the destination rank’s global memory for each of the following structures, access to each of these is implemented as a ring buffer.

- `channel_x_buffers` – tokens

- `channel_src_idx_buffers` - source index on sender rank

- `channel_topk_idx_buffers` - top-K expert indices for token

- `channel_topk_weights_buffers` - corresponding top-K scores

- `channel_x_scales_buffers` - Scale factors for low-precision

- `channel_head_idx` - consumer index (receiver)

- `channel_tail_idx` - producer index (sender)

Logically, these buffers are separate chunks of memory, hence “separate” ring buffers, but are programmed to be accessed in a synchronised manner, so could better be described as lanes of different information that are part of the <em>same</em> ring buffer.

These buffers are stored in <strong>symmetric</strong> <strong>memory</strong> between the sender SM and receiver SM (in particular, the ring buffer for a specific channel is stored in the global memory of the destination (receiver) rank). The ring buffer is the extraction method for the receiver to obtain data from these and pack them into the `recv` returns.

A ring buffer is a fixed size shared memory space where the tail is where the sender is <strong>adding</strong> data and the head where the receiver is <strong>popping</strong> data. Both head and tail increment over the size of the buffer until they wrap back to the start address of the buffer.

<figure>

![image-20251126-235203.png](image-20251126-235203.png)

<figcaption>A ring buffer.</figcaption>
</figure>

The “channel tail index” is a write index for this queue, the receiver has to read the tail index and compute the number of received tokens by comparing it to where the head is now, then the receiver can pack the buffers from the tail up to the current head in order (contiguously) to `recv_x`.

So given an original token on the sender and a destination rank, then for the channel receiver on the destination rank, the sender stores `-1` in the `send_head` for that token index. Otherwise it stores the tail index in the queue for that rank when that token is about to be queued.

The dispatch kernel doesn’t<strong> </strong>actually use the `send_head` . It exists as metadata for the combine kernel, to which it provides a mapping of token offsets to queue indices, which allow it to take the `recv_x` contiguous tensor after the expert computation has completed, and obtain the correct write position on the <strong>receiver</strong> end of the <em>combine</em> kernel, which is the same as the <strong>send</strong> end of the dispatch kernel. In the dispatch kernel we don’t need to cache this data because the head and tail are tracked in shared memory (`channel_head_idx` , `channel_tail_idx`)

#### Kernel setup

The kernel then has some setup logic for the threads. For each instance of the kernel launch, it first needs to figure out where it lives on the grid:

```c
const auto num_sms = gridDim.x, sm_id = static_cast<int>(blockIdx.x);
const auto thread_id = threadIdx.x, lane_id = get_lane_id();
const bool is_sender = sm_id % 2 == 0;
```

- The `gridIdx` ”x” dimension is the number of SMs.

- The block is which SM this is.

- The `thread_id` is the current thread within this block.

- The block will be dedicated to either sending or receiving data on the ring buffer, and the block queue-pairs are always assigned adjacent slots on the grid (even = sender, odd = receiver) so a simple modulo 2 determines whether this block on this SM is a sender.

```c
// Several warps are responsible for a single rank
const auto num_threads_per_rank = kNumThreads / kNumRanks;
const auto num_channels = num_sms / 2;
const auto responsible_rank = thread_id / num_threads_per_rank;
// Even-numbered blocks for sending, odd-numbered blocks for receiving.
const auto responsible_channel = sm_id / 2;
int num_experts_per_rank = num_experts / kNumRanks;
```

We saw earlier that each block will be dedicated 768 threads, and warp-groups in a block are dedicated to sending tokens to the destination rank for that warp, or receiving from the source rank.

- `responsible_rank` is the rank that this thread (within this warp) is responsible for sending to, or receiving from.

- `responsible_channel` is the channel ID for the channel that this SM is part of. This is just the index of the current block divided by 2, because each pair of two blocks constitutes a channel.

- `num_experts_per_rank` is the number of experts grouped on this rank,

```c
auto ptr = reinterpret_cast<void*>(static_cast<int8_t*>(buffer_ptrs[is_sender ? responsible_rank : rank]) +
                                       kNumRanks * kNumRanks * sizeof(int));
int target_rank = is_sender ? rank : responsible_rank;
auto num_channels_total = num_channels * kNumRanks;
auto channel_rank_offset = responsible_channel * kNumRanks + target_rank;

auto channel_start_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
auto channel_end_offset = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
auto channel_head_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);
auto channel_tail_idx = Buffer<int>(ptr, num_channels_total, channel_rank_offset);

auto channel_x_buffers = 
	Buffer<int4>(ptr, num_channels_total * num_recv_buffer_tokens * hidden_int4, channel_rank_offset * num_recv_buffer_tokens * hidden_int4);
auto channel_src_idx_buffers =
    Buffer<int>(ptr, num_channels_total * num_recv_buffer_tokens, channel_rank_offset * num_recv_buffer_tokens);
auto channel_topk_idx_buffers = Buffer<topk_idx_t>(
    ptr, num_channels_total * num_recv_buffer_tokens * num_topk, channel_rank_offset * num_recv_buffer_tokens * num_topk);
auto channel_topk_weights_buffers =
    Buffer<float>(ptr, num_channels_total * num_recv_buffer_tokens * num_topk, channel_rank_offset * num_recv_buffer_tokens * num_topk);
auto channel_x_scales_buffers = Buffer<float>(
    ptr, num_channels_total * num_recv_buffer_tokens * num_scales, channel_rank_offset * num_recv_buffer_tokens * num_scales);
```

Here, the kernel is instantiating a number of `Buffer` objects, which are allocated in the ring buffer between each channel. Note that the ring buffer is stored in the receiver device’s global memory, and the sender accesses it through NVSHMEM symmetric memory access <a href="#ref-4">[4]</a>.

- `channel_rank_offset` is the offset into global memory by the target rank, for the responsible channel (i.e., each channel has a number of warps targeting a rank, and the data they read from the buffer is offset by the rank which that channel is on, because each rank processes different data).

- `num_channels_total`is the number of SM-to-SM channels multiplied by the number of ranks, for each channel on each rank to have visibility of the access offset for its given channel, for its given rank.

- The `channel_*_offset` and `channel_*_idx`are metadata related to ring buffer access by either the sender or receiver (these will come up later).

- The `channel_*_buffer` are buffers for the data actually being transferred.

Then, the kernel determines the pointer for the ring buffer in symmetric memory by accessing the array of `buffer_ptrs` indexed by the destination rank. They add an offset which is equal to the size of the `rank_prefix_matrix` (which is the first thing stored in global memory, as it is shared by all ranks).

##### Where does `buffer_ptrs` come from?

When we initialise the DeepEP kernels from the Python API, there are a number of possible configurations which include the maximum number of send tokens per buffer, the maximum number of receive tokens per buffer and the number of SMs. Using these buffer sizes, the frontend of the kernel determines a `num_nvl_bytes` to size the buffer in global memory.

When this information reaches the CUDA entrypoint class <strong>\[\*\]</strong> for the kernels, which tracks pointers into shared global memory (that I discuss in the next section), the kernel allocates shared memory for this buffer size and produces buffer pointers into this space based on the rank and the size of the buffer for a given rank (including some offset for barrier signals that need to be shared across global memory):

```c
shared_memory_allocator.malloc(&buffer_ptrs[nvl_rank],
                               num_nvl_bytes + barrier_signal_bytes + buffer_ptr_bytes + barrier_signal_ptr_bytes);
shared_memory_allocator.get_mem_handle(&ipc_handles[nvl_rank], buffer_ptrs[nvl_rank]);
buffer_ptrs_gpu = reinterpret_cast<void**>(static_cast<uint8_t*>(buffer_ptrs[nvl_rank]) + num_nvl_bytes + barrier_signal_bytes);
```

> <strong>\[\*\] </strong>which is confusingly called `Buffer` in `csrc/deep_ep.cpp` and <strong>is not the same as the </strong>`Buffer` object in `csrc/buffer.cuh` (<strong>but is related</strong>)

##### Buffer object

The `Buffer` object contains a pointer to a location within the ring buffer and a size with which to allocate the data for this thread into the ring buffer, and an offset for accessing the relevant data for this buffer. If we look at the `channel_x_buffers` (the token hidden states being sent):

```
auto channel_x_buffers = 
	Buffer<int4>(ptr, num_channels_total * num_recv_buffer_tokens * hidden_int4, channel_rank_offset * num_recv_buffer_tokens * hidden_int4);

# The number of elements in this buffer is the number of channels opened by this SM 
# multiplied by the size of the receive buffer multiplied by the hidden dimension size 
# in units of `int4` (128-bits or 8 BF16 elements per unit)
num_elems = num_channels_total * num_recv_buffer_tokens * hidden_int4

# The access point for this thread is the channel_rank_offset, which is the offset for 
# data on this rank, multiplied by the size of the data.
offset = channel_rank_offset * num_recv_buffer_tokens * hidden_int4

# Inside the Buffer constructor, the pointer is incremented by the offset size for every buffer created.
ptr = static_cast<uint8_t*>(gbl_ptr) + offset * sizeof(dtype_t);
gbl_ptr = static_cast<uint8_t*>(gbl_ptr) + total_bytes;
```

The `Buffer` tracks pointers for all ranks, but is accessed using the channel offset for a given rank, so a specific thread group that writes to a rank from this rank will only store data in its dedicated chunk of the buffer. In turn, the receiver side accesses data from the same offset for the thread group it is in, and accesses the correct logical buffer based on the source rank it is receiving from.

##### Preparing TMA loads from the Buffer

If we are on GPUs that can use the TMA (Tensor Memory accelerator), the receiver can do a larger contiguous movement of token data, and the shared memory buffer will be moved directly to L1 from the symmetric buffer allocation.

One TMA transfer is limited to transferring half of the hidden state vector for a given token based on the `kNumTMABytesPerWarp` . Only one thread per warp manages the TMA instruction, and all the other threads will synchronise once the setup is complete (a general pattern for loading data that I’ll discuss in the next section). This is done because the “management” task of setting up the TMA access and barrier doesn’t need to be done by all threads in the warp. All threads for a given warp need to store the same shared memory and access the same source rank, so one thread can manage the setup for an entire warp.

```c
#ifndef DISABLE_SM90_FEATURES
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto half_hidden_int4 = hidden_int4 / 2;
    auto half_hidden_bytes = half_hidden_int4 * static_cast<int>(sizeof(int4));
    auto tma_buffer = smem_buffer + (thread_id / 32) * kNumTMABytesPerWarp;
    auto tma_mbarrier = reinterpret_cast<uint64_t*>(tma_buffer + half_hidden_bytes);
    uint32_t tma_phase = 0;
    if (elect_one_sync()) {
        mbarrier_init(tma_mbarrier, 1);
        fence_barrier_init();
        EP_DEVICE_ASSERT(hidden_int4 % 2 == 0 and half_hidden_bytes + sizeof(uint64_t) <= kNumTMABytesPerWarp);
    }
    __syncwarp();
#endif
```

#### Sender branch

Next lets look at the sender branch.

##### Warp setup

```c
if (is_sender) {

constexpr int num_send_warps = kNumThreads / 32;
constexpr int num_send_warps_per_rank = num_send_warps / kNumRanks;
const auto send_thread_id = thread_id;
const auto send_warp_id_in_rank = send_thread_id % num_threads_per_rank / 32;
```

Each sender operates with a number of dedicated warps per rank to send to, based on the total number of available threads `kNumThreads`

The `send_thread_id` gets the ID of the current thread.

Within a block, warps for a given rank work on a contiguous block of data. The`send_warp_id_in_rank` tells us which warp this thread is in for the rank being sent to.

```c
if (send_warp_id_in_rank == 0 and elect_one_sync()) {
    int value = responsible_channel > 0
        ? channel_prefix_matrix[responsible_rank * num_channels + responsible_channel - 1]
        : 0;
    st_relaxed_sys_global(channel_start_offset.buffer(), -value - 1);

    value = channel_prefix_matrix[responsible_rank * num_channels + responsible_channel];
    st_relaxed_sys_global(channel_end_offset.buffer(), -value - 1);
}
__syncwarp();
```

Only <strong>one</strong> warp per rank and only <strong>one thread</strong> within that warp will perform a lookup on the metadata, using the `channel_prefix_matrix` it determines “from which token to which token this rank will send on this channel in terms of all of the tokens the receiver will receive”.

That is a bit of a mouthful, framed in a different way:

- A warp group on the sender SM sends a number of tokens by writing them into a buffer in symmetric memory.

- A warp group on the receiver SM loads data from that buffer.

- The sender SM is responsible for dispatching some range of tokens on its rank to all other ranks, for example it might dispatch to ranks 0,1,3,5 (given the relevant experts are only on these ranks).

- The receiver SM is responsible for receiving tokens from other ranks. It might be receiving from ranks 0,1,2,5,6,7.

- The sender SM on rank 1 has different warp groups responsible for writing to all ranks, and the ring buffer has an offset defined by the current block and `channel_rank_offset` accessed by each relevant warp group. So the sender SM writes data for rank 5 to a buffer defined by this offset.
  
  - Remember: The `channel_prefix_matrix` maps the cumulative offset for tokens that each rank <strong>receives</strong> from all channels on a given sending rank, it provides an offset for the receiving end to read tokens from out of all of the tokens that it receives. <em>I will re-clarify here that each sending rank that sends to a given receiving rank writes distinct chunks in the buffer compared to other receiving ranks.</em>

- The receiver SM on rank 5 knows that sender SM on rank 1 that it forms a channel with has written tokens from this `channel_start_offset` to this `channel_end_offset` and it can use this to obtain the chunk which is relevant to this channel.

This thread then figures out the channel offset for this channel from `responsible_channel - 1` to `responsible_channel` and calls `st_relaxed_sys_global` , which is an inline PTX instruction.

> <em><strong>PTX</strong></em>
> 
> ```
> st.relaxed.sys.global.s32 [ptr], val
> 
> # st = Store
> # relaxed = No memory ordering guarantee
> # sys = System scope (visible to all GPUs **and the host**)
> # global = To global memory
> # s32 = 32 bit integer.
> ```
> 
> Translation:<strong> store</strong> this <strong>32-bit integer</strong> to <strong>global memory</strong> with <strong>system-wide visibility</strong> with <strong>no explicit memory ordering guarantee.</strong>
> 
> - “System wide visibility”: this value is visible outside just the scope of NVSHMEM shared space, it should be visible to the host as well.
> 
> - “Relaxed” ordering is used because these are control values that are only written once, so no ordering needs to be enforced.

After storing the channel offsets, the kernel calls `__syncwarp()` to synchronise all other threads in the warp with the control thread.

```
int token_start_idx, token_end_idx;
get_channel_task_range(num_tokens, num_channels, responsible_channel, token_start_idx, token_end_idx);
```

To avoid any confusion, the distinction between `token_start/end_idx` and `channel_start/end_offset`:

- the token start and end offset is relevant for the <strong>sender</strong>, it is telling us what token range they work on out of the contiguous `x` tensor that is passed to the kernel from the model.

- The channel information on the other hand is relevant for the receiver to know what the access offset from the buffer is for the data written on this channel by the sender.

##### Outer loop

Then we come to the first loop (the outer loop) which iterates over the tokens and sends in chunks:

```c
// Iterate over all tokens and send by chunks
int cached_channel_tail_idx = 0;
for (int64_t token_idx = token_start_idx; token_idx < token_end_idx;) {
    // Check destination queue emptiness, or wait a buffer to be released (rare cases)
    // NOTES: the head index received by different warps may not be the same
    auto start_time = clock64();
    if (elect_one_sync()) {
        while (true) {
            // NOTES: we only consider the worst case, because counting the real numbers are time-consuming
            int num_used_slots = cached_channel_tail_idx - ld_volatile_global(channel_head_idx.buffer());
            if (num_recv_buffer_tokens - num_used_slots >= num_max_send_tokens)
                break;

            // Rare cases to loop again
            if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
                printf("DeepEP timeout for dispatch senders, rank %d, responsible_channel = %d\\n", rank, responsible_channel);
                trap();
            }
        }
    }
    __syncwarp();
```

Here, the sender iterates over the token range on its rank.

- `num_recv_buffer_tokens` is the capacity of the receiver.

- `num_max_send_tokens` is the maximum number of tokens that the sender can queue on this channel. It is always less than `num_max_recv_tokens` (a single contiguous packed buffer).

- For each token, we subtract the ring buffer <strong>head from the tail</strong> - that tells us how much capacity we have - the head index tells us how many items have been consumed, and the tail index tells us how many tokens have been produced.

- For example, If 10 items have been produced, and 10 items have been consumed then the `num_used_slots` is 0, and the receiver capacity minus 0 is always ≥ the `num_max_send_tokens` - the sender can then queue up to `num_max_send_tokens` in the buffer.

- The loop will break if there is enough space in the queue to store more data in the receiver buffer, which will trigger the receiver to go and load this data.

> <em><strong>PTX</strong></em>
> 
> `ld_volatile_global` is another PTX instruction:
> 
> ```text
> ld.volatile.global.s64 ret, [ptr]
> 
> # ld = Load
> # volatile = volatile access: tells the compiler to not reorder, remove or cache this load
> # global = global memory/NVSHMEM global (symmetric memory)
> # .s64 = (signed 64 bit integer)
> ```
> 
> That means <strong>load</strong> a <strong>64 bit integer</strong> from <strong>global memory</strong> at `ptr` - with no compiler or reordering optimisations - into `ret`
> 
> So here we want to receive the “latest” head index from metadata in shared memory that is stored by the receiver. Note that `ld` (load) instructions don’t specify a memory <em>scope</em> e.g., `.sys` - because loads do not propagate state, they just consume.

The final bit of the loop checks for any possible timeouts (infinite looping case) and transfers control to the host (`trap`) to handle the event, so a handler can deal with the crash and restart if needed.

So what happens after we break?

##### Inner loop

```c
int chunk_token_idx = 0;
while (chunk_token_idx < num_max_send_tokens and token_idx < token_end_idx) {
    // NOTES: for the same token, the warp assigned to save `send_head` may be different from the warp assigned to send the
    // following data
    if (token_idx % num_send_warps_per_rank == send_warp_id_in_rank and elect_one_sync())
        send_head[token_idx * kNumRanks + responsible_rank] =
            is_token_in_rank[token_idx * kNumRanks + responsible_rank] ? cached_channel_tail_idx : -1;

    // Skip if not selected
    if (not is_token_in_rank[token_idx * kNumRanks + responsible_rank]) {
        token_idx++;
        continue;
    }

    // Get an empty slot
    int dst_slot_idx = (cached_channel_tail_idx++) % num_recv_buffer_tokens;
    if (cached_channel_tail_idx % num_send_warps_per_rank == send_warp_id_in_rank) {
        // Copy data
        auto shifted_channel_x_buffers = channel_x_buffers.buffer() + dst_slot_idx * hidden_int4;
        auto shifted_x = x + token_idx * hidden_int4;
        UNROLLED_WARP_COPY(5, lane_id, hidden_int4, shifted_channel_x_buffers, shifted_x, __ldg, st_na_global);

        // Copy source index
        if (elect_one_sync())
            channel_src_idx_buffers[dst_slot_idx] = static_cast<int>(token_idx);

        // Copy `topk_idx` and `topk_weights` with transformed index
        if (lane_id < num_topk) {
            // Top-k index
            int recv_expert_begin = responsible_rank * num_experts_per_rank,
                recv_expert_end = (responsible_rank + 1) * num_experts_per_rank;
            auto idx_value = __ldg(topk_idx + token_idx * num_topk + lane_id);
            idx_value = (idx_value >= recv_expert_begin and idx_value < recv_expert_end) ? idx_value - recv_expert_begin : -1;
            channel_topk_idx_buffers[dst_slot_idx * num_topk + lane_id] = idx_value;

            // Top-k weights
            auto weight_value = __ldg(topk_weights + token_idx * num_topk + lane_id);
            weight_value = (idx_value >= 0) ? weight_value : 0.0f;
            channel_topk_weights_buffers[dst_slot_idx * num_topk + lane_id] = weight_value;
        }

        // Copy `x_scales`
        #pragma unroll
        for (int i = lane_id; i < num_scales; i += 32) {
            auto offset = token_idx * scale_token_stride + i * scale_hidden_stride;
            channel_x_scales_buffers[dst_slot_idx * num_scales + i] = __ldg(x_scales + offset);
        }
    }

    // Move token index
    chunk_token_idx++, token_idx++;
}
```

A long bit of code, but its useful to see the main copy loop all at once, and we can follow the comments.

First, this loop runs either until we have filled the buffer with the maximum number of tokens, or until we have sent all the tokens available to send from this rank to the receiver rank. Then within the loop:

- Set the `send_head` : We described the `send_head` earlier:
  
  <em>This is a </em>`num_tokens x num_ranks`<em> matrix which maps the source token index to the tail index of the ring buffer for this destination rank and channel.</em>
  
  So we are storing the tail index that we started from when writing this chunk of token contributions to the ring buffer that exists in shared memory on the receiver side.

- The comment mentions disjointedness amongst warps which write the tail index for a given token. Remember that for once we get a bit further down the loop.

- First, there is a condition for which warp will write the `send_head`:
  
  ```c
  (token_idx % num_send_warps_per_rank == send_warp_id_in_rank and elect_one_sync())
  ```
  
  All tokens in the channel’s range are partitioned across warps, so only one warp per token writes the send head, and only one thread in that warp actually writes the data while the other threads synchronise.

- Within the condition:

- ```c
  send_head[token_idx * kNumRanks + responsible_rank] =
              is_token_in_rank[token_idx * kNumRanks + responsible_rank] ? cached_channel_tail_idx : -1;
  
  ```

We only store the tail index if the token is one which is routed to the rank, and not if it remains on this rank. If the token is not for the destination rank `!is_token_in_rank[index]` , then that token is skipped.

- Otherwise, obtain the destination slot to write to: this uses a modulo on an increment of the tail index, in order to obtain the actual position in the ring buffer.
  
  <strong>Note: the tail index and head index integers used throughout the kernel are monotonically increasing integers, they do not wrap around to the start, and so map to the order in which tokens are sent and received,</strong> the wrap-around behaviour required for the ring buffer is only performed when getting the destination slot at this point in the sender loop.

- There is another, different, condition for the warp in the warp group for the destination rank that defines which warp actually stores the data payload to the receiver buffer:
  
  ```c
  (cached_channel_tail_idx % num_send_warps_per_rank == send_warp_id_in_rank) 
  ```
  
  Recall the comment that says: `for the same token, the warp assigned to save send_head may be different from the warp assigned to send the following data`, so the warp which writes the actual data may be different to the warp which writes the send\_head, as a result, the tail index that is stored may be offset.
  
  This condition requires that the current warp ID be equal to the modulo of the tail index and the total warps involved in sending to this rank. That is, the data is stored by each warp when the tail index is a multiple of all the warps sending data from this rank to the receiver rank.
  
  All threads in the warp group are doing the same thing in this loop, so every warp is updating the `tail_idx` simultaneously, and seeing the same index for each token. If there were no condition, then each warp would begin a copy operation for the same destination slot, which would be redundant.

> <em><strong>Some intuition for why we use the tail index instead of the token index to do this partitioning:</strong></em><strong> </strong>the tail index increment counts which tokens are actually moved, while the token index is contiguous with regards to the input tensor, and contains tokens which are not routed to this rank. So if we want to balance the number of items a warp has to copy, it makes more sense to partition by the “actually moved” tokens than the global token count.

- All warps in the warp groups are tightly synchronised and are working on chunks of a single token vector, and all prepare one coalesced access for the token row, but we do not want all the warps to start a copy simultaneously, because this requires more synchronisation. One warp in the warp group is chosen to copy one token’s chunks over the hidden dimension, and it copies each chunk for a series of tail indices since the previous warp copy.

- The remaining code performs the actual copy of the data to the receiver buffer by the chosen warp into the respective buffer spaces for each component. There is one more important thing to look at here: `UNROLLED_WARP_COPY` which <em>actually</em> does the <em>actual</em> copy (finally!)

##### `UNROLLED_WARP_COPY`

```c
#define UNROLLED_WARP_COPY(UNROLL_FACTOR, LANE_ID, N, DST, SRC, LD_FUNC, ST_FUNC)                                                     \\
    {                                                                                                                                 \\
        constexpr int kLoopStride = 32 * (UNROLL_FACTOR);                                                                             \\
        typename std::remove_reference<decltype(LD_FUNC((SRC) + 0))>::type unrolled_values[(UNROLL_FACTOR)];                          \\
        auto __src = (SRC);                                                                                                           \\
        auto __dst = (DST);                                                                                                           \\
        for (int __i = (LANE_ID); __i < ((N) / kLoopStride) * kLoopStride; __i += kLoopStride) {                                      \\
            _Pragma("unroll") for (int __j = 0; __j < (UNROLL_FACTOR); ++__j) unrolled_values[__j] = LD_FUNC(__src + __i + __j * 32); \\
            _Pragma("unroll") for (int __j = 0; __j < (UNROLL_FACTOR); ++__j) ST_FUNC(__dst + __i + __j * 32, unrolled_values[__j]);  \\
        }                                                                                                                             \\
        {                                                                                                                             \\
            int __i = ((N) / kLoopStride) * kLoopStride + (LANE_ID);                                                                  \\
            _Pragma("unroll") for (int __j = 0; __j < (UNROLL_FACTOR); ++__j) {                                                       \\
                if (__i + __j * 32 < (N)) {                                                                                           \\
                    unrolled_values[__j] = LD_FUNC(__src + __i + __j * 32);                                                           \\
                }                                                                                                                     \\
            }                                                                                                                         \\
            _Pragma("unroll") for (int __j = 0; __j < (UNROLL_FACTOR); ++__j) {                                                       \\
                if (__i + __j * 32 < (N)) {                                                                                           \\
                    ST_FUNC(__dst + __i + __j * 32, unrolled_values[__j]);                                                            \\
                }                                                                                                                     \\
            }                                                                                                                         \\
        }                                                                                                                             \\
    }
```

I hate C++ sometimes.

Conceptually, what this is doing is a `memcpy` across all threads in the warp. On the surface, it just copies a number of elements from source `SRC` to destination `DST` using a load operation `LD_FUNC` and a store operation `ST_FUNC` . The `LANE_ID` is the thread of the warp that calls this function within the chosen warp that does the copy from the main loop.

So, there are 32 threads in a warp, we have a fixed `UNROLL_FACTOR` and a the stride over which each warp copies is 32 (because there are 32 threads, so in the first instance the warp can copy 32 elements (0 to 31) and then in the next instance (32 to 63)

```
thread   0  1  2  3  ... 31
indices  0  1  2  3  ... 31
		 32 33 34 35 ... 63
		 64 65 66 67 ... 95	 
         ...
```

In practice we do this in mini-sub-chunks of `int4` elements, so it doesn’t exactly map to token indices, but tiny vectorised 8 element chunks of BF16 elements in the hidden vector.

The <em>unrolling</em> behaviour means that we <em>load</em> a certain number of values per thread, store them in thread registers, and then do an <em>unrolled</em> <em>store.</em> That means instead of doing:

```
ld -> st -> ld -> st -> ld -> st
```

We are doing:

```
ld -> ld -> ld -> st -> st -> st
```

This makes the loads and stores able to do a coalesced copy, more efficient than copying individual elements.

The `_Pragma` unroll is just a pragma for an in-line for loop:

```
#pragma unroll
for (int __j = 0; __j < (UNROLL_FACTOR); ++__j) {
    ...
}
```

Where `_Pragma` is some horrible syntax for shoving a `pragma` into a C++ macro (because the `#pragma` syntax cannot be used inside a macro, since `#pragma` is a preprocessor directive, like `#include`, it gets executed before macro expansion happens).

I’m mostly ignoring the last two `“unroll”` lines here, what they are doing is getting and storing any elements left over after all the warps have finished on the unrolled multiple of the strides up to the unroll factor. This does an unrolled copy on the remainder of elements.

The next thing worth looking at is what instructions they use to perform the load and the store in the copy operation:

##### The `__ldg` operation

`__ldg` : This is a CUDA intrinsic load operation that means “read-only load from global memory” - meaning the hint is that the data will not be modified for the duration of the kernel. Which means that it <em>does not need to incur coherency checks,</em> because I the user have told the hardware that I do not intend to write this data again. That means the data loaded can be “freely” evicted from caches to be replaced by other data, reducing pressure on the L2/L1 caches.



##### The `st_na_global` instruction

`st_na_global` : This is <strong>store, no-allocate, into global memory (symmetric shared memory)</strong> but there is more to this one…

> <em><strong>PTX</strong></em>
> 
> ```
> #ifndef DISABLE_AGGRESSIVE_PTX_INSTRS
> #define ST_NA_FUNC "st.global.L1::no_allocate"
> #else
> #define ST_NA_FUNC "st.global"
> #endif
> ```
> 
> So if we enable Deepseek’s trademark “aggressive PTX instructions”, we get a different command:
> 
> - `st.global.L1::no_allocate` Store to global memory but don’t allocate to the L1 cache.
> 
> - `st.global` Store to global memory (no specific allocation directive) - this is mostly used for older architectures.
> 
> For one, since we are writing to a different rank, so we are not really interested in caching that data in this ranks L1 cache for a read-only, which may result in cache-thrashing / evicting potentially useful data before it is used resulting in low cache hit rates.
> 
> Even where we are not writing to a different rank, if the data is going to be used by a different kernel launch at a later point in time on the same device, if there is sufficient work to be done in between then and now for this SM, it makes sense to reserve the L1 for useful data for the current workload and offload this data directly back to HBM.

##### Barrier synchronisation

Finally, we increment the token indices within the loop to handle the while loop.

There is the final bit after the for loop is complete:

```
asm volatile("bar.sync %0, %1;" ::"r"(responsible_rank), "r"(num_threads_per_rank));
if (send_warp_id_in_rank == 0 and elect_one_sync())
    st_release_sys_global(channel_tail_idx.buffer(), cached_channel_tail_idx);
```

- First, a barrier synchronisation for all the threads for this rank. This is a destination-rank-local synchronisation for all the threads (all the warps) in the block concerned with sending to the rank that this warp-group is for. This is to ensure that every warp is done processing its chunk of data in the outer loop iteration, and all writes are complete.

- Now the “control” thread (one thread in the control warp) does the PTX instruction `st.release.sys.global`

> <em><strong>PTX</strong></em>
> 
> ```
> # st = Store
> # release = make all global writes before this write visible.
> # sys = system scope
> # global = into global memory
> # val = value (here, the final cached tail index)
> ```
> 
> Release semantics intend to make prior data writes visible to the relevant rank’s warp-groups consuming this data. The receiver can call an `acquire` instruction to acknowledge this signal, which is, in a sense, confirmation that all data has been written. We are guaranteeing that all reads after an acquire can see all writes before the release.
> 
> And with this, we update the tail index in the receive buffer to its latest position.

#### Receiver branch

The receiver does a lot of similar things to the sender, but in reverse. I won’t go into the same level detail as for the sender, because the fundamentals of the kernel have been captured already.

Recall that even SMs are dedicated to sending, and odd SMs are dedicated to receiving, each with dedicated warp groups for sending to specific ranks and working on tokens for coalesced copies. So, the receiving is happening at the same time as the sending, with the ring buffer in between managing data transfer.

The ring buffer exists in the receiver’s global symmetric memory partition (which means it is also visible to the sender for direct access, as we saw with the sender kernel)

##### Setup for the receiver

```c
if !(is_sender) {  // in source this is just "else {"
  
  // Workers for receiving and copying into buffer
  constexpr int num_recv_warps = kNumThreads / 32;
  constexpr int num_recv_warps_per_rank = num_recv_warps / kNumRanks;
  const auto recv_thread_id = thread_id;
  const auto recv_thread_id_in_rank = recv_thread_id % num_threads_per_rank;
  const auto recv_warp_id_in_rank = recv_thread_id_in_rank / 32;
```

Here, the kernel determines for a thread how many receive warps per block, how those warps are partitioned over ranks, and grabs the current thread ID and the warp IDs, the same as for the sender.

```c
// Calculate offset first
auto rank_prefix_matrix = static_cast<int*>(buffer_ptrs[rank]);
int rank_offset = responsible_rank > 0 ? rank_prefix_matrix[(responsible_rank - 1) * kNumRanks + rank] : 0;
```

Then we calculate the rank offset for the data this receiver warp-group works on, based on the rank the data came from. Remember the `rank_prefix_matrix` ?

> A matrix of offset of source rank to destination rank and the cumulative number of tokens sent between each.

```c
// Receive channel offset
int total_offset, num_tokens_to_recv;
if (elect_one_sync()) {
	  while ((total_offset = ld_volatile_global(channel_start_offset.buffer())) == 0)
	      ;
	  while ((num_tokens_to_recv = ld_volatile_global(channel_end_offset.buffer())) == 0)
	      ;
	  total_offset = -total_offset - 1, num_tokens_to_recv = -num_tokens_to_recv - 1;
	  if (recv_warp_id_in_rank == 0)
	      recv_channel_offset[responsible_rank * num_channels + responsible_channel] = total_offset;
	  num_tokens_to_recv -= total_offset;
}
total_offset = __shfl_sync(0xffffffff, total_offset, 0);
total_offset += rank_offset;
num_tokens_to_recv = __shfl_sync(0xffffffff, num_tokens_to_recv, 0);
```

Next, the receiver warp-group loads the channel start offset and channel end offset that were stored using the `channel_prefix_matrix` when preparing the kernel. The receiver waits until those offsets are non-zero before handling them. The while loops above means the thread is implicitly waiting until there is an offset and there are tokens to receive.

> <em>Throughout these kernels, the authors use negative indexing to determine what data is meaningful and what is not. “0” indicates an unallocated or unused value, and the values are encoded starting from -1 using negatives. I’m still not sure why they have to do this as opposed to using positives offset by 1, but its worth pointing out.</em>

There are a few funky bits here worth explaining:

##### The offsets

The total offset is determined from the `channel_start_offset` written by the sender, and the `num_tokens_to_recv` is determined by the `channel_end_offset`

The `recv_channel_offset` stores, for <em>the current channel</em>, the offset created for access by the receiver in this channel by the source rank.

###### The instruction `ld_volatile_global`

> <em><strong>PTX</strong></em>
> 
> ```
> ld.volatile.global.s32 ret, [ptr]
> 
> # ld = Load
> # volatile = Compiler should not cache value in optimisations.
> # global = From global/symmetric memory
> # s32 = data type (int32) 
> ```
> 
> Which is essentially used as a repeatedly called read-until-valid, until there is useful data in the channel offset allocations stored in symmetric memory.

###### The `__shfl_sync`

`__shfl_sync` is a warp level intrinsic operation:

- This hex value (`0xffffffff`) is a 32-bit bitmask (maps to 32 binary ones)

- The above computation of the total offset is only done by one thread in the warp, and the other warps need to know those values to proceed.

- So the bit-mask is like a broadcast signal to all other threads in the warp to receive `total_offset` and `num_tokens_to_recv` before the offset is incremented by the rank offset for all the tokens received on this rank.

##### Shared tail indices for different warps

Next,

```
  // Shared tail indices for different warps
  __shared__ volatile int shared_channel_tail_idx[kNumRanks];
```

`__shared__` refers to <em>GPU shared memory</em> (not global memory) - as in a partition of the L1 cache that is visible to all threads in the same warp-group (or CTA) but not visible to other warps or devices.

This will read the `channel_tail_idx` which is in the ring buffer in the global memory of this receiver device into its L1 shared memory for it to be visible to all threads in the warp group.

Later on, when the tail index is updated, this avoid it needing to be read and written from global memory.

##### Outer loop

Then, the kernel performs the <strong>outer</strong> loop for the receiver:

```

auto start_time = clock64();
int cached_channel_head_idx = 0, cached_channel_tail_idx = 0;
while (num_tokens_to_recv > 0) {
    // NOTES: unlike the sender, the receiver must ensure that the tail indices hold by different warps are the same
    while (recv_thread_id_in_rank == 0) {
        cached_channel_tail_idx = ld_acquire_sys_global(channel_tail_idx.buffer());

        // Ready to copy
        if (cached_channel_head_idx != cached_channel_tail_idx) {
            shared_channel_tail_idx[responsible_rank] = cached_channel_tail_idx;
            break;
        }

        // Timeout check
        if (clock64() - start_time > NUM_TIMEOUT_CYCLES) {
            printf("DeepEP timeout for dispatch receivers, rank %d, responsible_channel = %d, tokens remained: %d\\n",
                   rank,
                   responsible_channel,
                   num_tokens_to_recv);
            trap();
        }
    }

    // Synchronize queue tail
    asm volatile("bar.sync %0, %1;" ::"r"(responsible_rank), "r"(num_threads_per_rank));
    cached_channel_tail_idx = shared_channel_tail_idx[responsible_rank];

```

The receiver end will load data, but first one elected thread will check for the tail index:

- `acquire_sys_global` is the acknowledgement for the previous `release` command. The `release` confirmed that all data the sender needed to send has completed sending and is visible to receiving threads.

- Once the synchronised final tail index is acquired, the receiver will start to copy once the buffer is full (i.e., head index = tail index in the ring buffer)

- Finally, we synchronise the threads across warp-groups receiving from this rank, and set the tail index in shared memory on the receiver device, which should be the same and visible for all threads.

##### Inner loop

```
 // Copy data
int num_recv_tokens = cached_channel_tail_idx - cached_channel_head_idx;
for (int chunk_idx = recv_warp_id_in_rank; chunk_idx < num_recv_tokens; chunk_idx += num_recv_warps_per_rank) {
    int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
    auto shifted_buffer_x_int4 = channel_x_buffers.buffer() + token_idx_in_buffer * hidden_int4;
    auto shifted_recv_x_int4 = recv_x + static_cast<int64_t>(total_offset + chunk_idx) * hidden_int4;
#ifndef DISABLE_SM90_FEATURES
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        tma_store_wait<0>();
        if (elect_one_sync()) {
            tma_load_1d(tma_buffer, shifted_buffer_x_int4 + i * half_hidden_int4, tma_mbarrier, half_hidden_bytes);
            mbarrier_arrive_and_expect_tx(tma_mbarrier, half_hidden_bytes);
            mbarrier_wait(tma_mbarrier, tma_phase);
            tma_store_1d(tma_buffer, shifted_recv_x_int4 + i * half_hidden_int4, half_hidden_bytes, false);
        }
    }
    __syncwarp();
#else
    UNROLLED_WARP_COPY(5, lane_id, hidden_int4, shifted_recv_x_int4, shifted_buffer_x_int4, ld_nc_global, st_na_global);
#endif
}

// Copy `src_idx`
#pragma unroll 4
for (int chunk_idx = cached_channel_head_idx + recv_thread_id_in_rank; chunk_idx < cached_channel_tail_idx;
     chunk_idx += 32 * num_recv_warps_per_rank)
    recv_src_idx[total_offset + chunk_idx - cached_channel_head_idx] =
        ld_nc_global(channel_src_idx_buffers.buffer() + chunk_idx % num_recv_buffer_tokens);

// Copy `topk_idx` and `topk_weights`
#pragma unroll 4
for (int idx = recv_thread_id_in_rank; idx < num_recv_tokens * num_topk; idx += 32 * num_recv_warps_per_rank) {
    int chunk_idx = idx / num_topk, token_topk_idx = idx % num_topk;
    int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
    auto recv_idx = static_cast<int64_t>(total_offset + chunk_idx) * num_topk + token_topk_idx;
    auto buffer_idx = token_idx_in_buffer * num_topk + token_topk_idx;
    recv_topk_idx[recv_idx] = ld_nc_global(channel_topk_idx_buffers.buffer() + buffer_idx);
    recv_topk_weights[recv_idx] = ld_nc_global(channel_topk_weights_buffers.buffer() + buffer_idx);
}

// Copy `x_scales`
#pragma unroll 4
for (int i = recv_thread_id_in_rank; i < num_recv_tokens * num_scales; i += 32 * num_recv_warps_per_rank) {
    int chunk_idx = i / num_scales, scales_idx = i % num_scales;
    int token_idx_in_buffer = (cached_channel_head_idx + chunk_idx) % num_recv_buffer_tokens;
    recv_x_scales[static_cast<int64_t>(total_offset + chunk_idx) * num_scales + scales_idx] =
        ld_nc_global(channel_x_scales_buffers.buffer() + token_idx_in_buffer * num_scales + scales_idx);
}

// Move queue
cached_channel_head_idx += num_recv_tokens;
total_offset += num_recv_tokens;
asm volatile("bar.sync %0, %1;" ::"r"(responsible_rank), "r"(num_threads_per_rank));
if (recv_warp_id_in_rank == num_recv_warps_per_rank - 1 and elect_one_sync())
    st_relaxed_sys_global(channel_head_idx.buffer(), cached_channel_head_idx);

// Exit
num_tokens_to_recv -= num_recv_tokens;
```

A lot of loops. The job of all these loops is to copy data from the ring buffer on the receive side into the contiguous output space that is later read by the output (`recv_x*`). Most of the features here should be familiar to us by now, but there are a few noteworthy weirdnesses that I’ll talk about.

##### TMA Copy

```
#pragma unroll
for (int i = 0; i < 2; ++i) {
    tma_store_wait<0>();
    if (elect_one_sync()) {
        tma_load_1d(tma_buffer, shifted_buffer_x_int4 + i * half_hidden_int4, tma_mbarrier, half_hidden_bytes);
        mbarrier_arrive_and_expect_tx(tma_mbarrier, half_hidden_bytes);
        mbarrier_wait(tma_mbarrier, tma_phase);
        tma_store_1d(tma_buffer, shifted_recv_x_int4 + i * half_hidden_int4, half_hidden_bytes, false);
    }
}
__syncwarp();
```

- The reason for breaking this into two steps is that we transfer half of the hidden dimension vector into local shared memory at once. This is to ensure we are transferring a large enough contiguous block that fits into the per-warp TMA size `kNumTMABytesPerWarp` .

- The `tma_store_wait` is a helper to wait on any prior TMA operations for this warp’s buffer to be complete.

- One lane in the warp issues the TMA command. We have seen this pattern before, elect one thread to avoid control logic congesting the TMA with messages.

- Perform the load: load the data for this warp from the relevant chunk in the ring buffer in global memory into shared memory with a high speed bulk transfer using the TMA.

- The barrier semantics are waiting for the TMA to signal completion of transfer.

- Perform the store: Move the data by bulk transfer to global memory where the `recv_x` pointer is currently offset to.

This is faster than the alternative `UNROLLED_WARP_COPY` that we expanded on earlier, because instead of all threads in a warp synchronising to do load and store operations over smaller chunks with more unrolling, we are doing larger bulk transfers controlled by a single thread using the TMA.

##### The undefined PTX instruction

> <em><strong>PTX</strong></em>  
> This does two different things depending on if we let DeepEP use aggressive PTX instructions:
> 
> ```
> #ifndef DISABLE_AGGRESSIVE_PTX_INSTRS
> #define LD_NC_FUNC "ld.global.nc.L1::no_allocate.L2::256B"
> #else
> #define LD_NC_FUNC "ld.volatile.global"
> #endif
> ```
> 
> Firstly, `ld.volatile.global` is just a volatile load from global memory (i.e., do not cache in registers and always reissue the load every time this instruction is called), which is a safe instruction that guarantees the load from global memory to not unnecessarily cache any loads in registers.
> 
> Then,
> 
> ```
> ld.global.nc.L1::no_allocate.L2::256B 
> 
> #ld = Load
> #global = From global memory
> #nc = **Non-coherently
> #L1::no_allocate = Do not allocate in L1
> #L2::256B = Prefetch a 256-byte sector to load into L2** (OR global memory)
> ```
> 
> This means, do a <strong>load</strong> from global memory <strong>without coherency checks</strong> and do not allocate in L1, and send a prefetch hint for a 256B chunk to L2.
> 
> Lets discuss this second instruction a bit more:
> 
> The intention of it is to be good for streaming large chunks of data at once. Since the `num_recv_tokens` is generally larger than the send buffer size, the receiver can use this L2 hint to help optimise streaming data into the “output” contiguous tensor in global memory (`recv_x`).
> 
> Global loads will generally always go through the L2 cache. This cache hint is for the load from the ring buffer in global memory.
> 
> It will load data from global memory and signal to the L2 to prefetch 256B for every cache-miss in L2. That is to say, <em>preparing</em> this much space in the L2 will reduce the likelihood of a cache miss, and induce faster contiguous reads from global memory if it has this pre-allocated space in L2.
> 
> Setting a non-coherency hint comes with the implicit guarantee that this data won’t be reused by the SM, and since this is the case, the instruction “promises” it won’t write this data again. Hence, it can force the hardware to bypass coherency checks for this data, and request to avoid caching it in SM shared memory (L1). They explain why they think this is so useful for performance in the README <a href="#ref-1">[1]</a>:
> 
> <em>“The PTX modifier .nc indicates that a non-coherent cache is used. But the correctness is tested to be guaranteed with .L1::no\_allocate on Hopper architectures, and performance will be much better. The reason we guess may be: the non-coherent cache is unified with L1, and the L1 modifier is not just a hint but a strong option, so that the correctness can be guaranteed by no dirty data in L1.</em>
> 
> <em>Initially, because NVCC could not automatically unroll volatile read PTX, we tried using \_\_ldg (i.e., </em><em>ld.nc</em><em>). Even compared to manually unrolled volatile reads, it was significantly faster (likely due to additional compiler optimizations). However, the results could be incorrect or dirty. After consulting the PTX documentation, we discovered that L1 and non-coherent cache are unified on Hopper architectures. We speculated that .L1::no\_allocate might resolve the issue, leading to this discovery.”</em>
> 
> Some interpretations on this:
> 
> - The “non-coherent cache” is the “read-only” cache on an SM which exists for storing data that is not modified for the kernel’s runtime which on Hopper+ is unified with the L1.
> 
> - The `__ldg` call they refer to is used (<em>load from global space to the non-coherent cache</em>) earlier on the sender side to load data from global memory when loading the token data on the sender rank. In that case we <em>are</em> loading the data into this read only memory with the L1 and guaranteeing it does not need to incur coherency checks.
> 
> - Without the L1 modifier, since the non-coherent cache on a Hopper+ GPU is unified with the L1 cache, the load could hit whatever is in the L1 cache. So if we hit a cache line in L1 with dirty data, trying to load some data that was stored with the `nc` flag, the hardware doesn’t invalidate the cache line we hit because there is no coherency check, and we might load some incorrect data.
> 
> - They observed that when they used the flag to not allocate in L1, that the possibility of hitting stale data went away, hence the hypothesis that it is related to the unified NC/L1 cache on newer GPU architectures.
> 
> So we are <em>not caching in L1</em> to ensure no cache coherency issues, but we <em>are </em>using the `nc` flag. But wait… The L2 <em>is required to be</em> coherent across SMs and other devices. So, if that is the case, why do we use the `nc` flag at all?
> 
> This is kind of where the absurdity of this instruction comes from - they are using the compiler benefits of using the `nc` flag because it can optimise loads better and provide more performance, even though it is <strong>intended</strong> to be used with the non-coherent cache. It signals something specific about the load even when writing to the L2, that allows for it to load more efficiently and bypass some checks that would otherwise happen: You can find a discussion saying a similar thing on this DeepEP issue: <a href="#ref-5">[5]</a>
> 
> Coupled with the 256B prefetch, and less cache misses on L2, this makes the streaming behaviour of this copy from the global memory ring buffer to the contiguous receive tensor very fast.

For the `ld.global.nc` instruction - similar to `st_na_global` on the sender side, the `no_allocate` means we won’t end up thrashing the L1 with data it doesn’t need to load again.

This instruction is used when not using TMA for copying the `recv_x` data, and when copying data to all the other complete contiguous outputs `recv_topk_idx`, `recv_topk_weights`, `recv_x_scales` . Its purpose is to access the data from the ring buffer (read <strong>once</strong>) and move that data into `recv_*` allocation in global memory.

#### ⏩ TL;DR

Dispatch is the all-to-all phase <em>before</em> the expert computation. Groups of token activations live on a given rank due to the data parallel split in the MoE module. These tokens need to be routed to other ranks where their chosen top-K experts' parameters live. The dispatch kernel:

- Forms organised communication channels between pairs of a limited number of GPU SMs, from each token on its source rank to each destination rank that needs to process that token

- Uses a ring buffer implementation in a symmetric memory space (i.e., enables direct GPU-GPU communication over NVLink) that lives on the receiving ranks.

- This buffer is filled with token hidden state data by the sender SM and emptied by the receiver SM on each rank in a given channel, tracking per-rank and per-channel stats along the way which exist in metadata buffers in symmetric memory that are synchronised with the sender and used to access correct offsets of the data in the ring buffer.

- Uses some funky PTX instructions to expedite data transfers and forgo cache coherency checks where possible when they are made unnecessary by design.

- Optionally launches these kernels on a separate CUDA stream to the default compute stream to take advantage of asynchronicity.

### Combine

As in, the all-to-all communication to send processed tokens back to the device they originated from. The combine kernel regroups the per-token expert results and fuses the application of the gating function weights to the processed tokens: this is an element-wise application of the top-K weights for the chosen experts for a given token to the result of each K expert computations for that token, and the reduction of the K expert results for a given token.

The combine kernel:

1. Does an all-to-all combine send. It packs the computed token-row back into per-peer send buffers using the reverse scatter map generated by the receive side of the dispatch kernel and transmits it.

2. On the original device for that token, the expert result is written into the correct slot for that token.

3. On the original device, the weighted sum over the K expert results is computed to produce the final token output.

4. Results in a final contiguous block to return back for next stage in the model.

A lot of the details for the combine kernel are the same as the dispatch kernel. The `handle` metadata that the dispatch produces to map rank to rank for sender to destination and rank to channel for both a source and destination rank is now reused by the combine kernel to do a “reverse dispatch” back to the sender ranks and place tokens back in the order they came from on that rank.

For this reason, when discussing the combine kernel, I’ll isolate a few key aspects of it and ignore some of the finer details rather than walking through the whole thing mapping all the metadata offset buffers .

#### Launch and setup

```
__global__ void __launch_bounds__(kNumThreads, 1) combine(dtype_t* recv_x,
                                                          float* recv_topk_weights,
                                                          const dtype_t* x,
                                                          const float* topk_weights,
                                                          const dtype_t* bias_0,
                                                          const dtype_t* bias_1,
                                                          const int* src_idx,
                                                          const int* rank_prefix_matrix,
                                                          const int* channel_prefix_matrix,
                                                          int* send_head,
                                                          int num_tokens,
                                                          int num_recv_tokens,
                                                          int hidden,
                                                          int num_topk,
                                                          void** buffer_ptrs,
                                                          int rank,
                                                          int num_max_send_tokens,
                                                          int num_recv_buffer_tokens) 
 
```

The combine kernel uses the same 1D grid launch as the dispatch kernel, with even SMs dedicated to sending and odd SMs dedicated to receiving.

- For a given rank, `recv_x`, `recv_topk_weights` are the tokens that were received by the dispatch receiver and processed by the expert `grouped_mm` on this rank. They are now the <em>sender</em> tokens for the combine.

- `x` and `topk_weights` are the pointers to the “output” - the processed tokens received by the combine <em>receiver</em> (which is the same rank as the dispatch sender.

- Biases are optional extra biases that can be added to the computed output

- We’ve discussed the `rank_prefix` and `channel_prefix` - these are used by combine to map tokens back to the original ranks with the reverse-scatter.

Similar to the dispatch kernel, the kernels use a ring buffer implementation on the receiver end to pack data from the current rank into buffers visible over symmetric memory.

#### Sender branch

The sender code is overall doing a pretty similar thing to the dispatch sender. This is just the inner copy loop, I’ve excluded the offset handling.

```
#pragma unroll
for (int i = send_warp_id_in_rank; i < num_round_tokens; i += num_send_warps_per_rank) {
    // Get an empty slot
    int dst_slot_idx = (current_channel_tail_idx + i) % num_recv_buffer_tokens;

    // Copy data
    auto shifted_x_buffers = channel_x_buffers.buffer() + dst_slot_idx * hidden_int4;
    auto shifted_x = x_int4 + (token_idx + i) * hidden_int4;
    UNROLLED_WARP_COPY(4, lane_id, hidden_int4, shifted_x_buffers, shifted_x, ld_nc_global, st_na_global);

    // Send source index
    if (elect_one_sync())
        channel_src_idx_buffers[dst_slot_idx] = __ldg(src_idx + token_idx + i);

    // Send `topk_weights`
    if (num_topk > 0 and lane_id < num_topk)
        channel_topk_weights_buffers[dst_slot_idx * num_topk + lane_id] =
            __ldg(topk_weights + (token_idx + i) * num_topk + lane_id);
}
token_idx += num_round_tokens;
current_channel_tail_idx += num_round_tokens;

// Move tail index
asm volatile("bar.sync %0, %1;" ::"r"(send_rank_id), "r"(num_threads_per_rank));
if (send_warp_id_in_rank == 0 and elect_one_sync())
    st_release_sys_global(channel_tail_idx.buffer(), current_channel_tail_idx);
}
```

- Gets a free slot in the ring buffer

- Use `__ldg` to load from global memory.

- `UNROLLED_WARP_COPY` to do coalesced loads over the token vector.

- Local synchronisation before updating the tail index with release semantics.

#### Receiver branch

More interesting things happen on the receiver end (the original token source).

The receiver is not just copying data from the ring buffer to global memory, it is also doing a <strong>reduction,</strong> which in this case is a weighted sum over the results for a token which has been processed by multiple experts. The sum over all of these results is weighted by the `topk_weights` , so each token is contributed to by each expert that processed it based on the “level of relevance” that expert has for the token.

In the kernel, for a given warp group in a channel, one warp is used to move the queue head, and all the other warps perform the reduction.

```
if (thread_id < 32) {
    int* channel_head_idx_ptr = static_cast<int*>(buffer_ptrs[rank]) + responsible_channel * kNumRanks + lane_id;
    int* channel_tail_idx_ptr = channel_head_idx_ptr + num_channels * kNumRanks;

    // Queue head updater
    int last_head = 0;
    while (lane_id < kNumRanks) {
        // Check retired
        bool retired = true;
        #pragma unroll
        for (int i = 1; i < num_recv_warps; ++i)
            retired = retired and warp_retired[i];
        if (retired)
            break;

        // Update queue tail
        channel_tail_idx[lane_id] = ld_acquire_sys_global(channel_tail_idx_ptr);

        // Update minimum head
        int min_head = std::numeric_limits<int>::max();
        #pragma unroll
        for (int i = 1; i < num_recv_warps; ++i)
            if (not warp_retired[i])
                min_head = min(min_head, warp_channel_head_idx[i][lane_id]);
        if (min_head != std::numeric_limits<int>::max() and min_head > last_head)
            st_relaxed_sys_global(channel_head_idx_ptr, last_head = min_head);
    }
```

- Here, the first warp (thread\_id \< 32) updates the head index for the queue if the all warps are not “retired”, as in: finished moving data to global memory.

- Then we acquire the tail from the sender’s release to get the latest write information for the ring buffer.

- At this point, we only update the <em>minimum</em> head index out of all the warps in the group. This updates the head index in global memory with system level visibility for the sender, but we only want the sender to be aware of the head index incrementing to the position of the slowest warp, otherwise we risk the sender overwriting data that has not yet been read.

```
// Receivers
// Channel metadata
// All lanes will use data buffer, but only rank lane will use `head/tail/src_idx`
Buffer<int4> channel_x_buffers[kNumRanks];
Buffer<float> channel_topk_weights_buffers[kNumRanks];

// Calculate pointers by the specific layout
#pragma unroll
for (int i = 0; i < kNumRanks; ++i) {
    auto channel_rank_offset = responsible_channel * kNumRanks + i;
    auto num_channels_total = num_channels * kNumRanks;
    // `head_idx` & `tail_idx`: kNumChannels * kNumRanks * sizeof(int)
    auto ptr = reinterpret_cast<void*>(static_cast<int8_t*>(buffer_ptrs[rank]) + 2 * num_channels * kNumRanks * sizeof(int));

    // `x_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens * hidden_int4 * sizeof(int4)
    channel_x_buffers[i] = Buffer<int4>(ptr,
                                        num_channels_total * num_recv_buffer_tokens * hidden_int4,
                                        channel_rank_offset * num_recv_buffer_tokens * hidden_int4);

    // `src_idx_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens * sizeof(int)
    ptr = reinterpret_cast<void*>(static_cast<int8_t*>(ptr) + num_channels_total * num_recv_buffer_tokens * sizeof(int));

    // `topk_weights_buffers`: kNumChannels * kNumRanks * num_recv_buffer_tokens * num_topk * sizeof(float)
    channel_topk_weights_buffers[i] = Buffer<float>(
        ptr, num_channels_total * num_recv_buffer_tokens * num_topk, channel_rank_offset * num_recv_buffer_tokens * num_topk);
}

// The same tokens as the dispatch process
int token_start_idx, token_end_idx;
get_channel_task_range(num_recv_tokens, num_channels, responsible_channel, token_start_idx, token_end_idx);

```

The other warps continue to receive and reduce data.

Given a block on the receiver, that block will be on a given destination rank, and will be part of a given channel. Every source rank that produces tokens for that channel will write to warps in that block. Each sender that forms a channel with this receiver block will store to a different rank based offset in global (symmetric) memory, so the receiver loops through the ranks and `channel_x_buffers[i]` points into the per-channel, per-source rank offset in the ring buffer that is stored to by the source rank sender.

##### Reduction process

```
// Reduce data with pipeline
constexpr int kNumStages = 8;
EP_STATIC_ASSERT(kNumStages * 32 * sizeof(int4) <= kNumTMABytesPerWarp, "Invalid count");
#pragma unroll
for (int i = lane_id; i < hidden_int4; i += 32) {
    // Read bias
    // TODO: make it as a template
    int4 bias_0_value_int4 =
        bias_0_int4 != nullptr ? __ldg(bias_0_int4 + token_idx * hidden_int4 + i) : make_int4(0, 0, 0, 0);
    int4 bias_1_value_int4 =
        bias_1_int4 != nullptr ? __ldg(bias_1_int4 + token_idx * hidden_int4 + i) : make_int4(0, 0, 0, 0);

    // Read buffers
    int4 recv_value_int4[kNumRanks];
    #pragma unroll
    for (int j = 0; j < num_topk_ranks; ++j)
        recv_value_int4[j] = ld_nc_global(channel_x_buffers[topk_ranks[j]].buffer() + slot_indices[j] * hidden_int4 + i);

    // Reduce bias
    float values[kDtypePerInt4];
    auto bias_0_values = reinterpret_cast<const dtype_t*>(&bias_0_value_int4);
    auto bias_1_values = reinterpret_cast<const dtype_t*>(&bias_1_value_int4);
    #pragma unroll
    for (int j = 0; j < kDtypePerInt4; ++j)
        values[j] = static_cast<float>(bias_0_values[j]) + static_cast<float>(bias_1_values[j]);

    // Reduce all-to-all results
    #pragma unroll
    for (int j = 0; j < num_topk_ranks; ++j) {
        auto recv_value_dtypes = reinterpret_cast<const dtype_t*>(&recv_value_int4[j]);
        #pragma unroll
        for (int k = 0; k < kDtypePerInt4; ++k)
            values[k] += static_cast<float>(recv_value_dtypes[k]);
    }

    // Cast back to `dtype_t`
    int4 out_int4;
    auto out_dtypes = reinterpret_cast<dtype_t*>(&out_int4);
    #pragma unroll
    for (int j = 0; j < kDtypePerInt4; ++j)
        out_dtypes[j] = static_cast<dtype_t>(values[j]);
```

This code is inside the inner loop for the reduction for one token given this destination rank and one channel.

- A warp processes the hidden dimension in `int4` chunks

- Load the corresponding other-expert chunk for this token: `ld_nc_global(channel_x_buffers[topk_ranks[j]].buffer()` - again we are using the fancy non-coherent load into L2, we are not going to write this intermediate again, it will only be used for the sum. The `slot_indices` will slice into the offset for the given rank and the `hidden_int4` will slice into the current chunk for the lane doing the reduction.

- Then we add the loaded other-expert values to the token chunk on the current channel, the accumulation is done with a static cast to float. Note that this is done after the `reinterpret_cast` to “view” the int4 as the original data type of the input tensor (which is also a floating point, float8 or bfloat16, making the cast safe).

Then, reduce the `topk_weights` :

```
// Reduce `topk_weights`
if (lane_id < num_topk) {
    float value = 0;
    #pragma unroll
    for (int i = 0; i < num_topk_ranks; ++i)
        value += ld_nc_global(channel_topk_weights_buffers[topk_ranks[i]].buffer() + slot_indices[i] * num_topk + lane_id);
    recv_topk_weights[token_idx * num_topk + lane_id] = value;
}

// Update head
if (lane_id < kNumRanks)
    warp_channel_head_idx[recv_warp_id][lane_id] = (expected_head < 0) ? -expected_head - 1 : expected_head + 1;
```

This isn’t really a “reduction” of the top-K weights, it just reconstructs the `[tokens, K]` tensor for the output, an example:

```
Say top_k = 3

For token 0:
top_k_weights = [0.5, 0.25, 0.25]

rank 0 experts {0,1} - top_k_weights_buffers = [0.5, 0.25, 0.0]
rank 1 experts {2} - top_k_weights_buffers = [0.0, 0.25, 0.25]

Each of the 3 num_topk threads is concerned with a specific top_k position

thread 0 writes 0.5 into position 0 for token 0
thread 1 writes 0.25 into position 1 for token 1
thread 2 writes 0.25 into position 2 for token 2

resulting in `recv_topk_weights` for token 0 = [0.5, 0.25, 0.25]
```

And thats pretty much it!

Once all warps have retired, all of the received tokens on the expert ranks are now on the rank they were originally supposed to be on, and we can continue to the adding the shared expert results (which don’t require this all-to-all) and adding the residual connection.

#### ⏩ TL;DR

Combine is the all-to-all phase <em>after</em> the expert computation. Activations for tokens produced by experts on many ranks need to be reduce-scattered back to their origin rank and put back in sequence order. The combine kernel:

- Like the dispatch, forms organised communication channels between pairs of a limited number of GPU SMs, from multiple destination ranks to a given source rank.

- Like the dispatch, uses a ring buffer implementation in a symmetric memory space that lives on the receiving ranks.

- The combine kernel performs a per-rank reduction of (<em>already</em> <em>locally</em> <em>reduced</em>) activations produced by the experts over all ranks into the ring buffer on the receiving source rank.

- The source rank uses the metadata stored by the dispatch kernel about the order of dispatch for a given source and the token offsets to pack tokens back into contiguous buffer according to their original order.

- Like the dispatch, uses some funky PTX instructions to expedite data transfers and forgo cache coherency checks where possible.

- Optionally launches these kernels on a separate CUDA stream to the default compute stream to take advantage of asynchronicity.

### Backwards Pass

A short note on the backwards implementation of the kernels: the backwards pass for the combine phase requires calling the dispatch kernel, and the backward pass for the dispatch phase, requires calling the combine kernel.

Note that the DeepEP kernels don’t involve any weight gradient computations because they don’t perform any computation except for the rank-based reduction of the produced activations from the experts. No parameters are stored in these intermediate phases between (in reverse) the shared experts/residual connection and the expert computation, and the expert computation and the router module.

The objective of the kernels during backpropagation is to route the correct token gradients from a given rank (the original rank) to the rank on which those tokens were processed by their respective experts, and then route the gradients with respect to the activations produced by backpropagating through the expert module back to the source rank where they were produced. This explains why we need to call the dispatch where the combine is called in the forwards pass and the combine where the dispatch is called.

### Asynchronous communication

This isn’t as straightforward as it seems. While it is straightforward to turn the `async_finish` flag on and get an event handle to wait on in PyTorch, actually maximising the use of asynchronous execution requires more work on the model side, because it requires effectively pipelining some other compute while the dispatch and combine complete.

Turning the async mode on in an initial implementation of the DeepEP kernels into the TorchTitan MoE implementation resulted in worse overall performance. Why? Most likely because this just introduces an asynchronous process into the pre-existing synchronous implementation, and we just wait on the asynchronous process to complete before continuing, incurring the same cost as doing it synchronously, but with additional metadata and event management overhead. In order to benefit from async kernels, we also need to implement processes to utilise the dispatch processing time for other useful compute.

Asynchronous processing is supported by enabling the communication kernels to run on a separate CUDA stream to the compute. If this isn’t enabled, the operation effectively becomes blocking. When running on a different CUDA stream, there is no global barrier at MoE boundaries, only at a per-token level. As the kernels run on a separate stream, we can use some of the Python exposed event handling APIs available in DeepEP and PyTorch’s CUDA stream manager <a href="#ref-6">[6]</a> to asynchronously execute compute and comms.

<figure>

![image-20251118-140026.png](image-20251118-140026.png)

<figcaption>An example of asynchronous compute and comms streams for an inference pre-fill stage (using the same HT path as training), from LMSys - Large Scale EP <a href="#ref-7">[7]</a></figcaption>
</figure>



### Internode communication and IBGDA

GPUs inside a node communicate over NVLink / NVSwitch, which is optimised for high bandwidth device-to-device communication. Things are a bit blurrier across nodes, where nodes may be connected through InfiniBand (IB) NICs or Ethernet NICs and the way to access memory through these is using remote-direct memory access (RDMA).

NVSHMEM supports internode communication with the same API as intranode. DeepEP implements internode comms in a separate kernel to intranode comms to handle the Infiniband/Ethernet RDMA setup. NVSHMEM maps symmetric memory puts and gets to RDMA read/write/atomic operations, and when enabled, can use <strong>IBGDA (InfiniBand GPU-Direct Async)</strong> <a href="#ref-8">[8]</a> which is GPU initiated RDMA.

<figure>

![image-20251127-124642.png](image-20251127-124642.png)

<figcaption>Internode communication with the host proxy NVIDIA, Figure 1 <a href="#ref-8">[8]</a></figcaption>
</figure>

To give some context, before IBGDA, NVSHMEM used a proxy thread on CPU to manage communication, where when a CUDA kernel calls an NVSHMEM operation for internode comms, NVSHMEM writes a descriptor to the proxy buffer on host memory and the proxy thread detects the work descriptor and initiates the network operation. Then, the proxy thread has to do a bunch of operations interacting with the InifiniBand “host channel adapter”, initiate the transfers, notify the GPU the operation is complete, and the GPU then polls the corresponding memory for the status of the request. This actually works reasonably well for bulk data transfers, but the two main issues are that (1) CPU cycles are consumed by the proxy thread (2) Fine grained transfers cannot reach peak NIC throughput, even though modern NICs are pretty fast, the CPU proxy thread’s processing rate creates a bottleneck.

Point 2 is pretty important here, because we have unbalanced, sparse data transfers bouncing around from device to device over multiple nodes with our token-expert dispatch and combine.

<figure>

![image-20251127-124818.png](image-20251127-124818.png)

<figcaption>IBGDA internode communication NVIDIA, Figure 2 <a href="#ref-8">[8]</a></figcaption>
</figure>

When IBGDA is enabled, internode communication goes directly from the SM within kernel runtime to a buffer on GPU memory, the SM writes directly to NIC registers and the NIC reads the required buffers in GPU memory and then transfers the data directly to the remote node. The NIC can then notify the GPU that the network operation is complete by writing to the on-GPU memory buffer through GPUDirect RDMA.

### Asymmetric domain forwarding and the inter-node kernels

#### Asymmetric domain forwarding

For multi-node traffic there will be bandwidth-mismatched domains on any given access from a given rank for experts on other ranks, as those ranks may require access through the fast NVLink domain, or the slower RDMA internode domain.

Asymmetric domain forwarding addresses this imbalance by forwarding all data (i.e., all of the data needed for all of the experts, for all of the GPUs on that node) from one node directly to another node and delegating the task of forwarding fine-grained token-experts to a device on that node which can use NVLink fast bandwidth to perform the remaining communication. I understand the idea as instead of creating more channels of communication over slower internode bandwidth, offset some of the work to smaller NVLink transfers within a node, in order to saturate the bandwidth of both domains.

#### Differences in the inter-node kernels

The inter-node kernels creates a “hierarchical” all-to-all - where we add an additional level of rank management by grouping ranks by node. The purpose of this is to do the asymmetric domain forwarding previously discussed.

```
rdma_rank = rank / NUM_MAX_NVL_PEERS;
nvl_rank  = rank % NUM_MAX_NVL_PEERS;
```

They create a pipeline which forwards data from the origin rank to an RDMA staging region before sending it into an NVLink domain on another node.

In the inter-node kernels, there is the concept of an `AsymBuffer` and a `SymBuffer`, counterparts to the `Buffer` object for NVLink-only kernels:

- `SymBuffer` : Symmetric buffer layout for the RDMA domain, where memory is symmetric across nodes. This contains per-channel arrays for metadata.

- `AsymBuffer` : “asymmetric” meaning the buffer manages the same ring, but two ranks see different address mappings for the data (there is some complicated management for this that I haven’t fully understood)

```
auto nvl_send_num_tokens_per_rank = AsymBuffer<int>(nvl_send_buffer, kNumRDMARanks, NUM_MAX_NVL_PEERS);
```

Note that one key difference is that the inter-node communications will not do direct GPU-to-GPU across all nodes like the kernels which remain within a single NVLink domain. Regardless of GPU-direct communication, <em>num\_gpus</em><em><sup>2</sup></em><em> </em>paths will be congested and suffer from latency issues with more bandwidth mismatched paths.

Instead, each node has `NUM_MAX_NVL_PEERS` (see node-limited routing). GPUs on a node will treat ranks on another node as <strong>one</strong> RDMA rank.

RDMA senders can push data into symmetric buffers which are shared amongst devices in a rank, and then push the chunks to symmetric buffers on other nodes. An NVSHMEM IBGDA put to move data directly device to device looks like this:

```c
if (dst_rdma_rank != rdma_rank) {
    nvshmemi_ibgda_put_nbi_warp<true>(reinterpret_cast<uint64_t>(rdma_channel_meta.recv_buffer(rdma_rank)),
                                      reinterpret_cast<uint64_t>(rdma_channel_meta.send_buffer(dst_rdma_rank)),
                                      sizeof(int) * (NUM_MAX_NVL_PEERS * 2 + 2),
                                      translate_dst_rdma_rank<kLowLatencyMode>(dst_rdma_rank, nvl_rank),
                                      channel_id,
                                      lane_id,
                                      0);
}
```

Receivers on a node handle chunks which come from other nodes by assigning special warps which do RDMA forwarding into the NVLink domain, which use the asymmetric buffer to map a given off-load buffer location to a local buffer location. This involves more clearly defining warp roles for branched warp scheduling:

```c
if (warp_role == WarpRole::kRDMAAndNVLForwarder)
		...
if (warp_role == WarpRole::kNVLReceivers)
		...
```

There are quite a few warp roles here to manage the transfers from RDMA to NVL:

```c
enum class WarpRole { 
  kRDMASender, 
  kRDMASenderCoordinator, 
  kRDMAAndNVLForwarder, 
  kForwarderCoordinator, 
  kNVLReceivers 
};
```

Where:

- `kRDMASender` : Takes tokens on a given rank for the given channel on a source node, and determines which destination <strong>nodes</strong> need the data and packs the data into the buffers for transfer.

- `kRDMASenderCoordinator` : Monitors the space in the ring buffer on the destination RDMA rank from the source node, and does IBGDA atomics to update the tail index on the ring buffer.

- `kRDMAAndNVLForwarder`: Now the given destination node has incoming data which exists in RDMA buffers, this warp per GPU on the destination node uses metadata in the buffer to determine <strong>which rank on this node</strong> needs to receive it, and copies into an NVLink buffer for that rank.

- `kForwarderCoordinator`: This warp coordinates with the RDMA side so that it can free slots based on the progress made by the NVLink forwarding.

- `kNVLReceiver`: Warps that receive the data on a given destination rank on a node and pack it into the contiguous output.

One thing that initially confused me about this: Of course, there is no memory or “intermediate cache” in the fabric, so what <em>is</em> a “staging region”? When referring to “waiting” data or intermediate data that goes from a rank on a node to another rank on a different node, the idea is that the RDMA link is like a polling mechanism that sends and receives small signals across the Infiniband domain, but until the data is ready to be sent, data <em>remains on the</em> <em>local rank’</em>s global memory.

### Separation of concerns between inference and training

DeepEP has specialised low-latency kernels for decode-only scenarios, and high-throughput kernels for the training and prefill stage.

<strong>Training:</strong> we almost always have a large number of tokens being dispatched to each expert, given that the effective batch is huge (for example a typical batch size might be 131K on a node). So the per-peer buffers are expected to be fully packed and there is sufficient compute available to balance the communications. This means we want to keep both the internode and intranode high-bandwidth and saturated.

<strong>Inference:</strong> Variable and smaller batch sizes over single token steps mean that the compute becomes smaller and more latency bound. DeepEP uses double buffering in the low latency path and reduces any intermediate copy across domains so transfers for small buffers are as efficient as possible.

They get rid of the NVLink-RDMA staging and asymmetric domain forwarding, and pre-allocate “slabs” of memory per rank for RDMA that are registered with the NIC, that they can directly write to without copying data or adding a staging phase. The low latency kernels also fuse the token permutations required for the `grouped_mm` and write these directly into the NIC registered memory to avoid expensive intermediate permutation between kernels, this means you could feasibly run the required matmul kernel directly on that pre-allocated RDMA slab. They also choose the transport method dynamically, so intranode communications will use NVLink on that NIC registered memory.

### Kernel tuning

The DeepEP kernels need to be correctly tuned for a given GPU architecture, node setup and model parameters. This involves tuning the number of SMs partitioned to do communication work, tuning the NVL reserved send and receive buffer size and tuning the RDMA send and receive buffer size. For training, we want to maximise throughput by maximising bandwidth over the NVLink domain and the RDMA domain, and the “ideal” size of the send and receive buffers is not necessarily static.

Receive buffer sizes are generally large (256 tokens) and initial impressions from tuning runs suggest that it is mainly the send buffer that needs to be tuned according to model parameters.

The repo contains a bunch of useful test scripts which loops possible configurations and calculates achievable bandwidth, which can be used to determine the ideal dispatch and combine configurations for a particular setup. This is not yet built in to the automatic configuration, so it needs to be run manually.

### Expert distribution pains

Expert distributions over EP process groups are intrinsically linked to how well balanced token routing to experts is. While optimisations like DeepEP do make a difference to how efficient the all-to-all is, severely imbalanced token distributions over ranks or nodes will inevitably cause performance drops due to the imbalance in data transfers.

This is even more noticeable without asynchronicity and pipelining, because the device-to-device advantage of using NVSHMEM communication ops with fixed sized buffers to maximise transfer bandwidth is defeated by those fixed size buffers being unevenly distributed over the experts.

- Synchronisation cost: Even if we can saturate the bandwidth with buffers of a given size, every rank is bottlenecked by the slowest rank. Minimising the time overall means equalising the per rank balance.

- Increased latency: if send buffers are small and not being packed fully, and receive buffers are doing bulk copies on fixed buffers that are largely empty!

- There can even be a correlation between the model loss and the model efficiency for expert parallelism - when tokens are correctly specialised over many experts, the feedforward is “doing its job” - i.e., distributing feature specialisation correctly. If small experts are learning inappropriately wide distributions, and in turn having more tokens routed to them then there is a risk of feed-forward dimensionality being reduced in an imbalanced way and in turn we might suffer from routing collapse. This also shows up with decreased performance due to having some overloaded and some underloaded experts.

<strong>Data distribution matters for post-training! </strong>

- Narrow distribution finetuning on a model pre-trained on wider distributions will likely struggle to be efficient because token’s expert choices are imbalanced.

- If a data distribution is overly focused (as in, is a very narrow information distribution) we may end up routing the large majority of tokens to very few experts.

- While this can be an intentional choice for model specialisation, this concept contradicts the idea of load balancing, which is intentionally designed to <em>avoid</em> overloading specific experts.

- Auxilliary losses (or even non-learned biases) <em>try</em> to force tokens to be better distributed over experts, but in narrow fine-tuning, we are forcing tokens to go to irrelevant experts. Experts then receive gradients that overlap which can cause them to start converging to each other, and the router in turn starts to lose its discriminative signal, causing routing to become more random.



Topics still to cover:

- <strong>Perplexity P2P MoE kernels / RDMA TransferEngine</strong>

- <strong>HybridEP</strong>

- <strong>FlashMoE</strong> <a href="#ref-9">[9]</a>

- <strong>Load balancing: EPLB and LPLB</strong>

- <strong>DualPipe and async stream management in pipeline stages</strong>

## References

<ol>
  <li id="ref-1"><a href="https://github.com/deepseek-ai/DeepEP">DeepSeek — DeepEP</a></li>
  <li id="ref-2"><a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report (DeepSeek-AI, et al.,)</a></li>
  <li id="ref-3"><a href="https://modal.com/gpu-glossary/device-hardware/tensor-memory-accelerator">Modal — Tensor Memory Accelerator</a></li>
  <li id="ref-4"><a href="https://docs.nvidia.com/nvshmem/archives/nvshmem-202/api/docs/using.html">NVIDIA — Using NVSHMEM</a></li>
  <li id="ref-5"><a href="https://github.com/deepseek-ai/DeepEP/issues/136#issuecomment-2833347799">DeepEP — Issue #136, discussion of PTX loads</a></li>
  <li id="ref-6"><a href="https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-streams">PyTorch — CUDA semantics</a></li>
  <li id="ref-7"><a href="https://lmsys.org/blog/2025-05-05-large-scale-ep/">LMSys — Large Scale EP</a></li>
  <li id="ref-8"><a href="https://developer.nvidia.com/blog/improving-network-performance-of-hpc-systems-using-nvidia-magnum-io-nvshmem-and-gpudirect-async/">NVIDIA — NVSHMEM and GPUDirect Async</a></li>
  <li id="ref-9"><a href="https://openreview.net/forum?id=EZfDHprhZM">FlashMoE: Fast Distributed MoE in a Single Kernel (Aimuyo, et al.,)</a></li>
</ol>
