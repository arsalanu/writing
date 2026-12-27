---
title: "Scaling MoEs"
date: 2025-11-18
tags: [moe, distributed-training, performance, expert-parallelism, communication, all-to-all, nvshmem, top-k-routing, load-balancing]
summary: "MoEs have annoying implementation details."
---

Even though the experts alone are essentially just mini versions of the feedforward series MLPs, they have some unique characteristics due to the routing and token reordering behaviour in MoEs that require that they have their own fancy fused matmul kernels.

1. <strong>Grouped matmul</strong> <a href="#ref-1">[1]</a> (`grouped_mm`)
   
   - Tokens get dispatched to a particular device with a particular number of tokens per expert that is variable at runtime.
   
   - Each device has a predefined number of experts.
   
   - Experts on a device have their parameters stored as one combined contiguous parameter.
   
   - Tokens dispatched to that device are permuted to be sorted by their top-K indices (repeated if necessary, if they are processed by more than one expert) so that tokens are grouped together by expert.
   
   - A set of corresponding offsets is passed to the kernel, which lets it perform a grouped matmul for a given group of tokens which correspond to different experts, in expert-order.

2. <strong>Matmul outer-gather-scatter</strong> <a href="#ref-2">[2]</a> (`matmul_ogs`)
   
   Following the dispatch of tokens to their respective experts, and preceding the merging of tokens back into their original order in the sequence, we need to do some permutation on the expert indices for each token to get them into position for an efficient expert-grouped matmul.
   
   - Reorder and gather the tokens into position according to an expert-ordered indices map.
   
   - Perform the matmul.
   
   - Reorder and scatter the tokens into their original position according to the original sequence order.
   
   This kernel fuses these three steps.

### Parallelisms

When training smaller MoEs we can potentially get away with implementing only FSDP and keeping all the experts on the same device. With larger MoEs there is a particular focus on expert parallelism. Expert parallelism involves distributing groups of experts onto different ranks and/or different nodes. Since expert parallel only shards the MoE layer, it must be combined with another parallelism (usually a data parallelism type) for the Attention layer. Expert parallelism usually works well with data parallelism. We’ll see a bit more about why in later sections.

#### Expert parallelism

<figure>

![image-20251118-132000.png](image-20251118-132000.png)

<figcaption>An expert parallel implementation with 4 single experts living on 1 device each, and each token being routed to a single expert</figcaption>
</figure>

With larger models the total `num_experts x expert_dim` size becomes too large to not shard. In a sense, expert parallelism is like an extension of where we would use tensor parallelism for a dense layer. If we were dealing with a single dense feedforward layer, then sharding parameters across the feedforward dimension and dispatching all tokens to all shards followed by an all-reduce would constitute tensor parallelism.

However, expert parallelism gets a bit weirder than this. Since only <em>some</em> tokens go to <em>some experts</em>, and each expert is an independent compute unit, distributing across multiple devices is like having multiple parallel layers that each process a variable and <em>nondeterministic</em> number of tokens. The diagram above shows a simple implementation of an expert parallel scheme. In practice, modern fine-grained MoEs have many more experts (DeepSeek V3 has 256 experts, with 8 experts per token) and multiple experts are grouped on the same device (or process group).

#### All-to-all

Expert parallel communications use the all-to-all collective, essentially a concurrent scatter on a group of “sending” inputs and gather on a group of “receiving” outputs to route tokens across devices while receiving tokens from other devices.

The all-to-all to send tokens to their respective experts needs to happen both before and after we perform the expert computation, when we need to return the resultant tokens back to their original rank to retain token order in the sequence.

Device level load balancing for balancing this synchronisation cost as evenly as possible over all devices helps minimise the risk of too many tokens being routed over an unfavourable path. Even with well balanced experts, tokens on a device may need to reach across to other devices on the same node, or across nodes, with varying transfer bandwidths and varying numbers of tokens being transferred. As such, if the all-to-all is blocking, then we incur a potentially huge synchronisation cost.

#### EP 🤝 (FS)DP

Expert parallel is generally deployed with data parallelism (DP) on the MoE layers. It is a natural fit for tokens to be sharded across devices because it reduces the per-device memory load and the compute load for each router stage in an MoE (it doesn’t need to process all the tokens on every device).

Frameworks which implement expert parallelism do so with token data <em>at least</em> parallelised over the expert parallel dimension. This becomes effectively necessary for expert parallelism, as each expert group is processing the activations of different tokens.

The diagram <a href="#ref-3">[3]</a> above which shows expert parallelism shows just the all-to-all phase with experts grouped on different ranks, and automatically implies that tokens are distributed over ranks. We can intuit better why we (1) <em>need</em> to use data parallelism, and (2) what expert parallelism looks like once we include data parallel, with the following example cases.

First, here’s a thought experiment of two cases which attempt to do expert parallelism <em>without</em> any data parallelism. In this very much unrealistic scenario, compute may be organised in one of these two ways:

<figure>

![image-20251128-141909.png](image-20251128-141909.png)

<figcaption>On the left: data and parameter replication of non MoE layers. On the right: no replication.</figcaption>
</figure>

If the model does not deploy data parallelism, and the model weights are entirely on one device, but the experts are sharded over multiple devices, compute is being wasted on the extra device. If the model weights are on both devices, and the data is just replicated over both devices, this creates significant congestion and extra co-ordination requirements when we inevitably need to exchange tokens for experts on either device. That is to say, this is very much what we need to <em>not</em> be doing.

If we have access to two devices it makes sense to distribute work over them evenly, resulting in case \[2\].

<figure>

![image-20251128-142403.png](image-20251128-142403.png)

<figcaption>On the left: traditional data parallel (DDP). On the right: fully sharded data parallelism (FSDP).</figcaption>
</figure>

Traditional (or data-only) data parallelism better balances the work over the two devices. The data is now sharded over two devices, the router on a given device figures out which experts the tokens on its device need to be routed to and performs an all-to-all, and each device that scatters data holds unique tokens, so no contention issues. At the end of the all-to-all, we get the tokens that correspond to the experts on a given device.

However, apart from the experts, we are still creating complete replicas of the rest of our model on all of our devices. If we only need all the parameters for the attention when we compute it, why keep the whole set of parameters on the device?

The FSDP (Fully sharded data parallelism) case also performs data parallelism, but also parameter (weight)<em> </em>sharding (it also shards the gradients and optimiser states, but we don’t need to discuss that here). That is, it shards the weights of the non-MoE layers across devices, and only gathers the relevant weights that are off-device at the point of computation. When models become large, sharding parameters also becomes necessary.

> Traditional data parallelism is optimising how much compute we need to do per device, and optimising memory usage by reducing the number of tokens on a given device. Fully sharded data parallelism is primarily optimising memory usage by offloading parameters for model components until they are required.

This leads to why we’re going down this road in the first place: things gets more complicated when we start modifying the device mesh to use non-equal sharding strategies for FSDP and EP. For instance, in a case with data parallelism and non-MoE parameter sharding over 4 devices but expert parallel over only 2 devices, parameter sharding groups need to be created <em>within </em>the experts. This is the case that we’ll most likely encounter when distributing large models for training at scale.

I’ve attempted to visualise this in this following diagram:

<figure>

![image-20251126-164017.png](image-20251126-164017.png)

<figcaption>FSDP=4, EP=2</figcaption>
</figure>

Here, we still shard the data and non-MoE parameters over all the ranks. We still use an expert parallel degree of 2 (experts are grouped into 2 groups). In order to balance the compute, we could naively replicate the 2 expert groups onto the other two devices, but this incurs the same cost as traditional data parallel: if we have the extra two devices, we can reduce memory cost even further by sharding both expert parallel groups.

The number of shards of the expert parameters for each expert parallel group that must be created is a bit implicit. It can be derived it by doing `fsdp_size / ep_size` . That means: replicate the two expert groups, but only materialise a fraction (`ep_size / fsdp_size`) of the parameters per replica of each expert group.

TorchTitan uses the mesh keys `dp_shard_in_ep` and `dp_shard_mod_ep`, which mean:

- FSDP size = `dp_shard_in_ep` \* `dp_shard_mod_ep`

- EP parameter shard factor (AKA number of ranks involved in the all-gather) = `dp_shard_mod_ep`

- EP size (AKA number of ranks involved in the all-to-all)  = `dp_shard_in_ep`

This pattern is much more like what we are likely to encounter in a large model training parallelism scheme.

We’re more likely to see this pattern because an all-to-all is a particularly expensive operation and often incurs a big synchronisation cost. It makes sense to use a smaller expert parallel degree than the data parallel degree, and localise the all-to-all to a smaller number of ranks than the full mesh size, because this reduces the total paths that data needs to travel in the all-to-all.

If instead of parameter sharding the EP groups, we made the EP degree more fine-grained to balance the FSDP degree, the all-to-all data transfers become both more sparse and need to travel further over an unbalanced distribution. For both latency and bandwidth reasons, this is the less preferred choice when compareed to increasing the parameter sharding (FSDP) degree, which scales well in comparison. When we increase the FSDP degree, we still need to do an all-gather over a number of ranks, but this all-gather, unlike the EP all-to-all, is (1) deterministically sized (2) <em>consistently</em> sized over all ranks (3) sufficiently large and dense, and will take better advantage of bandwidth over interconnects.

#### Scatter-gather, gather, matmul, scatter, reverse-scatter-gather 😒

This is an implementation detail that can be a bit confusing when looking at various parts of a distributed MoE module.

The all-to-all phase in the expert parallel (<em>or alternatively, the DeepEP kernels <a href="#ref-4">[4]</a> which I'll discuss in depth further down</em>) essentially does a <strong>scatter</strong> on the tokens on all ranks to all other ranks that contain the experts relevant to those tokens. An all-to-all is technically also doing a local gather - a rank which receives data from all other ranks needs to gather that data into a contiguous buffer on the receiving end, which is usually done in order of the ranks that the tokens were received from.

The matmul <strong>outer-gather-scatter</strong> kernel (`matmul_ogs`) fuses a <strong>gather</strong>, a matmul and another <strong>scatter</strong> to reorder tokens. (The grouped matmul kernel `grouped_mm` needs to do the same thing, despite not fusing the gather and scatter, there still needs to be a gather before and a scatter after the matmul).

This is <em>separate</em> to the all-to-all scatters. The matmul happens <strong>on a single rank</strong> with the tokens required for that rank and re-organise those tokens to be positioned more effectively for a fused matmul.

After the network scatter, we take the tokens that are moved to the rank they are on, for the experts that the rank will process the activations with, and permute those received tokens to be:

- Ordered by expert rather than the received order which will not necessarily correlate.

- Replicated for expert-groupings where a token is processed by more than one expert.

In a straightforward python implementation using the `grouped_mm` , we prepare inputs for the kernels based on the inputs received on a given rank with an `argsort + gather` pattern, like this:

```python
# num_recv_tokens_per_expert shape = [num_local_experts]
# recv_topk_idx shape = [bs*slen, top_k]
# token_indices_experts_sorted = [bs*slen*top_k] (divide by top_k to map to received tokens)
# not all top_k experts are on this rank, so we need to filter out the -1 entries

recv_topk_idx_flat = recv_topk_idx.view(-1)
token_active_expert_mask = recv_topk_idx_flat >= 0
token_indices_experts_sorted = (
    torch.argsort(recv_topk_idx_flat, stable=True) // recv_topk_idx.shape[-1]
)
token_indices_experts_sorted = token_indices_experts_sorted[
    token_active_expert_mask
]
token_indices_experts_sorted = token_indices_experts_sorted.reshape(-1, 1).expand(
    -1, recv_x.shape[-1]
)
routed_input = torch.gather(recv_x, dim=0, index=token_indices_experts_sorted)
num_local_experts = num_recv_tokens_per_expert.shape[0]
```

In summary:

- Flatten the top-K indices per token

- Argsort the indices (sorted by expert and retaining indices for later)

- Mask any expert indices that don’t live on this rank

- Do the gather by the sorted indices, reordering and replicating tokens where needed.

In `matmul_ogs` we can fuse these operations with the matmul itself, note that the `matmul` in `ogs` is itself a `grouped_mm`  not just a standard matmul, it blocks data relevant to a given experts parameters when performing the matmul.

After the matmul, we need to do effectively the reverse operation and <strong>scatter</strong> the processed tokens into their original position <strong>on the rank</strong>.

When we then do the all-to-all to return processed tokens back to where they came from, we do another scatter, which we will call a <strong>reverse scatter</strong> with the same indices to put them back on their original ranks after processing.

Below is a slightly ridiculous diagram attempting to demonstrate these distinctions visually.

In this diagram, we follow the path of travel for two tokens on rank 0 which travel to the two experts on rank 1, where one of these tokens is processed by one expert and the other is processed by the other expert. Then these tokens are returned to rank 0 in the order they were originally in. <em>This is a bit of an idealised scenario where each (colour) group of tokens on rank 0 are routed to experts on differing ranks, in reality, a token could be routed to multiple experts over multiple ranks.</em>

<figure>

![a2a-scatter-gather-final-final.drawio.png](a2a-scatter-gather-final-final.drawio.png)

<figcaption>The all-to-all-scatter-gather-matmul-scatter-all-to-all-scatter pipeline <br>Example with 6 experts / 3 ranks</figcaption>
</figure>

> If anyone wants a very time-consuming project, it should be possible to fuse the all-to-all receiver gather to perform the reordered grouped matmul gather in one pass, and who knows, maybe even fuse the matmul into one `matmul_ogsogsogs`<strong> </strong>kernel 😀

#### DualPipe

> TODO: Intro to dual pipe + deeper investigation into DeepSeek’s implementation of asynchronous compute and comms stream in the forward/backward stage.

### Communication

#### Why is an all-to-all slow?

Token to expert routing is sparse and imbalanced because individual tokens are routed to a different set of experts (and hence may be routed to a different set of devices which may be on the same node, a different node or on the same rank in the node).

Generic `all_to_all` operations are blocking, meaning all ranks need to enter the operation together and leave together. They generally expect dense communication where every rank expects to communicate with every other rank with balanced loads. This means, for MoEs, where work is often unbalanced over ranks and/or nodes - some overhead is incurred for every rank even if only a few tokens are dispatched to a given rank. This results in a synchronisation latency at the beginning and end of the collective.

`all_to_all_single` is a better optimised all-to-all implementation which supports variable sized sends by rank or group by specified input and output split sizes. `all_to_all_single` also supports asynchronous execution. That is, it will return a wait handle immediately instead of blocking on the operation if the `async_op` option is specified.

But, even with `all_to_all_single` these default NCCL collectives are “managed” by the host (the CPU), so the host is what synchronises collective calls over different ranks, and the host is what blocks. Therefore, there is always the overhead of host-to-device communication when launching NCCL collectives and a required host-to-device synchronisation in order to share metadata across ranks when completing collectives.

#### Symmetric memory

<figure>

![image-20251126-165823.png](image-20251126-165823.png)

<figcaption>Symmetric memory across multiple devices. The partitioned address space is allocated in GPU memory (HBM). NVIDIA <a href="#ref-5">[5]</a></figcaption>
</figure>



Symmetric memory across multiple devices. The partitioned address space is allocated in GPU memory (HBM).

Symmetric memory is a kind of “shared” memory <em>across</em> GPUs. What that means is that each GPU allocates memory at logically equivalent addresses so that every (participating) GPU can easily address data on other GPUs. Basically, allocate some space in GPU DRAM, when addressing data in that “symmetric” allocation, each GPU receives a pointer to its local portion and tracks some metadata to link a local offset to a physical address. On remote access to other GPUs, the physical addresses differ but logical offsets within the symmetric memory are the same.

That means that a given GPU can directly initiate a transfer over RDMA or NVLink to data in symmetric memory for a given offset on a different GPU without requesting additional information on the required address from the other GPU. As opposed to standard NCCL collectives where the host must coordinate from one GPU to another where data lives on the other GPU, this requires host-to-host exchange of metadata, buffer addresses, etc.,

The advantage of this is that its fast, it reduces host-to-host and host-to-device synchronisation time, and symmetric memory remote accesses can be called directly from within the device (in code, that means the collective is initiated and synchronised within the scope of a CUDA or other kernel that is also doing compute) so the only host overhead involved is the initial launch of the kernel itself. Once the required information is on the GPU, it doesn’t need to do any host communication to send or receive data. This also means that within the scope of a kernel, communications can be overlapped with compute on streaming multiprocessors (SMs) in a more fine-grained manner, still without any interference needed by the host.

#### NVSHMEM

NVSHMEM (NVidia OpenSHMEM) <a href="#ref-5">[5]</a> is a library for using symmetric memory operations on a GPU. The NVSHMEM API can be used to directly allocate a symmetric memory buffer on GPU memory and send/ receive from symmetric memory buffers remotely on other GPUs connected through NVLink or Infiniband.

An NVSHMEM job is an SPMD execution scheme where each <em>processing element</em> (PE) within the job executes the same program. A single PE is usually a single GPU. These PEs can all communicate through symmetric memory that is allocated from a symmetric heap in GPU memory. The initial allocation is done on the CPU with NVSHMEM’s allocation API, and <em>only this memory</em> is remotely accessible by other devices.

All of the participating PEs must allocate the same amount of space for symmetric memory. Then a simple tuple of `<symmetric_address, destination_PE>` can be used by one PE to remotely access the symmetric memory of any other PE, with a local mapping to physical address performed on device.

Features:

- `get` and `put` APIs to copy data to and from symmetric memory

- Collectives (reduce, broadcast, etc.) from symmetric memory.

- Atomics in symmetric memory.

- Since communications are done from within the CUDA kernel runtime, symmetric memory collectives can be used with warp scheduling to overlap compute and communications within the kernel scope.

- `fence` / `quiet` API to ensure order in delivery of operations on symmetric memory objects.

- A bunch of synchronisation primitives to handle synchronisation of remotely accessed data values when accessing data through symmetric memory.

#### Pytorch symmetric memory

Pytorch’s symmetric memory, `symm_mem` API <a href="#ref-6">[6]</a> is essentially an abstraction layer over device-to-device communication primitives, to expose a cleaner interface to writing high performance Triton kernels or Pytorch code which can do direct in-kernel commununication over a symmetric global memory space.

The main backend that PyTorch uses for this is NVSHMEM, but they also support NCCL as a backend since NCCL have added new support for device to device primitives. There is also a non-NVSHMEM CUDA only path supported in `symm_mem` that implements some support for device-to-device communications but currently appears to have various support issues and worse performance than NVSHMEM.

> TODO: More investigation into how flexible PyTorch’s Symmetric Memory API is.

## References

<ol>
  <li id="ref-1"><a href="https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/">PyTorch — Grouped GEMM for MoEs</a></li>
  <li id="ref-2"><a href="https://helionlang.com/examples/moe_matmul_ogs.html">Helion — Matmul outer-gather-scatter</a></li>
  <li id="ref-3"><a href="#expert-parallelism">Scaling MoEs — Expert parallelism</a></li>
  <li id="ref-4"><a href="https://github.com/deepseek-ai/DeepEP">DeepSeek — DeepEP</a></li>
  <li id="ref-5"><a href="https://docs.nvidia.com/nvshmem/archives/nvshmem-202/api/docs/using.html">NVIDIA — Using NVSHMEM</a></li>
  <li id="ref-6"><a href="https://docs.pytorch.org/docs/stable/symmetric_memory.html">PyTorch — Symmetric Memory</a></li>
</ol>
