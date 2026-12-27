---
title: "Notes on distributed training: modelling performance"
date: 2026-01-10
tags: [transformers, training, systems, distributed-training, communication, collectives, performance, arithmetic-intensity, batch-size]
summary: "Rough notes on compute, memory, collectives and training batch sizes."
---

Modeling a transformer is largely a case of modeling matrix multiplications and the communication required for that matrix multiplication. Machine learning accelerators are designed around the idea of matrix multiplications being prime compute consumers, and arithmetic units inside of these accelerators and the architecture of their memory hierarchies are designed around many parallel multiply-add operations on relatively large multi-dimensional tensor-like data structures.

To state the obvious, we are physically bottlenecked by the fact that we cannot infinitely connect together accelerators on a network and expect to achieve some uniform bandwidth across all nodes. There is actual physical distance between devices, some of which is exacerbated by things like optical connections. Manufacturing fast connections between a group of devices is generally limited by the size of the group for which this is feasible.

Therefore, we end up with a hierarchy of bandwidth domains in distributed processing, which means that we cannot aggregate all of our accelerators and treat them as one big graph with uniform edges. 

There is generally a dendritic property to the optimal way to form these domains, which must be considered when trying to organise a system in the most optimal way.

Throughout these notes I refer to both specific accelerator devices (like GPUs) and the general notion of an "accelerator" as it is used as a special-purpose compute machine for (particularly) large dense(-ish) neural networks like transformers (like TPUs, AMD GPUs, NPUs etc.,).

## Compute time

If we assume our matmul does its maths at the fastest rate the hardware can produce, we can come up with a theoretical lower bound for the time our matmul should take.

```
Optimal compute time = Compute FLOPS / Peak FLOPS/s
Compute FLOPs for [M, K] @ [K, N] = [M, N] = 2MNK
```

## Communication time

Compute within a chip can usually be overlapped with communication, in the case of a matrix multiplication loading operands from HBM, it almost always is, and we should always assume it is. This is because, at the lowest level, matrix multiplication is executed in a pipelined fashion on the accelerator, and tiled over the accelerator cores within a single chip such that it is highly parallel and for each core we can load one block of inputs while computing previously loaded inputs and perform stores at the same time.


If we take our theoretical optimal communication time to be a function of the peak hardware HBM bandwidth:

```
Optimal communication time = Communication bytes / Peak Bandwidth bytes/s
Bytes transferred (bidirectional) for matmul: (load + store) (MK + KN + MN) * bytes_per_element
```

> A fairly minor detail, but be careful reading spec-sheets, 1GiB is not 1GB is not 1 Gb! 'GiB' is a gibibyte (1kiB = 2^10 bytes, 1MiB = 2^20 bytes, 1 GiB = 2^30 bytes and so on) and GB is a gigabyte (1GB = 10^9 bytes, approximately equal to a gibibyte) and Gb is gigabit (1 gigabyte = 8 gigabits) i.e., a measure in terms of total bits rather than bytes.** This stuff seems obvious, but is easy to mix up when doing back-of-the-hand calculations.


Generally, if we assume ideal overlapping and ignore other system latencies, our lower bound is: `max(compute time, comms time)` - if there is no overlapping then we could estimate this as `compute time + comms time`.


## Arithmetic intensity

This is the ratio of FLOPs to bytes for a given operation or operations: compute flops / comms bytes.

- We are compute bound when compute time > comms time
- We are memory bound when compute time < comms time, because we can't hide the comms even with ideal overlap.
- We can also model this using a **ridge point** for a given accelerator, i.e., peak FLOPs/s / peak HBM BW, and if the operation's compute FLOPs / comms bytes (AI) > peak FLOPs/s / peak HBM BW, then we can say that we are compute bound.

A **roofline plot** describes this information well, for a particular operation or algorithm, we can plot the the log (FLOPs/s up to the peak FLOPs/s) against the log (AI)
- The y axis is the AI (FLOPS/byte) * HBM BW (bytes/s) which gives us the expected FLOPS/s of our model (log) up to the peak FLOPS/s.
- The x axis is the AI (FLOPS/byte) - so this is telling us under a particular bandwidth, for a particular peak FLOPs, how high of an intensity (FLOPS/byte) we need to not be bandwidth bound.

```python
# Take a GEMM for instance on a H100
h100_peak_flops_ps = 989e12
h100_hbm_bw_bytes_ps = 3.35e12

# What if we used a newer HBM with a 2.4x higher BW?
diff_bw_peak_flops_ps = 989e12
diff_bw_hbm_bw_bytes_ps = 8.0e12

# What if we increased peak flops?
diff_pf_peak_flops_ps = 2e15
diff_pf_hbm_bw_bytes_ps = 3.35e12

M_range, N, K = np.logspace(base=2, start=1, stop=16, num=16).astype(np.int64), 4096, 16384
matmul_flops = 2 * M_range * N * K 
matmul_bytes_io = (M_range * K + K * N + M_range * N) * 2 # 2 bytes per el = bf16
arithmetic_intensity = matmul_flops / matmul_bytes_io

h100_expected_flops_ps = arithmetic_intensity * h100_hbm_bw_bytes_ps
h100_ys = np.minimum(h100_peak_flops_ps, h100_expected_flops_ps)

diff_bw_expected_flops_ps = arithmetic_intensity * diff_bw_hbm_bw_bytes_ps
diff_bw_ys = np.minimum(diff_bw_expected_flops_ps, diff_bw_peak_flops_ps)

diff_pf_expected_flops_ps = arithmetic_intensity * diff_pf_hbm_bw_bytes_ps
diff_pf_ys = np.minimum(diff_pf_expected_flops_ps, diff_pf_peak_flops_ps)
```

![](roofline.png)

Above, I'm just plotting a theoretical roofline for a H100, and comparing it to if the HBM bandwidth was higher, I'm assuming my model is of a given size, so my matmuls N and K dimensions (the hidden dim) are fixed and reasonably large, in which case we are largely bottlenecked by our choice of batch size.

We can see here that choosing a batch size that is at least theoretically compute bound is a function of our HBM bandwidth (BW). 

The blue line is what happens if our accelerator is functionally faster at doing compute. At the baseline HBM BW, this means our accelerator can achieve higher FLOPs, but the **ceiling at which we are compute bound is higher** which makes it **harder to achieve that bandwidth** as opposed to if we increase the HBM bandwidth (the red line) then our compute ceiling stays the same as the baseline and we need a much **lower batch size** to saturate the available compute. That is, it gets easier to not be bandwidth-bound. The compute bound batch size is approximately ~128 for the improved HBM BW, approximately ~306 for the baseline, and approximately ~600 when we have a faster accelerator with the same HBM.

Take a basic dot product: `x[N] . y[N] -> 1` - its total `FLOPS/bytes = (2N-1)/(4N+2)` - so the dot product always has an arithmetic intensity of 0.5 FLOPS/byte, that means it is always bandwidth bound.

A matmul is not always bandwidth bound:

```python
intensity_bf16 = 2MNK / (2MK + 2MN + 2NK) = MNK/(MK+KN+MN)
```

Generally, assume batch size starts small relative to the other two dims, in a transformer, N and K are generally >> sequence length, usually N > 4096 (e.g., Llama 8B has a dim size of 4096, DeepSeek has a dim size of 7168, Llama 70B 8192) and the feedforward size (which is usually the compute dominant component, except in MoEs, is approximately 3-8x that dim size).

This means we only get on equal footing around a sequence length of 4-8K, and there is a minimum batch size we need per device in order to ensure we are not bound by our global memory load. When we do distributed training, even with completely overlapped collectives, the generally lower bandwidth of the interconnect means that our minimum batch size per device to reach a compute-bound state increases.


If we assume that B << D and B << F, we could make the oversimplification that:
```python
intensity_bf16 = MNK/(MK+KN+MN) ~= MNK/KN ~= M
```
and therefore that we would be compute-bound approximately when:

```python
B > (peak_flops/peak_bw)
```

Take some typical sizes:

```python
h100_peak_flops_ps = 989e12
h100_hbm_bw_bytes_ps = 3.35e12

b200_peak_flops_ps = 2.25e15
b200_hbm_bw_bytes_ps = 8e12

tpu_v5p_peak_flops_ps = 4.6e14
tpu_v5p_hbm_bw_bytes_ps = 2.8e12

tpu_v7_peak_flops_ps = 2.3e15
tpu_v7_hbm_bw_bytes_ps = 7.4e12

intensity_h100 = h100_peak_flops_ps / h100_hbm_bw_bytes_ps
intensity_b200 = b200_peak_flops_ps / b200_hbm_bw_bytes_ps
tpu_v5p_intensity = tpu_v5p_peak_flops_ps / tpu_v5p_hbm_bw_bytes_ps
tpu_v7_intensity = tpu_v7_peak_flops_ps / tpu_v7_hbm_bw_bytes_ps

print(f"H100 intensity: {intensity_h100:.2f} FLOPS/byte")
print(f"B200 intensity: {intensity_b200:.2f} FLOPS/byte")
print(f"TPU v5p intensity: {tpu_v5p_intensity:.2f} FLOPS/byte")
print(f"TPU v7 intensity: {tpu_v7_intensity:.2f} FLOPS/byte")
```

```text
H100 intensity: 295.22 FLOPS/byte
B200 intensity: 281.25 FLOPS/byte
TPU v5p intensity: 164.29 FLOPS/byte
TPU v7 intensity: 310.81 FLOPS/byte
```

The numbers are different, but in a similar range for all of the chips - increasing both HBM BW and peak FLOPs doesn't mean that we are going to get a lower effective optimal batch size per chip. It is a function of the ratio between them, so a much more performant chip on both axes may require a much higher batch size to be compute optimal.

In the world of *training* language models, this is a lot less of a problem, we are likely to be compute bound regardless because our batch size per chip is on the order of at least many thousands (often many millions) of tokens, not hundreds, so the possibility of entering the compute bound regime is largely a factor of the model size (not M, but N and K). Batch size nevertheless is a concern for cluster-scale inference.

## Collectives

I like the TPU device mesh orientation, it feels natural to think about the device mesh as an arbitrary n-dimensional axis. GPUs at least within one bandwidth region are connected through an all-to-all switch, and we can also treat parallelisms that compose on any combination of GPUs as an n-dimensional axis.

*TPUs, however, are literally laid out in cubes, and each plane at the 6 sides of the cube offers an optical wraparound such that we can achieve 6X the ICI (Interchip Interconnect) bandwidth by using the full cube. Cubes are also composable through the OCN (like magnets) onto other cubes, up to a specified pod size. Only at the full pod size do we have to deal with the inter-pod interconnect (which is slow). An NVL72, vaguely similarly, has 72 GPUs in a single all-to-all NVLink interconnect and is capable of full rate bandwidth with any device mesh within the 72 cubes, and has a fast inter-pod interconnect over Infiniband, but we still have to consider the lower bandwidth of the interconnect.*

We can think about tiled or sharded matmuls in two ways:
- Output-sharded (or inner product): K is not sharded, each compute partition produces a complete shard of the output.
- Input-sharded (or outer product): K is sharded, each compute partition produces a *partial* shard of the output.

The output-sharded case is straightforward: each partition has a complete shard of the output. We can either keep the shards on the devices we want if it benefits the next operation we need to do, or we can all-gather the full result onto a device or onto the host.

If input-sharding, we have two ways this might be configured:
- Input partitioned on one inner dimension: In order to fulfil the conditions for a matmul, we must either (1) all-gather the full K for the partitioned tensor, or (2) we discard / don't use some of the non-partitioned matmul and produce a partial, which we can all-reduce later.
- Input partitioned on both inner dimensions: In this case, we can just do (2) directly, if we need the full result on the device, we can then perform an all-reduce, or a reduce-scatter if some other sharding is convenient for later operations.

Consider that we are sharding on a particular axis, say we have any X, Y device mesh, this could be a grid of accelerators on a chip, a grid of devices on a TPU plane, or X*Y GPUs connected by an NVLink switch, or X\*Y threads inside an SM or on a CPU, and we describe this grid using cartesian coordinates. 

We could feasibly shard one dim of our matmul on both axes, e.g., the batch dim could be sharded on both X and Y, given we aren't sharding the other dims on X and Y. It would be valid to shard the batch and outer dim on X and Y respectively, that gives us "blocks" of the output per device. It would **not**, however, be valid to shard both the batch and outer dim on the same axi - since we can never really complete the matmul.

<!-- Notebook cell 10, source lines 1-44 -->

### AllGather

AllGather on two device axes:
$\text{AllGather}_{XY}(A[I_{XY}, J]) \rightarrow A[I,J]$

AllGather on one device axis:
$\text{AllGather}_{X}(A[I_{X}, J]) \rightarrow A[I,J]$

What are we doing when we do an all-gather?

- A gather op just takes data from a number of ranks. It has a root rank, this rank does a `Recv` from other ranks into an offset in a pre-allocated memory. Every other rank just does a send of a buffer of data to the root rank.
- Naively, the root rank can loop through each rank and do a Recv. MPI `Send` and `Recv` are blocking operations; `Isend` and `Irecv` are the non-blocking versions. This takes N-1 receives at the root.
- An O(log N) solution is to use a binomial tree: make root rank 0, make all ranks into a tree, e.g., rank 0 receives from rank 1 and 2, rank 1 receives from 2 and 3, 2 receives from 3 and 4, at the first step, a rank sends its data, and at step k-1, every rank forwards data it received in the last rank. This creates two entrypoints per step, and the tree structure means that the operation is log(N).
- Extending to an all-gather, we use a ring algorithm, a **ring all-gather** sends and receives in a pipeline. Each rank has a left and right rank, and it sends to right rank while receiving from left rank in a single pass (`Sendrecv` allows this through MPI).

Here `count` is bytes per rank, and `recvbuf` has space for `size * count` bytes. The send and receive buffers are separate; `Sendrecv` is blocking, but handles the paired send and receive without the cyclic dependency of every rank doing a blocking send first.

```cpp
void allgather_ring(const void *sendbuf, char *recvbuf, int count,
                    MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    
    int left  = (rank - 1 + size) % size;
    int right = (rank + 1) % size;
    
    // Place own data in the correct slot of recvbuf
    memcpy(recvbuf + rank * count, sendbuf, count);
    
    // N-1 steps: each step, forward the chunk you received last step
    for (int step = 0; step < size - 1; step++) {
        // Which chunk am I sending this step?
        // At step 0, I send my own chunk (slot = rank)
        // At step k, I forward the chunk I received at step k-1
        int send_slot = (rank - step + size) % size;
        int recv_slot = (rank - step - 1 + size) % size;
        
        MPI_Sendrecv(
            recvbuf + send_slot * count, count, MPI_BYTE, right, 0,
            recvbuf + recv_slot * count, count, MPI_BYTE, left,  0,
            comm, MPI_STATUS_IGNORE
        );
    }
}
```

<!-- Notebook cell 13, source lines 1-66 -->

To model this, let `global_bytes` be the size of the final gathered tensor, `N` the number of ranks, and `W` the outgoing network bandwidth per device available to the ring. Assume the device can receive at the same rate at the same time.

In a ring all-gather, each device starts with `global_bytes/N` bytes and sends that many bytes over each of `N-1` steps:

```python
t_step = global_bytes / (N * W)
t_total = (N - 1) * global_bytes / (N * W)
# for large N
# ~= global_bytes / W
```

Therefore, all-gather time is approximately independent of the number of shards **at fixed global tensor size**, when bandwidth dominates. More shards means more steps, but smaller chunks. The exact bandwidth term still has the `(N-1)/N` factor.

If we instead keep the local shard size fixed, then `global_bytes = N * local_bytes`, and the bandwidth term is `(N-1) * local_bytes / W`. That does grow with the number of ranks.

On a TPU torus, neighbours are physical links and using both directions or multiple axes can expose more bandwidth. On GPUs connected through an NVLink switch, logical neighbours communicate through the switch and multiple rings can share the device's physical links. Either way, the collective has to make use of the available links.

Note that `W` above counts outgoing bytes only. If a spec gives aggregate send + receive bandwidth, use half of that for `W`. Sending in both directions around a torus is a different meaning of "bidirectional": we can add the outgoing bandwidth towards both neighbours if the algorithm uses both.

### Reduce-Scatter

Reduce-scatter is just the reverse of an all-gather. Say all devices have a full partial tensor. Reduce scatter will shard that data locally and transfer only a shard to neighbouring devices in the ring which will sum them onto their local partial of that shard, resulting in one shard per device that is complete.

The benefit of this is that it comes with built-in sharding for the next operation, and with a 2D tensor you could feasibly shard on either axis.

For the same ring algorithm, the communication volume is the same as an all-gather: each device sends `(N-1) * global_bytes/N` bytes. Here `global_bytes` is the size of one full partial tensor before reduction. So the same bandwidth model applies, with the addition of the local reduction work.


### AllReduce

An AllReduce is essentially just doing a reduce scatter and an all gather, once we reduce scatter the shards, we can then all-gather the shards to get the complete tensor on all ranks. This gives us a symmetric ring algorithm for all-reduce.

So all reduce time is just reduce scatter + all gather time.

```python
t_total ~= 2 * global_bytes / W
```

### AllToAll

An AllToAll is a collective which effectively transposes the data across the mesh. Say that we have a global tensor A[M, K], which is row sharded across devices A'[M/N, K] over devices, and we want to swap the sharded axes such that we get A'[M, K/N] per device. 

How would we do this?
- Split each rank's local data into N pieces, one for each destination rank.
- Keep the local piece, and send the other N-1 pieces to their destination ranks.
- Each rank receives one piece from every other rank, giving us the new sharding.

We may also have to do an AllToAllV (Variable AllToAll) where we transfer some data on every rank to every other rank, but the amount of data is variable, in this case, we must construct a routing plan that describes for each rank, which ranks it sends to, and which rank it receives from, this may look a bit like:

```markdown
data_per_sender = 16

    0   1   2   3
    ______________
0 | 4   2   8   2 
1 | 2   2   4   8
2 | 1   7   5   3
3 | 4   4   4   4
=   11  15  21  17 -> 64

y axis = sender rank, x axis = receiver rank
x(col)-sum = how many elements this col-rank receives in total
y(row)-sum = how many elements this rank sends in total
```

As you can see, the receivers don't receive an even amount of data across ranks, which is the crux of why we might get different numbers of transfers across ranks, even though there are 64 elements in total. The diagonal stays local, so only 49 elements cross between ranks. This can make our transfer imbalanced, firstly if it sends very little data on some links, we may not saturate the bandwidth, and so transfers can be slow, and secondly we will be bottlenecked by our slowest transfer.

For a uniform AllToAll, each device starts with `global_bytes/N` bytes, and each destination's piece is `global_bytes/N^2` bytes. On a switch fabric with enough bandwidth between all devices, each rank sends N-1 of these pieces over its outgoing bandwidth `W`:

```python
t_total ~= (N - 1) * global_bytes / (N**2 * W)
```

This is the bandwidth term. Unlike an AllGather, each piece only needs to reach one destination, rather than every rank. At fixed global size, increasing N also reduces the total data each rank sends.

On a torus, data may need to pass through other devices to reach its destination. The diagram represents this in one direction, but we can use both directions:

<figure>

![image.png](all_to_all.png)

<figcaption>See How to Scale Your Model <a href="#ref-1">[1]</a></figcaption>
</figure>

The useful extra factor is the distance the data has to travel. On a large 1D ring, a random destination is approximately N/4 hops away if we use the shorter direction. For a balanced multi-axis torus, the longest axis is the bottleneck, giving the approximate bandwidth model from the scaling book <a href="#ref-1">[1]</a>:

```python
t_total ~= global_bytes * max_mesh_axis / (4 * N * W_axis)
# W_axis = outgoing bandwidth towards both neighbours on that axis combined
```

This assumes uniform traffic and balanced routing over the available links; it isn't a formula for arbitrary AllToAllV routing.

## Counting transformer FLOPs

The very loose approximation: $6ND$ FLOPs, $2ND$ forward + $4ND$ backward, because each linear layer does 2 matmuls to calculate gradients with respect to either operand. N is the number of parameters and D is the size of the data. This tells us the total FLOPs we need to train the model. We do 2N because this is a loose approximation of the 2MNK form of a matmuls flops, and we just assume that the large majority of parameters are matmul weights.

Generally, given a hidden dim size D and a feedforward size F, lets say we have a batch size B and a sequence length S, the feedforward FLOPs are ~2BSDF per layer, there are usually 2 or 3 layers, so $~4BSDF$ to $~6BSDF$, and $~12BSDF$ to $~18BSDF$ full training flops for the batch. There is a feedforward for each transformer layer, so the total FLOPs is $~18BSDFL$.

And the attention minus the dot-product attention operation is $~2BSDNH$ (generally equivalent to $2BSD^2$, but expressed in terms of N=num heads and H=head dim) and so the forward flops are $~8BSDNH$, which is $~24BSDNH$ total FLOPs. You can also express this as 12BSD(N+K)H, the scaling book <a href="#ref-2">[2]</a> does this because its case study is models with GQA, where there is a different number of Q and K heads.

The dot-product attention part does

[B,N,S,H] @ [B,N,H,S] @ [B,N,S,H] = $2BNHS^2 + 2BNS^2H = 4BNHS^2$, which is $~12BNHS^2$ for the total FLOPs.

Causal masking means our effective FLOPs are 1/2 of this (~6BNHS^2) but our hardware FLOPs remain the same.

So **total transformer layer FLOPs** = $18BSDF + 24BSDNH + 12BNHS^2$

Then we can say that F ~=4D and NH ~= D so: $72BSD^2 + 24BSD^2 + 12BDS^2$ = $96BSD^2 + 12BDS^2$ 

We can also say that $6BS * (3DF + 2D(N+K)H)L$ or $6BS * (3DF + 4DD)L$

Since **num parameters** is approximately ($3DF$ (feedforward) + $4DD$ (attention)) * number of layers, then we can get the term (ignoring the cost of the SDP attention where S << D) **$6ND$** for total transformer FLOPs.


If we count an MoE layer, then our bottleneck is no longer the feedforward FLOPs, an MoE layer has $~6BTKDE$ flops per batch - K = selected experts, E = expert dim. Generally E << F.


## Memory
`b` is the bytes for the data type of the weights and activations. Optimizer state can feasibly be of size `b`, but is often float32, and there are often master weights which are also float32.

if b=2, (bf16):
- Total parameter memory = b * N
- Total optimizer state = b * 2N # assuming optimizer is in BF16
- Master weights = 4 * N
- Gradients before optimizer state = b * N

So approximately ~4bN + 4N + ~b(BTDL)*7 if we store major activations + Optimizer state in `b` bytes and master weights always in float32 

At BF16: ~12N + 14BTDL bytes approximately with BF16 optimizer state, or ~16N + 14BTDL with FP32 optimizer state.

It is approximate because HBM capacity is also used by intermediate activations, remote buffers, and other possible state. You don't want this highly theoretical estimate to take up 192GB if your spec sheet you had 192GB of HBM, you want it to take up at ~90% of the listed capacity, and still apply careful garbage collection and CUDA synchronisation during training steps to avoid random memory leaks.

Likely a good general approximation would be that we need ~10-12N, but the more exact form would be ~param_bytes * 2N + opt_bytes * 2N + 4N + ~act_bytes * 7BTDL  

## Activation checkpointing

Consider that we also need to save activations in memory in order for the backwards to be 2x the forward pass. With full-layer activation checkpointing, the full training step is approximately 4x the forward pass: one forward, one recomputation, and a backward at about 2x forward. If we store all of the intermediate activations, there are about 20 points in a transformer layer where we would store approximately BTDL sized tensors, that is 2 * 20 * BTDL activations, if we have 4M tokens per batch and 64 layers (a large model), we need about 84TB of activations (although realistically we would have a fraction of this per device HBM). So we can do something like either store the input to each layer or the input to compute heavy matmuls.

Consider that we need BTDL * 1-7 * data_type memory in HBM to cache our activations, as well as the approximately ~8-12N bytes we need to store for everything else. And we likely need a few gigabytes spare for intermediate buffers.

### Flash attention, when S >> D
The sequence-length-quadratic requirement for the dot product attention can become a huge bottleneck when we are trying to increase the context size of our model. 

When do the attention FLOPs dominate?

```python
-> 12BDS^2 > 96BSD^2
-> S^2 > 96BSD^2 / 12BD
-> S^2 > 8SD
-> S > 8D
```

So when our sequence length grows approximately 8x our hidden dim, the attention FLOPs become the bottleneck for the model. This is fairly easy to achieve with long context training, or with long context inference. If our sequence length exceeds ~32K for a model with a 4K hidden dim, we are bound by attention FLOPs. Long context training often exceeds 32K and is typically 32K-128K (where positional encoding extensions work best).

Whats the point of flash attention? Memory usage and FLOPs scale quadratically with sequence length, but if we use FA, we don't need to materialise the full attention matrix into memory, we can load only a sharded block of Q and iterate the sequence length axis on K.

<!-- Notebook cell 18, copied verbatim -->

The following is an explanation of the flash attention algorithm, in a dummy serialised numpy implementation:

```python
def simple_fa(Q, K, V, block_q, block_kv, num_heads, head_dim, batch_size, seq_len):
    # Assume already transposed
    q_size = Q.shape[-2]
    k_size = K.shape[-2]
    
    # Also we assume that head dim is implicitly tiled, its size should be the local matmul size (e.g, 128)
    result = np.zeros((batch_size, num_heads, seq_len, head_dim))
    for b in range(batch_size):
        # for simplicity, one head per block, we can feasibly compute multiple heads in a single instance
        for head in range(num_heads):
            # each kernel launch (per core) loads one block of q, sharded by block_q, and by hidden dim (head size)
            # the heads x head_dim reshape provides some convenient free splitting, as it means we don't need to also
            # accumulate over the full hidden dim (the head dim is the contracting dim)
            for q_offs in range(0, q_size, block_q):
                # initialise a running max, and a running softmax denominator
                global_max = np.zeros((block_q, 1)) - float("inf")
                global_d = np.zeros((block_q, 1))
                # load the block of Q (in loading outside the inner loop, we aim to hold Q in a local cache and reuse it
                # over all of our serialised KV matmuls)
                q = Q[b, head, q_offs: q_offs + block_q, :]
                # each kernel launch (per core) iterates over a full row of KV - we could feasibly see how even this might need to be split across launches if our KV is enormous, as this accumulation is sequential.
                # If we did do that, the online softmax logic allows us to combine two separate partials
                for kv_offs in range(0, k_size, block_kv):
                    k = K[b, head, kv_offs: kv_offs + block_kv, :]
                    
                    # calculate the standard qk dot product for our block of Q and our first block of block-row KV
                    s = (q @ k.T) / np.sqrt(head_dim)
                    
                    # the local maximum for this block, used to subtract from qk in the softmax
                    local_max = np.max(s, axis=-1, keepdims=True)
                    # the local numerator for the softmax
                    local_n = np.exp(s - local_max)
                    # the running denominator - the denominator is the sum of S - max(S), the main trick in online
                    # softmax is being able to combine two separate sums over local denominators into the global 
                    # denominator, we won't actually use this inside the loop, it is accumulated and then divided
                    # once the full dot product has been computed
                    local_d = np.sum(local_n, axis=-1, keepdims=True)
                    
                    # consider that the dot product with V can just be done with the softmax numerator, and the 
                    # denominator is essentially a scalar 1/denom scalar that we can add after, so we can do the whole
                    # attention, and do the softmax scaling after we have the complete block.
                    
                    # don't immediately update the global max, the new max will be the same as the global max
                    # unless the local max is greater, in which case we will use the new max to later update
                    # the global
                    new_max = np.maximum(local_max, global_max)
                    
                    # this is the core of the online softmax: we can update the denominator calculation using
                    # e(m - max(local_m, m)) * d + e(local_m - max(local_m, m)) * local_d
                    # recall the denom is sum(exp(qk - max_qk)), the first term here changes the global max
                    # by exp(Δm) which adjusts the running sum if the max has changed, and the second term
                    # adjusts the local max approximation if the max has changed by by exp(Δm_local).
                    # the first term multiplies by the running sum(e(qk - max_qk)) and the second term 
                    # multiplies by the local sum to adjust it according to the difference between the 
                    # local max and the currently expected max. Over the whole operation, this is equivalent
                    # to the full denominator.
                    new_d = np.exp(global_max - new_max) * global_d + np.exp(local_max - new_max) * local_d
                    
                    # then we load V                    
                    v = V[b, head, kv_offs: kv_offs + block_kv, :]
                    
                    # This is the local numerator @ V (earlier I mentioned this is the same as the normal 
                    # softmax result @ V as long as we scale by the denominator at the end)
                    local_pv = local_n @ v
                    
                    # But of course, we can't just use the local numerator to update the running accumulator
                    # so the running numerator similarly to the denominator is scaled by the difference, 
                    # this updates the current estimate e(qk - m_local) . e(Δm_local) which is equal to
                    # e(qk - m_local + Δm_local) effectively just modifying the delta
                    scaled_pv = np.exp(local_max - new_max) * local_pv
                    
                    # Then we get the currently accumulated result
                    current_acc = result[b, head, q_offs: q_offs+block_q, :]
                    
                    # And apply the same trick, scale the current running accumulation over the blocks 
                    # by the Δm factor, and multiply it with the sum over the numerator @ pV, recall that
                    # this accumulation is happening because the KV seq dim is now the contracting dim for
                    # the p@V matmul in sdpa
                    scaled_acc = np.exp(global_max - new_max) * current_acc
                    
                    # After we scale our accumulator and scale our current result, we can update the accumulator
                    result[b, head, q_offs: q_offs+block_q, :] = scaled_acc + scaled_pv
                    
                    global_d = new_d
                    global_max = new_max
                
                # Divide by the accumulated denominator at the end
                result[b, head, q_offs: q_offs+block_q, :] /= global_d

    return result
                    

def mha_no_fa(Q, K, V, head_dim):    
    qk = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(head_dim)
    exp_qk = np.exp(qk - np.max(qk, axis=-1, keepdims=True))
    s = exp_qk / np.sum(exp_qk, axis=-1, keepdims=True)            
    result = s @ V
    return result
    
batch_size = 1
seq_len = 256
n_heads = 8
head_dim = 128
block_q = 128
block_kv = 128

Q = np.random.randn(batch_size, n_heads, seq_len, head_dim)
K = np.random.randn(batch_size, n_heads, seq_len, head_dim)
V = np.random.randn(batch_size, n_heads, seq_len, head_dim)

r0 = mha_no_fa(Q, K, V, head_dim)
r1 = simple_fa(Q, K, V, block_q, block_kv, n_heads, head_dim, batch_size, seq_len)

# They should be exactly equal, bar some possible floating point error
np.testing.assert_allclose(r0, r1)
```

The benefit of using flash attention is that while we still have to materialise Q and K in HBM, we no longer need to materialise the intermediate seq x seq QK tensor in memory, by accumulating serially split over cores in our accelerator, we can ensure that each block of Q is processed in full to produce a [n_heads_block, block_q, head_dim] block that never materialises the intermediate in memory, and only stores the partial final results of the full scaled dot product attention at any given time, and that partial Q and the blocks of Q, K and V can fit into the local SRAM for a given core.

Another really good thing to know about this: softmax makes the flash VJP (vector-jacobian product) practical for training, we can exchange the contraction along the key seq dimension with a local contraction along the depth dimension.


<!-- Based on notebook cells 20-23; case-study arithmetic corrected. -->

### Running case studies

Lets take Llama 8B as a specific case. Use the notebook's dimensions: D=4096, F=14336, 32 query heads, 8 KV heads, head dim 128, 32 layers, sequence length 8192 and vocabulary size 128256. Ignoring the small norm parameters, with separate input and output embeddings, this gives us approximately 8.030B parameters.

I use a batch size of 4 (~32K tokens) as a sensible default for the above, assuming we will use data parallel to get up to much larger batch sizes. Use BF16 weights and gradients, FP32 optimizer state and master weights, flash attention, and checkpoint the input to each transformer layer:

- Model state: 16 * 8.030B = ~128.48GB.
- Activation checkpoints: 2 * 4 * 8192 * 4096 * 32 = ~8.59GB.
- If we materialise the output logits in BF16: 2 * 4 * 8192 * 128256 = ~8.41GB.
- These together are ~145.48GB, before other live intermediates, communication buffers and allocator overhead. GB here is decimal.

Even so, that is quite a lot of required HBM, it wouldn't fit into a H100 (80GB HBM) and we would need to shard the model. We likely don't need TP - FSDP should be sufficient here, one layer alone only takes about 500MB after all-gather and the shards some fraction of the total memory. We'll calculate the exact requirement for FSDP in the FSDP section.

But for now, on a device with 192GB HBM, this leaves about 46.5GB for everything else. It is a plausible fit, not a measured peak-memory result. A batch size of 32 would already need ~197.20GB for model state and activation checkpoints alone, so that choice doesn't fit this setup.

What about compute time? To keep the arithmetic explicit, count the full square attention matmuls, ignoring the saving from causal masking. Per token, the transformer blocks take approximately 18B forward FLOPs, including GQA projections, the gated MLP and the two attention matmuls. Full-layer checkpointing takes this to about 4 * 18B training FLOPs. The output projection adds another 3B training FLOPs per token, giving ~76B in total. (This is a matmul estimate which leaves out softmax, norms, optimizer work and extra recomputation within flash attention.)

At an assumed peak of 2.25e15 FLOPs/s, 2T tokens would take about 784 days at peak, or ~1,567 days if we sustain 50% of that peak on these counted FLOPs.

Ok, so we don't want to do that, how do we cut our training run to something more reasonable? If we use 72 data-parallel replicas and sustain the same rate including communication, that cuts the estimate to ~22 days. Every parallelism we add is likely to add a bit of communication cost, which we will work hard to overlap but won't get it perfect every time.

Thats great, but now we have a different problem: with no gradient accumulation, we have a global batch size of 72 * 4 * 8192 = ~2.36M tokens. We need to check whether that batch size is useful for training and efficient for the hardware. We could lower the local batch size, or use model sharding so that some devices work on the same examples instead of adding more replicas.

## References

<ol>
  <li id="ref-1"><a href="https://jax-ml.github.io/scaling-book/sharding/">How to Scale Your Model — Sharded Matrices and How to Multiply Them</a></li>
  <li id="ref-2"><a href="https://jax-ml.github.io/scaling-book/transformers/">How to Scale Your Model — Transformer Math</a></li>
</ol>
