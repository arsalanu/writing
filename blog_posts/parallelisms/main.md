---
title: "Notes on distributed training: parallelisms"
date: 2026-01-10
tags: [transformers, training, parallelism, distributed-training, communication, collectives, expert-parallelism, tensor-parallelism, fsdp]
summary: "Rough notes on data, tensor, expert and pipeline parallelism."
---

First, lets describe a transformer without parallelisms. To make this simpler while still retaining a reasonable approximation of the compute involved, lets ignore the embedding and unembedding, and focus on the large matmuls in the transformer layer. We'll also fuse some matmuls into one operation that can be expressed cleanly to avoid repetition:

```text title="FORWARD" wrap
QKV[B, S, 3D]  = X[B, S, D] @ wQKV[D, 3D]
# split and reshape
As[B, H, S, S] = Q[B, H, S, h] @ K[B, H, h, S]
# scale + softmax + mask
Ao[B, H, S, h] = As[B, H, S, S] @ V[B, H, S, h]

# reshape
Xa[B, S, D]    = Ao[B, S, D] @ wO[D, D]

# residual
Xu[B, S, 2F]   = Xa[B, S, D] @ wUG[D, 2F]

# activation + elementwise mul gate
Xd[B, S, D]    = Xu[B, S, F] @ wD[F, D]
```
```text title="BACKWARD" wrap
# dY [B, S, D] = dL/dY (loss gradient)
dwD[F, D]       = Xu.T[F, BS] @ dY[BS, D]
dXu[B, S, F]    = dY[B, S, D] @ wD.T[D, F]

# elementwise mul grad + activation grad
dwUG[D, 2F]     = Xa.T[D, BS] @ dswiglu(Xu)[BS, 2F]
dXa[B, S, D]    = dswiglu(Xu)[B, S, 2F] @ wUG.T[2F, D]

# residual grad
dwO[D, D]       = Ao.T[D, BS] @ dXa[BS, D]
dAo[B, S, D]    = dXa[B, S, D] @ wO.T[D, D]

dV[B, H, S, h]  = As.T[B, H, S, S] @ dAo[B, H, S, h]
dAs[B, H, S, S] = dAo[B, H, S, h] @ V[B, H, S, h].T
# dU = softmax(As) * (dAs - rowsum(dAs * softmax(As)))
dK[B, H, S, h]  = dU[B, H, S, S].T @ Q[B, H, S, h]  # by (AB).T = B.T A.T
dQ[B, H, S, h]  = dU[B, H, S, S] @ K[B, H, S, h]

dwQKV[D, 3D]    = X.T[D, BS] @ dQKV[BS, 3D]

# dX = reshape(dQ)@wQ.T + reshape(dK)@wK.T + reshape(dV)@wV.T
dX[B, S, D]     = dQKV[B, S, 3D] @ wQKV.T[3D, D]
```
(`N` = number of devices)


### Distributed Data Parallelism

```text title="FORWARD" wrap
QKV[B/N, S, 3D]  = X[B/N, S, D] @ wQKV[D, 3D]
# split and reshape
As[B/N, H, S, S] = Q[B/N, H, S, h] @ K[B/N, H, h, S]
# scale + softmax + mask
Ao[B/N, H, S, h] = As[B/N, H, S, S] @ V[B/N, H, S, h]

# reshape
Xa[B/N, S, D]    = Ao[B/N, S, D] @ wO[D, D]

# residual
Xu[B/N, S, 2F]   = Xa[B/N, S, D] @ wUG[D, 2F]

# activation + elementwise mul gate
Xd[B/N, S, D]    = Xu[B/N, S, F] @ wD[F, D]
```
```text title="BACKWARD" mark=/>> [a-z_]+/ wrap
# dY [B, S, D] = dL/dY (loss gradient)
dXu[B/N, S, F]    = dY[B/N, S, D] @ wD.T[D, F]
dwD[F, D]{P}      = Xu.T[F, BS/N] @ dY[BS/N, D]
>> allreduce(dwD, [F, D]{P} -> [F, D])

# elementwise mul grad + activation grad
dXa[B/N, S, D]    = dswiglu(Xu)[B/N, S, 2F] @ wUG.T[2F, D]
dwUG[D, 2F]{P}    = Xa.T[D, BS/N] @ dswiglu(Xu)[BS/N, 2F]
>> allreduce(dwUG, [D, 2F]{P} -> [D, 2F])

# residual grad
dAo[B/N, S, D]    = dXa[B/N, S, D] @ wO.T[D, D]
dwO[D, D]         = Ao.T[D, BS/N] @ dXa[BS/N, D]
>> allreduce(dwO, [D, D]{P} -> [D, D])

dV[B/N, H, S, h]  = As.T[B/N, H, S, S] @ dAo[B/N, H, S, h]
dAs[B/N, H, S, S] = dAo[B/N, H, S, h] @ V[B/N, H, S, h].T
# dU = softmax(As) * (dAs - rowsum(dAs * softmax(As)))
dK[B/N, H, S, h]  = dU[B/N, H, S, S].T @ Q[B/N, H, S, h]  # by (AB).T = B.T A.T
dQ[B/N, H, S, h]  = dU[B/N, H, S, S] @ K[B/N, H, S, h]

# dX = reshape(dQ)@wQ.T + reshape(dK)@wK.T + reshape(dV)@wV.T
dX[B/N, S, D]     = dQKV[B/N, S, 3D] @ wQKV.T[3D, D]
dwQKV[D, 3D]{P}   = X.T[D, BS/N] @ dQKV[BS/N, 3D]
>> allreduce(dwQKV, [D, 3D]{P} -> [D, 3D])
```

The all-reduces in the backwards pass are required because we do not shard the parameters or optimizer states. The batch dimension becomes the contracting dimension when we calculate the weight gradients, so in order to get the full weight gradients on each rank, we must all-reduce.

Note though that this all-reduce is non-blocking, we can start executing it while continuing to execute the next gradient matmul - ideally we should be able to fully overlap the all-reduces with the matmuls and have the full gradients available for the optimizer step.

The main problem here is that we are replicating all of the parameters over all of the devices - we aren't saving any parameter memory at all. Instead, we're replicating parameters over every replica, which means we're doing a fair amount of redundant weight loading.


The real implementation looks slightly more complicated, DDP sets up *bucketing* - contiguous buffers for groups of parameters that are usually ~25MB, the point of these is to accumulate complete local grads for multiple parameters into a single bucket at a time and then all-reduce the whole bucket. This removes some of the quantisation effect (latency) of doing a separate all-reduce launch per parameter, and maximises bandwidth utilisation over the NIC. The next bucket will start accumulating immediately as the async all-reduce is launched.


### Fully sharded data parallelism

(`N*` = sharded in-memory, but all-gathered before compute)
(`{P}` = partial result, implies an all-reduce is needed before next usage)

```text title="FORWARD" mark=/>> [a-z_]+/ wrap
>> allgather(wQKV, [D/N*, 3D] -> [D, 3D])
QKV[B/N, S, 3D]  = X[B/N, S, D] @ wQKV[D/N*, 3D]
# split and reshape
As[B/N, H, S, S] = Q[B/N, H, S, h] @ K[B/N, H, h, S]
# scale + softmax + mask
Ao[B/N, H, S, h] = As[B/N, H, S, S] @ V[B/N, H, S, h]

# reshape
>> allgather(wO, [D, D/N*] -> [D, D])
Xa[B/N, S, D]    = Ao[B/N, S, D] @ wO[D, D/N*]

# residual
>> allgather(wUG, [D/N*, 2F] -> [D, 2F])
Xu[B/N, S, 2F]   = Xa[B/N, S, D] @ wUG[D/N*, 2F]

# activation + elementwise mul gate
>> allgather(wD, [F, D/N*] -> [F, D])
Xd[B/N, S, D]    = Xu[B/N, S, F] @ wD[F, D/N*]
```
```text title="BACKWARD" mark=/>> [a-z_]+/ wrap
# dY [B, S, D] = dL/dY (loss gradient)
>> allgather(wD, [F, D/N] -> [F, D])
dXu[B/N, S, F]    = dY[B/N, S, D] @ wD.T[D, F]
dwD[F, D]{P}      = Xu.T[F, BS/N] @ dY[BS/N, D]
>> reducescatter(dwD, [F, D]{P} -> [F, D/N])

# elementwise mul grad + activation grad
>> allgather(wUG, [D/N, 2F] -> [D, 2F])
dXa[B/N, S, D]    = dswiglu(Xu)[B/N, S, 2F] @ wUG.T[2F, D]
dwUG[D, 2F]{P}    = Xa.T[D, BS/N] @ dswiglu(Xu)[BS/N, 2F]
>> reducescatter(dwUG, [D, 2F]{P} -> [D/N, 2F])

# residual grad
>> allgather(wO, [D, D/N] -> [D, D])
dAo[B/N, S, D]    = dXa[B/N, S, D] @ wO.T[D, D]
dwO[D, D]{P}      = Ao.T[D, BS/N] @ dXa[BS/N, D]
>> reducescatter(dwO, [D, D]{P} -> [D, D/N])

dV[B/N, H, S, h]  = As.T[B/N, H, S, S] @ dAo[B/N, H, S, h]
dAs[B/N, H, S, S] = dAo[B/N, H, S, h] @ V[B/N, H, S, h].T
# dU = softmax(As) * (dAs - rowsum(dAs * softmax(As)))
dK[B/N, H, S, h]  = dU[B/N, H, S, S].T @ Q[B/N, H, S, h]  # by (AB).T = B.T A.T
dQ[B/N, H, S, h]  = dU[B/N, H, S, S] @ K[B/N, H, S, h]

# dX = reshape(dQ)@wQ.T + reshape(dK)@wK.T + reshape(dV)@wV.T
>> allgather(wQKV, [D/N, 3D] -> [D, 3D])
dX[B/N, S, D]     = dQKV[B/N, S, 3D] @ wQKV.T[3D, D]

dwQKV[D, 3D]{P}   = X.T[D, BS/N] @ dQKV[BS/N, 3D]
>> reducescatter(dwQKV, [D, 3D]{P} -> [D/N, 3D])
```

FSDP shards the parameters across the non-TP axes, and equally shards the gradients and optimizer states, this means that over the axis of data parallelism, each data parallel shard also contains a unique shard of the parameters. This is effectively only a memory saving operation, it doesn't save compute beyond data parallel. 

This is useful though, because it means we don't need to materialise all of our parameters in memory at once. We only all-gather the specific parameter tensors for the matrix multiplication being done. During the backwards pass, the weight gradients can be reduce-scattered instead of all-reduced, and the reduce-scatter results in the weight grads being sharded back across the same axis the parameters are sharded on (and the corresponding optimizer states). 

The forward pass all-gather is technically blocking for the operation that needs it, but all-gather can be fused with the preceding matmul **or** pre-fetched at an earlier stage. If we have enough HBM capacity to store, for instance, two layers' parameters, we can prefetch the parameters for the next layer ahead of time and not worry about load-time overlapping.


#### Performance calculations for DP


```python title="Python" wrap
D = 4096
F = 16384
n = 64
S = 2500
B = 1 * n

# assuming N shards = 64

bw = 900e9  # 900GB/s (NVLink BW)
peak_flops = 2.25e15  # 2.25PFLOPs @ bf16

# size we need to all reduce, 2 factor = bf16 (local bytes) - since we transfer the
# whole local data over every link
bytes_ = 2
global_data = bytes_ * 3 * F * D

# Because we multiply by num shards, these are the GLOBAL flops
# LOCAL FLOPs: 3 * 2 * 2 * F * D * B/n * S
# We do 4 matmuls, each has 2 * B/N * S * D * F FLOPs locally
compute_flops = 2 * (2 * B * S * D * 2 * F) + 2 * (2 * B * S * D * F)

# This is the global_data because the all-reduce time only depends on the global data and not the shards
all_reduce_comms_s = 2 * global_data / bw  # or 2 * (N-1)/N * local_data / bandwidth

# This uses the LOCAL flops, divide by n
compute_time = compute_flops / (peak_flops * n)

# 1. Are we compute-bound?
ai_ratio = compute_time / all_reduce_comms_s

# It doesn't make sense to compute arithmetic efficiency here
# because we are only checking the all-reduce compute time vs
# the matmul and not all of the IO, so I'm not sure if FLOPS/bytes
# is a good measure because our bytes only include the two all-reduce
# and not all of the data moving in and out during the ops.

ridge = peak_flops / bw

print("t_compute/t_comms: ", ai_ratio, "ridge: ", ridge)
```
```text title="Output" frame="terminal" wrap
t_compute/t_comms:  1.0 ridge:  2500.0
```


Generally, since `T ~= 2 * 2 * 3 * DF * max(1/w, BS/p)`

so when `local(BS)/peak_flops > 1/bandwidth`, or `local(BS) > peak_flops/bandwidth`
then we are compute bound.

This is a straightforward way to look at it: our batch size needs to be greater than the ridge point (FLOPs per byte) and everything scales linearly.

We can derive the local batch size by:
```text wrap
BS/n >= peak_flops/bandwidth
therefore BS >= peak_flops * n / local_bandwidth
```

For a TPUv5p or a GB200, we need to have a local batch size of approximately 2500 to make this viable, such that we are not comms bound by the async all-reduce.


For FSDP, our relative FLOPs and comms cost is pretty much exactly the same as data parallel because the all-reduce pair in the backwards becomes a pair of all-gather and a pair of all-scatter.

The forward, on the other hand, only contains 2 all-gathers (the cost of one all reduce) therefore requires 0.5x the comms cost for 0.5x the FLOPs cost, this means the calculation results in the same: if we're memory-bound in the backwards pass, we'll be memory bound in the forwards pass. 


### Tensor parallelism
Tensor parallelism is also doing parameter sharding, but instead of just sharding parameters and all-gathering before computation, we do the compute with the sharded tensors. Given a weight matrix, there are two ways to parallelise it that result in different output configurations that must then be handled. Assuming the input is currently not sharded, our two cases are:

- Column-parallel: Shard weights on the outer dimension - this results in a complete strip of the output per device. If we want the full output on device, we must all-gather after. The output of a given activation tensor matrix multiplied by a column parallel (AKA column linear) weight is sharded locally on the outer dimension.
- Row-parallel: Shard weights on the inner dimension - this results in a full partial shard on the given rank. If our input is not sharded, we would have to either all-gather the weights on the inner dimension beforehand, or discard some of the activations in memory to accumulate over an equivalent shard of the contracting dimension. Luckily, we don't have to do either of these things because if a row-parallel sharded matmul follows a column-parallel sharded one, the input is already sharded on its outer dimension, and the weight is now sharded on its inner dimension (hence the contracting dimension is equally sharded). We can do the matmul and produce a non-sharded partial on one rank. In order to get the full result, we need to all-reduce across all TP ranks. Alternatively, if sharding the output further is convenient for subsequent operations, we can use a reduce-scatter after the row parallel to get a complete shard on either output dimension.

```text title="FORWARD" mark=/>> [a-z_]+/ wrap
QKV[B, S, 3D/N]  = X[B, S, D] @ wQKV[D, 3D/N]
# split and reshape
As[B, H/N, S, S] = Q[B, H/N, S, h] @ K[B, H/N, h, S]
# scale + softmax + mask
Ao[B, H/N, S, h] = As[B, H/N, S, S] @ V[B, H/N, S, h]

# reshape
Xa[B, S, D]{P}   = Ao[B, S, D/N] @ wO[D/N, D]
>> allreduce(Xa, [B, S, D]{P} -> [B, S, D])

# residual
Xu[B, S, 2F/N]   = Xa[B, S, D] @ wUG[D, 2F/N]

# activation + elementwise mul gate
Xd[B, S, D]{P}   = Xu[B, S, F/N] @ wD[F/N, D]
>> allreduce(Xd, [B, S, D]{P} -> [B, S, D])
```
```text title="BACKWARD" mark=/>> [a-z_]+/ wrap
# dY [B, S, D] = dL/dY (loss gradient)
dwD[F/N, D]       = Xu.T[F/N, BS] @ dY[BS, D]
dXu[B, S, F/N]    = dY[B, S, D] @ wD.T[D, F/N]

# elementwise mul grad + activation grad
dwUG[D, 2F/N]     = Xa.T[D, BS] @ dswiglu(Xu)[BS, 2F/N]
dXa[B, S, D]{P}   = dswiglu(Xu)[B, S, 2F/N] @ wUG.T[2F/N, D]
>> allreduce(dXa, [B, S, D]{P} -> [B, S, D])

# residual grad
dwO[D/N, D]       = Ao.T[D/N, BS] @ dXa[BS, D]
dAo[B, S, D/N]    = dXa[B, S, D] @ wO.T[D, D/N]

dV[B, H/N, S, h]  = As.T[B, H/N, S, S] @ dAo[B, H/N, S, h]
dAs[B, H/N, S, S] = dAo[B, H/N, S, h] @ V[B, H/N, S, h].T
# dU = softmax(As) * (dAs - rowsum(dAs * softmax(As)))
dK[B, H/N, S, h]  = dU[B, H/N, S, S].T @ Q[B, H/Ν, S, h]  # by (AB).T = B.T A.T
dQ[B, H/N, S, h]  = dU[B, H/N, S, S] @ K[B, H/Ν, S, h]

dwQKV[D, 3D/Ν]    = X.T[D, BS] @ dQKV[BS, 3D/Ν]

# dX = reshape(dQ)@wQ.T + reshape(dK)@wK.T + reshape(dV)@wV.T
dX[B, S, D]{P}    = dQKV[B, S, 3D/Ν] @ wQKV.T[3D/Ν, D]
>> allreduce(dX, [B, S, D]{P} -> [B, S, D])
```

Tensor parallel can actually be implemented in a few different ways. Above, I show the implementation that shards each sequence of matmuls first column-linear (shard the outer dimension of the weight) and then row-linear (shard the inner dimension of the weights). This results in an all-reduce after each row-linear layer to reduce the partial, this all-reduce is blocking, so we can't do the next operation until this all-reduce completes. All-reduce is fairly expensive, so this is a bit annoying.

Sometimes the only way we can fit a model onto a single device after data parallelism and fully sharded data parallelism is not enough, is to use TP.

**One way to make tensor parallelism faster** is to separate the all-reduce into a reduce-scatter and an all-gather, and fuse the prior matmul with the reduce scatter, and fuse the all-gather with the matmul. All-gather works by receiving a shard of data at every hop from neighbouring ranks, there is no accumulation involved, so we can feasibly fuse it with the matmul by computing segments of the matmul while communication happens.

This is called "async TP" - I wouldn't call it truly asychronous, each overlapped communication is interleaved with the compute and dependent on the next stage. It is worth drawing a distinction between "fusing"/"overlapping" an operation with another, and truly "asynchronous" operations. In this case, we need to carefully tune our block sizes to balance the compute and communication involved. A way to deal with the quantisation effects of doing this is to use ping-pong scheduling rather than dedicated compute and comms streams - on one stream, compute must synchronise with the comms stream and start another kernel launch, and quantisation effects are magnified.

Take this sequence of operations in the above:

```text mark=/>> [a-z_]+/ wrap
dXa[B, S, D]{P} = dswiglu(Xu)[B, S, 2F/N] @ wUG.T[2F/N, D]
>> allreduce(dXa, [B, S, D]{P} -> [B, S, D])
dwO[D/N, D]     = Ao.T[D/N, BS] @ dXa[BS, D]
```

Instead, we could do:
```text mark=/>> [a-z_]+/ wrap
# Each device produces a partial of size D, if we locally partition the
# reduce-scatter such that one stage produces only a D/N partial, another stream
# can then NCCL::Send that D/N partial to a neighbouring rank while the free stream
# starts computing the next D/N partial. Recall the partial can freely be sharded
# on the outer dim, and summed elementwise with neighbouring ranks to replicate
# a typical ring reduce-scatter.
dXa[B, S, D]{P} = dswiglu(Xu)[B, S, 2F/N] @ wUG.T[2F/N, D]
>> reduce_scatter(dXa, [B, S, D]{P} -> [B, S, D/N])

# We could sync here
# Once we have a complete partial shard, each device has D/N complete result,
# we can use the reduce-scattered size to start the first matmul on the local shard
# and produce a partition of the final result on-rank, while receiving the next shard
# from a neighbouring rank - and so on, its the same process as the reduce scatter
# but in reverse.
>> all_gather(dXa, [B, S, D/N] -> [B, S, D])
dwO[D/N, D]     = Ao.T[D/N, BS] @ dXa[BS, D]
```

### Sequence parallelism: 
Another additional parallelism we can seamlessly combine with TP is **sequence parallelism** - note that this is not **context parallelism**, which is a different thing.

The point of SP is that TP does not shard on the batch dimension, intermediate operations like layer norms are not sharded, we can also shard these by slightly modifying what we do with the TP all reduce after the row-linear phase at the end of the stage.

Instead of:
```text mark=/>> [a-z_]+/ wrap
Xa[B, S, D]{P} = Ao[B, S, D/N] @ wO[D/N, D]
>> allreduce(Xa, [B, S, D]{P} -> [B, S, D])
```

We could instead do:
```text mark=/>> [a-z_]+/ wrap
Xa[B, S, D]{P} = Ao[B, S, D/N] @ wO[D/N, D]
>> reducescatter(Xa, [B, S, D]{P} -> [B, S/N, D])
```
Which would naturally shard the complete sequence across the sequence dimension, parallelising the layer norm and any other element-wise intermediate. The following operation in the original configuration receives:

```text wrap
# complete
Xu[B, S, 2F/N] = Xa[B, S, D] @ wUG[D, 2F/N]
```

Instead we need to: 
```text mark=/>> [a-z_]+/ wrap
>> allgather(Xa, [B, S/N, D] -> [B, S, D])
Xu[B, S, 2F/N] = Xa[B, S, D] @ wUG[D, 2F/N]
```

This is equivalent to an all-reduce over the two stages, and we save some extra compute over the intermediate ops (which can in general be just considered latencies).


#### Compute cost (TP)

The cost of the tensor parallel forward pass is one all-reduce for the feedforward and the attention. So what is the compute cost of doing this?


```python title="Python" wrap
D = 4096
F = 16384
n = 10
S = 4096
B = 4

bw = 900e9  # 900GB/s (NVLink BW)
peak_flops = 2.25e15  # 2.25PFLOPs @ bf16

# size we need to all reduce, 2 factor = bf16 (local bytes) - since we transfer the
# whole local data over every link
bytes_ = 2
global_data = bytes_ * B * S * D

compute_flops = (2 * B * S * D * 2 * F) + (2 * B * S * D * F)  # global
all_reduce_comms_s = 2 * global_data / bw  # or 2 * (N-1)/N * local_data / bandwidth
compute_time = compute_flops / (peak_flops * n)

ai_ratio = compute_time / all_reduce_comms_s
ridge = peak_flops / bw

print("t_compute/t_comms: ", ai_ratio, "ridge: ", ridge)
```
```text title="Output" frame="terminal" wrap
t_compute/t_comms:  0.98304 ridge:  2500.0
```


Lets model tensor parallel with `2BSDF` flops per linear layer in the model
```text wrap
t_math  = 6BSDF/(n . peak_flops)
t_comms = 2 * bytes * BSD/(bw)

t_math > t_comms =
6BSDF/nP > 4BSD/W
1.5 F/n > P/W
1.5 F > n * ridge_point
1.5 F/n > ridge_point
```

So the controlling dim for TP in the MLP is the feedforward dim. Since `1.5F/n > ridge point` when we are compute bound, then if our feedforward dim is 16384:

```python title="Python" wrap
F = 16384

nvl_bw = 900e9  # 900GB/s (NVLink BW)
peak_flops = 2.25e15  # 2.25PFLOPs @ bf16

ridge = peak_flops / nvl_bw  # ridge = 2500 over the network

# what parallelism size do we need to be compute bound? 1.5F/n < ridge => 1.5F/ridge < n (n > 1.5F/n)
# so we are compute bound at n < 1.5F/ridge,

n = 1.5 * F / ridge
print("n under which we are compute bound for 16384: ", n)

# On 8 devices, we need to do TP with a minimum F of :
ridge * 8 / 1.5
```
```text title="Output" frame="terminal" wrap
n under which we are compute bound for 16384:  9.8304
13333.333333333334
```

This will not end up depending on the precision of the computation, `C/W` will increase by 2x if we e.g., use half the bytes for our compute because the peak FLOPs/s for fp8 is 2x that of fp16, but since the comms cost is per byte our effective BW is 2x.

### Expert Parallelism

So far, the above parallelisms have dealt with models that use a dense feedforward layer. This is the typical SwiGLU or GPT style 2 or 3 layer MLP that the residual stream passes through.

For expert parallelism, we have to consider a similar shape trace but using a Mixture-of-Experts layer instead of a feedforward layer.

The expert routed output -> parallel expert matmul configuration is not immediately straightforward to describe as an einsum-equivalent expression because its batched on both dims in different ways, 

Assuming a fully local MoE (no expert sharding), consider the following variables (`E`, `nE` and `K` are new):

```text wrap
E  = Expert feedforward hidden dim
nE = Number of experts
K  = top-K experts chosen per token
B  = tokens (batch * seq)
D  = model hidden dim
``` 

Lets take just the first linear layer in the MLP acoss all of the parallel experts that are only sparsely activated per token.

For a single expert and assuming ideal load balance, we do: 
```text wrap
[(B * k)/nE, D] @ [D, E] -> [(B * k)/nE, E]
```

For multiple experts, we do:
```text wrap
nE * {[(B * k)/nE, D] @ [D, E]} -> nE * {[(B * k)/nE, E]}
```
    
which translates to `nE * 2 * (B * K)/nE * D * E` = `2BKDE FLOPs`
    
If we stack this down the expert axis:
```text wrap
[nE, (B * k)/nE, D] @ [nE, D, E] -> [nE, (B * k)/nE, E]
```

We get the above expression, where if
```text wrap
v = (B * k)/n, (n = nE)

then: [n, v, D] @ [n, D, E] -> [n, v, E]
```
which translates to `2nvDE FLOPs`, which expanded is exactly equivalent to the above `2BKDE FLOPs`.

Expert parallelism put very simply is just the idea that we can shard the individual experts over devices. We have a large number of experts, particularly in fine-grained MoEs, and we can place them over different devices. This has a consequence on the activations across the devices with different parameter shards. 

If we replicate the data across all of the devices we have sharded the experts over, we will get a routing conflict. Consider that if some root rank has some tokens that need to go to another rank's experts, the destination rank already has those tokens, and they are redundant storage. 

We could decide to just ignore that, and deal with the extra memory cost, but then we run into a problem with the combine. After the MoE, all of the results for a given token across all of its experts needs to be reduced, and if a token is processed by multiple experts on different ranks (and that token is stored locally to those ranks) we now need to get the results for that token from every other rank that processed it and do a weighted reduction across every rank that processed that token in order to have the result. This is now redundant computation as well as redundant memory storage.

Therefore, the way that EP is usually applied is as a natural axis of further data parallelism (such that we have different tokens across each EP shard). So EP will act as an additional data parallel axis, and we need to use a dispatch AllToAll and a combine AllToAll to route the tokens on one device to any other devices where their experts are, and route the processed tokens back to the original device to combine their results.

### Combining parallelisms and other parallelisms

#### Tensor parallelism + FSDP <a href="#ref-1">[1]</a>

We can assume that we have X devices, and we want to do FSDP over M devices and TP over N devices in a 2D mesh. For TPUs, this doesn't necessarily mean we will have 2D TPU mesh, one parallelism may be split over 2 axes, and the other across one, for example.

```text title="FORWARD" mark=/>> [a-z_]+/ wrap
>> allgather(X, [B/M, S/N, D] -> [B/M, S, D])  # sp->tp
>> allgather(wQKV, [D/M, 3D/N] -> [D, 3D/N])  # fsdp
QKV[B/M, S, 3D/N]  = X[B/M, S, D] @ wQKV[D, 3D/N]

As[B/M, H/N, S, S] = Q[B/M, H/N, S, h] @ K[B/M, H/N, h, S]
Ao[B/M, H/N, S, h] = As[B/M, H/N, S, S] @ V[B/M, H/N, S, h]

>> allgather(wO, [D/N, D/M] -> [D/N, D])  # fsdp
Xa[B/M, S, D]{P}   = Ao[B/M, S, D/N] @ wO[D/N, D]
>> reducescatter(Xa, [B/M, S, D]{P} -> [B/M, S/N, D])  # tp-sp
# note that we could reduce-scatter over S or D, whatever works
# best for the configuration.

>> allgather(Xa, [B/M, S/N, D] -> [B/M, S, D])  # sp-tp
>> allgather(wUG, [D/M, 2F/N] -> [D, 2F/N])  # fsdp
Xu[B/M, S, 2F/N]   = Xa[B/M, S, D] @ wUG[D, 2F/N]

>> allgather(wD, [F/N, D/M] -> [F/N, D])  # fsdp
Xd[B/M, S, D]{P}   = Xu[B/M, S, F/N] @ wD[F/N, D]
>> reducescatter(Xd, [B/M, S, D]{P} -> [B/M, S/N, D])  # tp-sp
```
```text title="BACKWARD" mark=/>> [a-z_]+/ wrap
# dY [B, S, D] = dL/dY (loss gradient)
# ff:
>> allgather(dY, [B/M, S/N, D] -> [B/M, S, D])  # sp->tp
dwD[F/N, D]{P}      = Xu.T[F/N, BS/M] @ dY[BS/M, D]
>> reduce_scatter(dwD, [F/N, D] -> [F/N, D/M])  # fsdp

>> allgather(wD, [F/N, D/M] -> [F/N, D])  # fsdp
dXu[B/M, S, F/N]    = dY[B/M, S, D] @ wD.T[D, F/N]

# now we need an all-gather because we have two axes sharded over N, we must all
# gather one, which is specific to TP+FSDP
>> allgather(Xa, [B/M, S/N, D] -> [B/M, S, D])  # sp->tp
dwUG[D, 2F/N]       = Xa.T[D, BS/M] @ dswiglu(Xu)[BS/M, 2F/N]
>> reducescatter(dwUG, [D, 2F/N] -> [D/M, 2F/N])  # fsdp

>> allgather(wUG, [2F/N, D/M], [2F/N, D])  # fsdp
dXa[B/M, S, D]{P}   = dswiglu(Xu)[B/M, S, 2F/N] @ wUG.T[2F/N, D]
>> reducescatter(dXa, [B/M, S, D]{P} -> [B/M, S/N, D])  # tp

# attn:
>> allgather(dXa, [B/M, S/N, D] -> [B/M, S, D])
dwO[D/N, D]{P}      = Ao.T[D/N, BS/M] @ dXa[BS/M, D]
>> reducescatter(dwO, [D/N, D] -> [D/N, D/M])

>> allgather(wO, [D/N, D/M] -> [D/N, D])
dAo[B/M, S, D/N]    = dXa[B/M, S, D] @ wO.T[D, D/N]

dV[B/M, H/N, S, h]  = As.T[B/M, H/N, S, S] @ dAo[B/M, H/N, S, h]
dAs[B/M, H/N, S, S] = dAo[B/M, H/N, S, h] @ V[B/M, H/N, S, h].T
# dU = softmax(As) * (dAs - rowsum(dAs * softmax(As)))
dK[B/M, H/N, S, h]  = dU[B/M, H/N, S, S].T @ Q[B/M, H/Ν, S, h]  # by (AB).T = B.T A.T
dQ[B/M, H/N, S, h]  = dU[B/M, H/N, S, S] @ K[B/M, H/Ν, S, h]

>> allgather(X, [B/M, S/N, D] -> [B/M, S, D])  # sp->tp
dwQKV[D, 3D/N]      = X.T[D, BS/M] @ dQKV[BS/M, 3D/N]
>> reducescatter(dwQKV, [D, 3D/N] -> [D/M, 3D/N])

# dX = reshape(dQ)@wQ.T + reshape(dK)@wK.T + reshape(dV)@wV.T
>> allgather(wQKV, [D/M, 3D/N] -> [D, 3D/N])  # fsdp
dX[B/M, S, D]{P}    = dQKV[B/M, S, 3D/Ν] @ wQKV.T[3D/Ν, D]
>> reduce_scatter(dX, [B/M, S, D]{P} -> [B/M, S/N, D])
```


#### FSDP and tensor parallelism compute cost

Consider that with FSDP and TP - we need (1) fsdp all-gather x2, (2) fsdp reduce-scatter x2 (3) tp all-gather+reduce-scatter (4) an extra TP all-gather x2.

FSDP moves the weights, TP moves the activations:
- As batch size gets smaller, TP gets cheaper because TP moves activations, but consider that FSDP is more expensive as we need to exceed the minimum batch size.
- Larger model sizes enable larger viable TP dims (feedforward size gets larger). It also enables FSDP given that batch size is sufficiently large.
- As batch size gets larger, FSDP gets cheaper because the weights can be sharded over more devices.

The way to think about this:

**1. Work out the total FLOPs and total network comms over the forwards and backwards (which has the most comms per FLOP?)**

$$
\begin{aligned}
\text{total\_flops}_{\mathrm{fw}} &= 8BSD^2 + 4BDS^2 + 6BSDF \\
\text{total\_flops}_{\mathrm{bw}} &= 2 \cdot \text{total\_flops}_{\mathrm{fw}}
\end{aligned}
$$

$$
\begin{aligned}
\text{total\_comms}_{\mathrm{fw}} &= \frac{4BSD}{M} + \frac{4D^2}{N} + \frac{3FD}{N} \\
\text{total\_comms}_{\mathrm{bw}} &= \frac{6BSD}{M} + \frac{8D^2}{N} + \frac{6FD}{N}
\end{aligned}
$$

```python title="Python" wrap
D = 4096
F = 16384
S = 4096
B = 256

M = 256  # FSDP
N = 8  # TP
bytes_per_element = 2  # bf16

bw = 900e9  # 900GB/s (NVLink BW)
peak_flops = 2.25e15  # 2.25PFLOPs @ bf16

total_flops_fw = 8 * B * S * D**2 + 4 * B * D * S**2 + 6 * B * S * D * F
total_flops_bw = 2 * total_flops_fw

total_comms_fw = 4 * B * S * D / M + 4 * D**2 / N + 3 * F * D / N
total_comms_bw = 6 * B * S * D / M + 8 * D**2 / N + 6 * F * D / N

devices = M * N
fw = total_flops_fw / (devices * bytes_per_element * total_comms_fw)
bw_pass = total_flops_bw / (devices * bytes_per_element * total_comms_bw)

print(f"Forward:  {fw:.2f} FLOPs/byte")
print(f"Backward: {bw_pass:.2f} FLOPs/byte")

# The forward is generally more comms bound for FSDP+TP
```
```text title="Output" frame="terminal" wrap
Forward:  1536.00 FLOPs/byte
Backward: 1843.20 FLOPs/byte
```

Ok so if we know this, we can focus on the comms of the forward pass, we need a better expression for this, so we only look at the feedforward as this is the most compute bound region.

$M$ = FSDP sharding, $N$ = TP sharding.

Consider a simpler 2 layer (2 bytes per el, bf16) forward pass:

$$
\begin{aligned}
T_{\mathrm{fsdp\ comms}} &= \frac{2 \cdot 2FD}{NWm} \\
T_{\mathrm{tp\ comms}} &= \frac{2 \cdot 2BSD}{MWn}
\end{aligned}
$$

Why? Because the total comms for one axis is the total size of travel on that axis: e.g.,

- for FSDP we have $\frac{2FD}{N}$ bytes total _over each TP shard_
- and we do $\frac{2FD}{NWM}$ per hop for each rank _over the FSDP shard_
- and as a result, over $(M-1)$ hops, we do $2 \cdot \frac{2FD}{NWM} \cdot (M-1)$ total time over hops $\approx \frac{4DF}{WN}$
- On a TPU with wraparound on a fully utilized axis, this is $2 \cdot 2 \cdot \frac{2FD}{NWM}$ per hop (twice the data per hop, over $M/2$ hops)
- and so, the TPU formula is $2 \cdot \frac{2FD}{WN}$
- **BUT** also, on a TPU, we may shard the FSDP axis (or either axis) over two _device_ axes
- This means the total formula (with `W=bidi BW`) is $2 \cdot \frac{2FD}{WNm}$ (where $m$ = **the number of axes on which we shard this parallelism**) because the number of axes used becomes a multiplier on the bandwidth.

```text wrap
total_flops          = 4BSDF
total_flops_per_rank = 4BSDF/MN

total_flops_time     = total_flops_per_rank/peak_flops OR total_flops/(M*N*peak_flops)
# making the assumption that we can totally overlap comms on either axis
total_comms_time     = max(T_fsdp_comms, T_tp_comms)
```

Then, we can formulate that the time we are comparing to: (`C = peak flops`) becomes compute bound when:

```text wrap
(4BSDF/MNC) > (4FD/NWm)
= BS/MNC > 1/NWm
= BS > M/m * C/W
```
So on the FSDP axis, we are compute bound when the batch size exceeds `M/m * C/W` where `C/W` is the hardware ridge point, and `M/m` is the FSDP axis/number of mesh dims

```text wrap
(4BSDF/MNC) > (4BSD/MWn)
= F > N/n * C/W
```

For TP axis, we are compute bound when the feedforward dim exceeds `N/n * C/W` where `C/W` is the hardware ridge point and `N/n` is the TP axis/number of mesh dims.

One other meaningful point: TP comms is just the residual size divided by the FSDP sharding, FSDP comms is just the feedforward weight size divided by the TP sharding (both with bidi BW in denominator).

**Our FLOPS are INDEPENDENT OF M and N.** So the optimal settings are simply the ones which minimise the comms, regardless, so if we write 

```text wrap
t_comms_time = max(4FD/NWm, 4BSD/MWn)
```

in terms of M (FSDP sharding) and X (total sharding) we get: 

```text wrap
X = MN; N = X / M

max(4FDM/XWm, 4BSD/MWn)
# and then we remove the commons:
4D/W . max(FM/Xm, BS/Mn)
```
Essentially, FSDP comms is monotonically increasing as M increases, and TP monotonically decreasing as M increases, so we get the minimum of this function when `tp_comms == fsdp_comms`, if we want to find an optimal M (fsdp shard):
```text wrap
FM/Xm = BS/Mn
FM/m  = BSX/Mn
M     = sqrt(BSXm/Fn)
```

#### Expert parallelism + FSDP and TP

- The `nE` factor per device is the total `nE` divided by the EP dim
- The batch dimension is also divided by the EP dim
- If we use FSDP and EP, parameter sharding is a modulo of the EP dim
- If we use FSDP and EP, then data sharding is a modulo of the EP dim

The last part can be a bit confusing, lets mix EP with all the parallelisms
that can affect this layer (FSDP, DP and TP) and look at layer 1 in the MoE:

```text wrap
local_weights             = [nE, D, E]

# In tensor parallel modules, the first layer is always column-parallel
tp_local_weights          = [nE, D, E/tp]
    MESH [(), (), (tp)]
fsdp_local_weights        = [nE, D/fsdp, E]
    MESH [(), (fsdp), ()]
ep_local_weights          = [nE/ep, D, E]
    MESH [(ep), (), ()]

fsdp_ep_local_weights     = [nE/ep, (D*ep)/fsdp, E]
    MESH [(ep), (fsdp/ep), ()]
tp_ep_local_weights       = [nE/ep, D, E/tp]
    MESH [(ep), (), (tp)]
fsdp_tp_local_weights     = [nE, D/fsdp, E/tp]
    MESH [(), (fsdp), (tp)]
fsdp_ep_tp_local_weights  = [nE/ep, (D*ep)/fsdp, E/tp]
    MESH [(ep), (fsdp/ep), (tp)]

local_batch               = [B, D]

# TP is col-pl, activations are unsharded and all-reduced from prior row-pl
tp_local_batch            = [B, D]
    MESH [(), ()]

# With FSDP, we must all-gather the weights
fsdp_local_batch          = [B/fsdp, D]
    MESH [(fsdp), ()]

# With EP, we must shard the activations across the expert dim
ep_local_batch            = [B/ep, D]
    MESH [(ep), ()]

B_SHARD                   = max(fsdp, ep, dp)
fsdp_ep_local_batch       = [B/(B_SHARD), D]
    MESH [(B_SHARD), ()]
tp_ep_local_batch         = [B/ep, D]
    MESH [(ep), ()]
fsdp_tp_local_batch       = [B/fsdp, D]
    MESH [(fsdp), ()]
fsdp_tp_ep_local_batch    = [B/(B_SHARD), D]
    MESH [(B_SHARD), ()]
```

Consider that for the batch dimension, EP, FSDP and DP lie on the same dimension that means that we can have for instance an EP degree, which defines our expert level sharding, and for an FSDP degree, which defines in-parameter sharding. The non-MoE parts of the model shard by FSDP degree, while the EP modules shard  parameters _within_ groups of experts, for example:

```text wrap
FSDP = 8

attention projection batch / weight
    = [B/8, D] [(fsdp), ()] / [D/8, D] [(fsdp), ()]
moe weight
    = [B/8, D] [(fsdp), ()] / [N, D/8, E] [(fsdp), ()]

FSDP = 8, EP = 2

attention projection batch / weight
    = [B/8, D] [(fsdp), ()] / [D/8, D] [(fsdp), ()]
moe batch / weight
    = [B/8, D] [(fsdp), ()] / [N/2, D/4, E] [(ep), (fsdp/ep), ()]

FSDP = 8 EP = 8

attention projection batch / weight
    = [B/8, D] [(fsdp), ()] / [D/8, D] [(fsdp), ()]
moe batch / weight
    = [B/8, D] [(fsdp), ()] / [N/8, D, E] [(ep), ()]
```


### Tensor parallelism and pipeline parallelism

TP requires an all-reduce that is blocking and must be overlapped with a lot of tuning in order to even get into the optimal compute region for training. In order to be compute bound over a reasonably high bandwidth link like NVLink (900e9 bytes/s on GB200) - for a typical 8B model feedforward size of 16K we need to shard over at most something like 8 devices to be compute-bound. That is one node, and what if we used a lower bandwidth region over the multi-node? with Infiniband interconnects, aggregate bandwidth on the leaf regions from device to device is only 50GB/s, whereas NVL is 900e9 P2P, if we change our formula to use this lower rate, we will always be comms bound.

We could only expedite the TP over the node scope if the size of the feedforward layer grew massively (as in an extremely large dense model).

### Some performance considerations

What are the things we generally would really like to know before we train our model?

#### Cost of individual parallelisms:
- DP: Low cost, fully overlappeable, local `BS > 2500`.
- FSDP: Low cost, fully overlappeable, local `BS > 2500`, the comms time depends on the weight size, but compute to comms only depends on the batch size.
- TP: Higher cost, complex overlap, the total _comms time_ for TP depends on BS, but the ratio of compute to comms only depends on the feedforward dim, FF dim of 16K is compute bound at up to 8-10 devices, and the scale appx. linearly increases. If our node domain extends beyond this, we can do TP for as long as we don't depend on the DCN or the IB BW, where this may become prohibitive. Also, all-reduce is around 50% of peak BW on GPUs, and is not cleanly overlapped, so the number gets lower.
- PP: Bubble cost. Link (send/recv) cost is low, but latency and bubble time is high. PP also adds complexity. It makes sense to TP shard inside the PP stage, and keep all-reduce local, this helps since we can be compute bound independently of batch size. If we DP shard inside the PP stage, we need to consider when we synchronise gradients across DP ranks. If we all-reduce after every microbatch, our per device microbatches need to be sufficiently large to be compute bound, which also increases the processing time per microbatch and hence the bubble time for PP. E.g., say we have 4 microbatches and 4 stages, and our DP requirements per microbatch extend to ~2.5K tokens, we need ~10K tokens per DP rank per batch. We can get around this by accumulating gradients locally over the microbatches and only all-reducing once per batch, although this gives us less opportunity to overlap the all-reduce with the backwards pass. If we use FSDP we still need to consider the cost of gathering weights per microbatch. So we want more microbatches to reduce the bubble overhead, larger microbatches to amortise the comms, but we also want to keep the global batch size below the critical batch size.
- Instead if we want even bigger batches, we should do PP within DP shards, large as we can per microbatch, and do the all-reduce across devices.

GPU and TPU networking differs a lot <a href="#ref-2">[2]</a>:
- 2D or 3D tori vs hierarchical bandwidth network
- Sending a message between two TPUs must pass through every intervening TPU, GPU switch is A2A in NVL domain
- Scaleout: IB switches connect multiple nodes: gives us a fat tree that gives us a full bisection bandwidth regardless of scale.
- Leaf switches and spine switches at the scaleout level
- H100 has 4 NVSwitch connected to all 8 GPUs with `18 x 25GB/s` outgoing links per GPU - so outgoing = `18 x 25 = 450GB/s`, BiDI = `18 x 25 x 2 = 900GB/s`
- Whereas B200 has 900GB/s outgoing, 1.8TB/s bidirectional.

So for a Blackwell GPU:
- We have 900GBps GPU-GPU BW, with 18 NVLink ports per GPU, through 50GB/s over each of the 18 NVLink ports. The GB200 NVL72 NVLink domain is 72 GPUs with 9 switch trays, each with 2 NVSwitch chips.

For a Hopper, for example:
- Each node has 4 switches
- Each switch has `64 x 25e9` (1.6TB/s) unidirectional bandwidth
- Over all switches: `4 * 1.6TB/s = 6.4TB/s` bandwidth at the switch level.
- But each GPU can only have at most 450GB/s outgoing bandwidth so the peak BW is 3.6TB/s (`450 * 8`)

**Bisection bandwidth: This is the smallest bandwidth available between any partition of the network.**
If we split a network into two halves: how much BW crosses between halves? This includes flow in both directions.
If we take an 8xH100 node, any even partition has 4 GPUs per half, egress of `4 x 450GB/s` to other half, and that gives us `8 x 450GB/s` of bytes across the partition (3.6TB/s of bisection BW)

Topology of a GPU network beyond a node is less standardised. Nvidia may use the DGX superpod architecture: using Infiniband. But customers can customise the node level network topology as needed.

**Scalable Unit:** Each set of a number of nodes (32 for hopper) is a scalable unit (or a rack). **Within a rack, we share a single layer of leaf switches**, in the fat tree, this is **2 levels** of bandwidth regions. Consider that for GB200, the scalable unit is 72 but it is MNNVL.

**General points for GPU collectives**:

```text wrap
T_allgather = T_reducescatter = (N-1)/N . bytes/egress_bandwidth
```

AG and RS are done in a ring at the node level. GPUs can be ordered arbitrarily because they are connected all-to-all. Each hop costs `bytes/(N*bandwidth)` and do `N-1` hops. The AllReduce formula is the same as before, 2x the above.

If our array is very small and we are concerned about latency: we can do a tree reduction over `log(N)` hops instead of `N-1`. THe total number of bytes sent and BW is the same, but consider that on a GPU a tree reduction can more easily do the hops over arbitrary nodes as it is connected A2A.

Latency essentially scales with number of hops, so that is:
```text wrap
t_min * (N - 1)
```

**The general formulation for all-to-all on a GPU**

```text wrap
T_alltoall = (N - 1)/N**2 * B/bandwidth
```

GPUs within a node have all to all connectivity, so all to alls are quite easy. Each GPU sends directly to destination. Within a node, a GPU has `B/N` bytes, and sends `B/N^2` bytes to `N-1` nodes.

On a TPU (in the one-dimensional torus case), the cost is `B/4W`:

```text wrap
t_total = global_bytes * max_mesh_axis / (4 * N * bw[bidi])
```

The shard factor is not reducible here, because it isn't a ring in the normal sense, we need to send something directly to every node. On TPUs, we can do it as a ring that transfers and keeps per device. 

For MoEs: we want to do a sparse or ragged A2A, where at most k of N shards on the output dim are non-zero. So we have `BK/N` per device, and we want approximately `BK/N` on every other device. The cost is then:

```text wrap
(N-1)/N * min(k/N, 1) * B / (W*N)
```
Consider that a device may not have tokens that route to _every_ expert, they may route to only a few.

**Empirical bandwidth**

Realistically, TPUs can achieve close to peak bandwidth at much lower packet sizes than on a GPU. Without **in-network reductions**, GPUs achieve close to 50% all-reduce efficiency. That means if we could have been theoretically compute bound on 8 devices for our TP setup, we can likely only shard across closer to 4 devices.

SHARP is an in-network reduction <a href="#ref-2">[2]</a>: network switches themselves are capable of doing the reduction and multicasting the result to multiple target GPUs. 

<figure>

![image.png](sharp_allreduce.png)

<figcaption>How to Scale Your Model <a href="#ref-2">[2]</a></figcaption>
</figure>

AllReduce without sharp is `~= 2 * (N-1)/N * B / W`, with sharp, we are just sending bytes, no reduce scatter and no all gather, and the switch adds them and sends them back. This also reduces the network latency of having to repeat the hops for the reduce scatter and the all-gather.

**Cross-node thinking**

Over the node, reductions are done over a tree. We can think of reducing as bottom up - we start within a node, then at the leaf level, and then at the spine level.

This allows us to communicate less data overall (especially for a reduction, because we reduce locally before reducing at the next depth)

1. First approximation: full bisection bandwidth, roughly the buffer size in bytes divided by the node egress bandwidth regardless of any details of the tree reduction (400e9 on a H100):

```text wrap
T_ag_or_rs = B / W_node_egress
```

There are 8x400Gbps IB links egressing every node, and 400GB/s out of every node. This is like doing a ring reduction over every ode in the cluster. We can always construct a ring with a given node egress bandwidth between any two nodes and do a normal reduction.

The node level reduction will almost never be the bottleneck, it has higher overall BW and better latency.

In general: 

```text wrap
T_total = max(T_node, T_scaleout) = max(B / W_gpu_egress, B/W_node_egress)
```

We can be more precise in noting that we are effectively doing a ring reduction at every layer in the network:

```text wrap
T_ag_or_rs = bytes . max((D[i] - 1) / (D[i] * W_link[i]) for i in depth)  # over all BWs over depth
```

Using this we can calculate the available AG or RS bandwidth as:
```text wrap
min(D[i] * W_link[i] / (D[i] - 1))
```
which is the minimum bandwidth for a given topology.

```text wrap
D_node  = 8  (W_link = NVLink = 450GB/s)
D_leaf  = 32 (32 nodes in a rank, W_link = 400GB/s)
D_spine = 4  (4 racks in a superpod = 12.8TB/s (8 * 32 * 2))
```
Hence the overall AG or RS BW is `min(node, leaf, spine)` calculation using the depth and bandwidth link as above.

It will be slightly lower with SHARP because the factor does not involve the `(N-1)/N` factor. We would also need to enable IB-level SHARP switches.

**All to all cross-node**

All to alls are not hierarchical like AR. If we want to send data across nodes to all GPUs, we can't use the full bisection BW at the node level, if we have an N-way A2A that spans `M = N/8` nodes

```text wrap
T_a2a_scaleout = (M - 1)/M^2 * B / W_node_egress ~= B / (M . W_node_egress)
```

`M = N/8` means that the data being sent across the nodes is different for every device inside the node. Which means the bandwidth of doing that transfer is lower by a factor of the number of GPUs on the node. This is a >4x degradation.

H100 superpod architecture

- Node = 8 GPUs, 6.4TB/s full duplex BW, 3.6TB/s cable BW, 450GB/s collective BW
- SU (leaf) = 256 GPUs, 32 nodes each with 8 GPUs - 25.6TB/s full duplex switch BW, 12.8TB/s cable BW, 400GB/s collective BW
- Spine = 1024 GPUs (4 SUs) - 51.2TB/s switch BW, 51.2TB/s cable BW, 400GB/s collective BW

Collective bandwidth is the effective bandwidth at which we can egress either the GPU or the node. It is the bisection bandwidth `* 1/N`

**Consider reductions when an array is sharded over a separate axis**

Now we have a tensor sharded in such a way that we need to all-reduce over one axis, while the other axis is sharded over some other parallelism dim.

On TPUs the overall cost of this operation is reduced by a factor of the shard size, since we send 1/Y as much data per axis. On GPUs the cost depends on which axis is the inner one (intra-node or inter-node) and whether the shard spans beyond a node.

Take

```text wrap
allreduce_x(A[I_y, J]{P_x})

T_node_comms     = B / W_gpu_egress * 1 / min(Y, D_node)
T_scaleout_comms = B / W_node_egress * D_node / max(D_node, Y)
T_total          = max(T_comms_at_node, T_comms_in_scaleout)
```

N is the number of GPUs and `D_node` is the number of GPUs in a node (node degree), if `Y < D_node`, we should get a win at the node level but no reduction in overall runtime. If `Y > D_node`, we get a speedup that is proportional to the number of nodes the sharding spans.

The general rule for a tree all-gather:

```text wrap
t_ag_or_rs_comms = B . max(S[i-1] * (D[i]-1) / (D[i] * max(Y, S[i-1]) * W_link[i]))
```
Where `S[i] = M * N * ...`, that is, the size of the subnodes below level i in the tree. This is roughly saying that the more nodes we span, the greater bandwidth we can achieve within a node.

**Parallelisms considerations on GPUs**

Generally:

- H100: 8 GPUs per node / 450e9 NVL egress BW / 400e9 IB egress BW per node
- B200: 8 GPUs per node / 900e9 NVL egress BW / 400e9 IB egress BW per node
- GB200: 72 GPUs per "node" (MNNVL) / 900e9 NVL egress BW / 3600e9 IB egress BW

DP and FSDP involve either a weight all-reduce or a reduce scatter + all gather in the backwards pass, since they have the same cos, to be compute bound for pure DP or FSDP without in-network reductions:

```text wrap
T_math  = 8BDF / XC (4 matmuls * mac factor = 8)
T_comms = 8DF / W_collective (2 bytes * allreduce 2x factor * 2 all reduces = 8)
```

We need `B/X > C / W_collective`, which is either the GPU or node level egress bandwidth

Within a node, we need per-GPU batch size > 2200
WIthin an SU or at spine level, we need > 2475

The number on a TPU goes down with the number of axes we maximise, so with all 3 maximised we can get 3x BW and reduce the per device batch size to 850 or so. 

With in-network reductions, we can go to 2x the AR bandwidth.But this doesn't work for the FSDP case where the AG and RS are disjoint.

For an MoE:

```text wrap
T_math = 8kBDF/XC and 2comms = 8EDF/W_coll (E = E experts, and k experts per token)
```

which inflates the per GPU token batch size by a factor of `E/k`,i.e., `B/X > E/k * C/W_coll`, if the model is very sparse, this become something like 80K per device, thats not viable, (or maybe it is, if we can fit 32x4096 on device). **Your effective optimal batch size per device becomes multiplied by the inverse of the activation ratio.**

Tensor parallel requires an all gather and reduce scatter over the activations, which we need to overlap with the MLP FLOPs.

```text wrap
T_math  = 2 . 2 . BDF / YC
T_comms = 2 . 2 . BD / W_coll
```

which gives us the rule `Y < F . W_coll / C`

The number of devices must be less than feedforward size / ridge point (with collective BW) - usually close to 8 on a H100, on GB200 it is closer to 5.

Pipeline parallelism splits layers across nodes with a very low comms cost, we send a microbatch of activations every couple of layers. Pipelines suffer from pipeline bubbles, minimised with dualpipe and zero bubble strategies.

Overall comms cost with V microbatches and Q stages, we need to do:

```text wrap
T_comms_per_hop = 2BD / (W . V) and V + Q - 2 hops in total
T_comms         = 2BD/WV * (V + Q - 2)
Per layer comms = 1.5 * 2BD/W * 1/layers
```

That is the residual stream batch bytes, divided by the number of micro batches, with hops equal to the number of microbatches and stages

Per layer, we get to divide the amount of comms we need for each layer which gives us almost no cost.

The main thing is that the comms for PP don't really affect the model - the send/recv cost is for the most part negligible when composed with other parallelisms. Its the bubble cost that becomes a multiplier on your compute efficiency, depending on how much of the overall schedule is bubble time, this is significant added latency. The head latency and tail latency can add up to `2 * microbatch_time * (num_stages - 1)`, can be approx 4x.

Bubble time from Zero Bubble paper <a href="#ref-3">[3]</a>: 
```text wrap
p = num_stages
b = micro_batch_size
A = attn_heads
S = seq_len
H = hidden_dim

@ M_b     = memory needed to store activations for one activation backwards pass
@ M_w     = memory needed to store activations for one weight backwards pass

@ T_f     = runtime of forward pass per microbatch
@ T_b     = runtime of backwards activation pass per microbatch
@ T_w     = runtime of backwards weight pass per microbatch

@ F flops = 16BSHH + 8BSHH + 4BS^2H = BSH(24H + 4S)
@ B flops = BSH(24H + 8S) ~BS(34H + 5AS) activation memory needed
@ W flops = BSH(24H) ~32BSH activation memory needed

_1F1B_bubble_size  = (p-1)(T_f + T_b + T_w)
_zB_H1_bubble_size = (p-1)(T_f + T_b - T_w)
_zB_H2_bubble_size = (p-1)(T_f + T_b - 2T_w)
```

One batch takes n microbatches fw + bw time + bubble time, and so the bubble time just becomes an additional factor on your model design.

### Some basic principles
1. Establish hard constraints:
    - Model memory requirement
    - Per layer memory requirement
    - Activation memory per token per layer
    - How many GPUs have we got?
2. Determine model parallelism because its the most constrained, we have a small limit.
    - Use TP or EP, if expert FFN width satisfies `F > C/W_nvl`, EP within a node is viable
    - Use FSDP: if local batch size can stay large enough, and the model fits with FSDP onto enough
    shards to use the global batch size over a number of devices, then just use FSDP
3. Check memory after TP/EP/FSDP:
    - FSDP needs large per GPU batch to overlap weight gathers
    - If the model cannot fit with FSDP + TP
    - Use PP to reduce the local memory to a single stage, pick minimum PP stages + microbatches to fit the model.


- Every pipeline stage exists as multiple replicas across the data parallel phase. Each replica of a given stage processes a different subset of data.
- On the physical mesh, DP can span the lowest bandwidth network, PP vertical pass spans a slightly higher bandwidth network
- TP reduces per GPU compute per layer (as does EP) an EP can handle slightly more bandwidth, TP needs high bandwidth
- FSDP keeps full compute regardless, the all-gather is full size no matter what. TP comm scales with batch size, FSDP comm does not scale with batch size.
- If the whole _model_ doesn't fit on a GPU, you might be able to get away with FSDP if a large enough batch fits.
- If a _layer_ doesn't fit on a GPU, you _need_ tensor parallel.

## References

<ol>
  <li id="ref-1"><a href="https://jax-ml.github.io/scaling-book/training/#combining-fsdp-and-tensor-parallelism">How to Scale Your Model — Combining FSDP and Tensor Parallelism</a></li>
  <li id="ref-2"><a href="https://jax-ml.github.io/scaling-book/gpus/">How to Scale Your Model — How to Think About GPUs</a></li>
  <li id="ref-3"><a href="https://arxiv.org/html/2401.10241v1">Zero Bubble Pipeline Parallelism (Qi, et al.,)</a>, Tables 1 and 2</li>
</ol>
