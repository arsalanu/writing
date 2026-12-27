---
title: "Mixture of experts"
date: 2025-11-18
tags: [transformers, moe, training, shared-experts, top-k-routing, load-balancing, expert-choice]
summary: "Recording some MoE basics."
---

## Feedforward layers

Mixture of experts (MoE) architectures break down the feedforward layer by slicing the large feedforward hidden dimension into a number of sparse “experts”.

Take a typical two layer feed-forward module for a number of tokens (sequence length \* batch size) `T`:

```
f0<T, hidden_dim> = activation_fn(x<T, dim] @ f0.w<dim, hidden_dim>)
f1<T, dim> = f0<T, hidden_dim> @ f1.w<hidden_dim, dim>
```

The above represents the linear layers as generic matrix multiplications and omits the batch dimension, residual connection and any biases for brevity. `dim` represents the model hidden dimension size (this is the feature dimension size for the norms, embeddings, attention and classifier head layers). `hidden_dim` represents the feedforward layer’s hidden dimension size.

This feed-forward is the formulation from the original Transformer implementation. Modern LLMs often use the Llama-style 3-layer up/down/gate projection feedforward layer.

As a single layer in a single transformer block, for a single token-vector at index `t`, it looks like this:

```
scores<dim> = attn(x<dim>) + x<dim>
result<dim> = feedforward(scores<dim>) + scores<dim>
```

The feedforward dimension is usually on the order of 3-8x larger than the model `dim` :

Feedforward layers are also known as <strong>expand-and-contract</strong> layers.

The expansion projects the feature space into a higher dimensional space (read: larger vector to represent features per token) and then applies the non-linearity. Roughly speaking, this disentangles more complex features and increases the granularity of mappings that can be learned.

Not all of these higher dimensional features are preserved, or at least, not at the same granularity. Contraction condenses what “matters” in the higher dimensional space back into a more dense representation within the smaller model dimension. It “re-entangles” features: more features are combined into less directions in the latent vector to retain but not explicitly dedicate neurons to finer-grained concepts. This leads to individual neurons becoming more <em>polysemantic: </em>representing a <em>combination</em> of features rather than multiple features, to “simulate” the higher dimensional non-linear output in a lower dimensional space as well as possible.

The output being the model dimension allows it to be inserted back into the transformer’s residual stream. That means it allows the previous feature representations in the model (the input to the feedforward) to be combined with the result of this process through the residual connection.

Note that the prior attention layer is more concerned with relative information mapping. Attention encodes sequence level context into token feature representations, while the feedforward is token-position independent and invariant. Given that contextual information was encoded into each token’s feature space by the attention prior to the feedforward, the feedforward is then concerned with position-invariant understanding of that “attended” context for each individual token.

So feedforward layers expand token feature representations into a larger dimensional space, apply a non-linearity, and contract that information back into the model feature space.

Mixture of experts (MoE) architectures are primarily a computational efficiency optimisation, with feedforward parameters being broken down into distinct, sparse, lower dimensional sets of parameters. It is nevertheless useful to quickly inspect what information representations look like in the feedforward layer to understand why they work. MoEs seem a little counterintuitive at first glance: why does reducing the dimensionality of the projection for individual tokens which share the same input and output space work as well as creating a larger projection that is applied to <em>every</em> token?

Empirical observations on dense feedforward model activations show that they are inherently sparse; we do not necessarily need to apply <em>all</em> of that very large parameter space to <em>each</em> token. While the larger parameter space is important for the model’s expressiveness over a wide distribution, the amount of useful activations on a <em>per token</em> level is fairly sparse.

<figure>

![image-20251118-112451.png](image-20251118-112451.png)

<figcaption><strong>LLM breakdown 6/6: MLP</strong> <a href="#ref-1">[1]</a></figcaption>
</figure>

The above blog breaks this concept down by visualising the feedforward distribution at each step: the color bar is the activation count (for each feature per token) - post activation the majority of activations are centred around 0, which can be interpreted as weak or no contribution to a given output. We can use this to intuit some justification for why MoEs work well.

Different MoE architectures use different schemes (which we will mention later) but they all fundamentally do the same core thing: chunk the large “inner” hidden dimension of the feedforward layer and <em>route</em> individual tokens to one more of those chunks, rather than all of them, and apply an activation <em>locally on that chunk</em>, before combining the activated output back into the model feature space (which is not chunked!) for the rest of the model. From an efficiency perspective, this means that on a per-token basis we can use a much smaller matrix multiplications, while retaining (or even increasing) the full parameter count of the model.

That <em>sounds</em> pretty straightforward, and MoEs should work as well as dense models while reducing compute significantly, so maybe using them is an obvious choice?

<figure>

![image-20251118-112543.png](image-20251118-112543.png)

<figcaption>… Harley Schwadron <a href="#ref-11">[11]</a></figcaption>
</figure>

## MoE architecture

For a single expert in the MoE feedforward, the two layer feedforward looks like:

```python
f0<T, expert_dim> = activation_fn(x<T, dim> @ f0.w<dim, expert_dim>)
f1<T, dim> = f0<T, expert_dim> @ f1.w<expert_dim, dim>
```

where the `expert_dim` is usually a small division of a compute-equivalent dense feedforward hidden dimension. If a token is, for instance, routed to 2 experts out of 8 total experts, then the model only activates a quarter of its total parameters per token.

For a single token, the model level view looks like this:

```python
attn_scores<dim>  = attn(x<dim>) + x<dim>
expert_scores<num_experts> = softmax(gate(scores<dim>))
top_k_indices<k> = expert_scores.gather(topk(expert_scores<num_experts>))
# The result of each top-K expert is of shape <dim>, we reduce over 
# this dimension to get the final output and then add the residual.
result<dim> = sum(experts[top_k_indices](x), -1) + attn_scores<dim>
```

This is a pretty simplified view. In practice, different models have different implementations of:

- How the routing is done (softmax, sigmoid)

- How the experts are segmented (fine-grained, coarse grained)

- Whether or not to have “shared” experts independent of the top-K experts.

- How to balance load across experts (expert balance loss, loss-free balancing)

### Router

The gating function used in the router is:

$$
s_{i,t} = \sigma(u_t^Te_i)
$$

- $s_{i,t}$is the score for token $t$ at expert $i$

- $u_t^T$ is the input to the feedforward for each token at position $t$ over a full sequence length $T$

- $e_i$ which is sometimes called the “centroid” of the expert, is a learned projection over the model feature dimension to produce a mapping of tokens to the number of experts. In practise, $u_t^T e_i$ is implemented as a learned linear layer with weights $e_i$  with shape `[dim, num_experts]`

- $\sigma$ is the gating function used to produce the final scores.

Typically, the gating function ($\sigma$) used is a softmax function. This is the case for “classical” MoEs like the original Switch Transformer <a href="#ref-2">[2]</a> and G-Shard <a href="#ref-3">[3]</a>, and is also the case for GPT-OSS (at least according to their model card). DeepSeek V3 <a href="#ref-4">[4]</a>, however, uses a sigmoid function (so does Llama 4, but lets skip that one). The reason for this is likely linked to their use of loss-free balance routing using a bias term applied to the experts rather than an auxiliary loss (I’ll talk about that one in a bit) and they don’t really explain why well, but they do show that sigmoid empirically performs better under their expert bias based load balancing regime.

<em>Conjecture: it could be related to the fact that softmax causes the experts to compete over tiny probabilities while sigmoid allows each expert’s score to be in some sense decoupled from other experts, which perhaps works better for consistency over tokens’ choice of experts when applying the top-K, while softmax may be more likely to cause “flickering” in choice of experts, particularly when the experts themselves have not consolidated probabilities for certain “types” of tokens early in training.</em>

### Token choice vs expert choice routing

<figure>

![image-20251120-204735.png](image-20251120-204735.png)

<figcaption>Token choice vs expert choice routing <a href="#ref-5">[5]</a></figcaption>
</figure>

<strong>Token-choice</strong> routing: the router computes a score for a given token and picks its top-K experts, so any given token is routed to exactly K experts, and the expert load is determined by the scoring of the tokens. This routing requires some sort of expert level load balancing as there is no clear limit on how many tokens are routed to the same expert, which can result in severely imbalanced experts.

Note that some token-choice implementations do apply a number of token cap to experts, in which case some experts are dropped from a token’s choice if they are “full”. However, this is a bit of an artificial cap without some feedback network, and could lead to information loss and training spikes if the number of tokens getting dropped starts increasing and expert distribution does not improve.

<strong>Expert-choice</strong> routing: each <em>expert</em> chooses its tokens. We still compute scores for each token-expert pair, but instead of a token picking top-K experts, an expert picks its top-K tokens (set by some capacity factor). In this scheme, a token can be chosen by multiple experts. It can also be chosen by <em>no experts,</em> so the experts can in effect determine whether to ignore a particular token. It also means that instead of each token being routed to a fixed number of experts, it is routed to a variable number of experts. This is interesting because it means that if a token is particularly difficult or contains more useful information it can be picked by more experts than tokens for which a small number or directly fall through to the residual connection. It also inherently load balances the experts, which means we don’t need any expert level load balancing.

An important note: Expert-choice in this form breaks the <em>causal constraint</em> of language modeling. Expert-choice uses information from the whole sequence or batch for routing, which means gating for a given token is no longer a function of only previous tokens, and so not inherently causal. Since the expert routing is learned by the model, the model can potentially learn to infer future tokens during training (”token leakage”) which may interfere with next token prediction objectives for decoder-only models. It basically opens a route for the model to “cheat” during training with information it will not have during inference.

### Fine grained expert segmentation

<figure>

![image-20251118-112639.png](image-20251118-112639.png)

<figcaption>From DeepSeek-MoE <a href="#ref-6">[6]</a></figcaption>
</figure>

Fine grained expert segmentation means routing tokens to a larger number of experts by reducing the hidden dimension size of the experts. According to the DeepSeek-MoE implementation, using a larger number of smaller experts allows the specialisation of each expert to be decomposed into more specific and diverse types of knowledge. So, all the experts manage a similar knowledge distribution but each expert is significantly more focused on a particular specialisation.

We also increase the number of possible combinations of experts that can be computed for a token, given the top-K choice is increased by the same factor as the number of experts, this makes the combination of information for a given token orders of magnitude more flexible.



### Shared experts

Isolated shared experts that do not go through the top-K choice process are useful because they capture information that is common amongst tokens. Without a shared expert, common information amongst tokens is learned among all the experts, reducing their specialisation. Shared experts capture redundant information, which makes the chosen experts more parameter efficient.



### Load balancing

Token-choice MoEs need load balancing so they don’t suffer from expert collapse. This is when too many tokens or all tokens start getting routed to very few or even one expert, when this happens, the model struggles to learn further and experts do not learn diverse enough specialised knowledge and you end up wasting most of the parameters. Ideally we want tokens to be spread as evenly as possible across experts so that the model learns the distribution with as much fine grained specialisation as is available to the model.



#### Expert level load balancing loss

$$
\begin{gathered}
\mathcal{L}_{EB} = \alpha_1 \sum^{N'}{i=1}f_iP_i \\
f_i = \frac{N'}{K'T} \sum_{t=1}^T\text{[token } t \text{ selects expert } i \text{]} \\
P_i = \frac{1}{T} \sum_{t=1}^T s_{i,t}
\end{gathered}
$$

- $\alpha$ is a hyperparameter (expert level balance factor.

- $N'$ is the number of non-shared experts in total

- $K'$ is the number of non-zero gates

- $f_i$ is how many tokens selected this expert out of all tokens normalised by $\frac{N'}{K'T}$

- $s_{i,t}$refers to the result of the gating function for expert $i$ for token $t$.

Say $N' = K'$, then the sum over the indicator function for a given expert tells us how many tokens selected <em>this</em> expert. That means the loss value will be higher if tokens beyond a threshold select this expert, and each expert tries to minimise this loss.

Explicit expert balance losses like this which get added as a term to the model loss are sensitive as they affect the model loss itself, too much of the loss being dedicated to expert distribution results in less meaningful gradients corresponding to the language modeling task.

So, too big of a balance loss affects model performance on the desired task, and too small of a balance loss doesn’t sufficiently balance the experts.

In older implementations of DeepSeek, they suggest using very small values for $\alpha$ when using the expert balance loss. In DeepSeek V3, they forgo expert loss entirely and use a loss-free scheme for balancing the experts.



#### Device level load balancing loss

$$
\begin{gathered}
\mathcal{L}{DB} = \alpha_2 \sum^D{i=1}f'_iP'_i \\
f'_i = \frac{1}{\mathcal{E}i}\sum{j\in\mathcal{E}_i} f_j \\
P'i = \sum{j \in \mathcal{E}_i}
\end{gathered}
$$

Partition all routed experts into D groups, and deploy each group on a device, the device level loss formula looks the same as the token level loss, but is scaled by the number of experts on a device ( $\xi$ ). The $f$ factor here is the mean of “how many tokens selected all of the experts” and the $P$ factor is similarly the sum of $P_i$ for each expert in the group.

A note on <strong>node limiting:</strong> Deepseek also limits the number of nodes that a given token can be routed to. Restricting the number of nodes is likely a function of minimising bubble time in compute and communication stream overlapping. It is likely that the total paths that are affected by lower inter-node bandwidth is minimised while the number of nodes chosen per token is maximised to achieve a good compromise between token distribution and low bandwidth transfers. See <a href="#ref-7">[7]</a> .

#### Loss-free load balancing

As mentioned earlier, expert load balancing losses introduce undesired gradients in the loss term of the language model that are not directly related to the language modelling task.

Loss-free load balancing uses an expert bias term <a href="#ref-8">[8]</a> on top of the gating function scores that is explicitly <em>not learned</em> by the model. The biased scores modify the top-K scores according to the corresponding load of the expert for the current batch. This method requires keeping statistics for the load balance of the previous batch, and adjusts the bias for each expert according to the load that it previously incurred. If the load was high in the previous batch, then the bias is decreased, and vice-versa.

Since the biases themselves are not learned through backpropagation, they remain an external control mechanism adapted by the statistics tracked for the previous batch. Because of this, they don’t affect gradients during training.



#### Sequence-wise auxiliary loss

Alongside loss-free load balancing, DeepSeek also uses a sequence level balance loss <a href="#ref-4">[4]</a>, the formula for this is similar to the above balance losses, but is applied at a <em>sequence</em> level, so they add a small factor to the loss to counter extreme routing imbalance over a whole sequence.

These load balancing methods are not exhaustive. There are other variants of auxiliary losses that introduce things like:

- Capacity factors for the experts (token dropping) (ST-MoE) <a href="#ref-9">[9]</a>

- Router Z-loss to penalise large logits in the routing network (ST-MoE) <a href="#ref-9">[9]</a>

- Token dropping (DeepSeek-v2) <a href="#ref-10">[10]</a>

---

## References

<ol>
  <li id="ref-1"><a href="https://mikexcohen.substack.com/p/llm-breakdown-66-mlp">LLM breakdown 6/6: MLP</a></li>
  <li id="ref-2"><a href="https://arxiv.org/abs/2101.03961">Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity (Fedus, et al.,)</a></li>
  <li id="ref-3"><a href="https://arxiv.org/pdf/2006.16668">GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding (Lepikhin, et al.,)</a></li>
  <li id="ref-4"><a href="https://arxiv.org/abs/2412.19437">DeepSeek-V3 Technical Report (DeepSeek-AI, et al.,)</a></li>
  <li id="ref-5"><a href="https://arxiv.org/pdf/2202.09368">Mixture-of-Experts with Expert Choice Routing (Zhou, et al.,)</a></li>
  <li id="ref-6"><a href="https://arxiv.org/abs/2401.06066">DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models (Dai, et al.,)</a></li>
  <li id="ref-7"><a href="../deep_ep/#internode-communication-and-ibgda">DeepEP kernels — Internode communication and IBGDA</a></li>
  <li id="ref-8"><a href="https://arxiv.org/abs/2408.15664">Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts (Wang, et al.,)</a></li>
  <li id="ref-9"><a href="https://arxiv.org/abs/2202.08906">ST-MoE: Designing Stable and Transferable Sparse Expert Models (Zoph, et al.,)</a></li>
  <li id="ref-10"><a href="https://arxiv.org/pdf/2405.04434">DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (DeepSeek-AI, et al.,)</a></li>
  <li id="ref-11"><a href="https://www.cartoonstock.com/directory/f/free_lunches.asp">Harley Schwadron — Free lunch vending machine (CartoonStock)</a></li>
</ol>
