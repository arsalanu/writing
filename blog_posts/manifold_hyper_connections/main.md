---
title: "Hyperconnections"
date: 2026-01-30
tags: [transformers, training, architecture, residual-connections, normalisation, sinkhorn]
summary: "Giving the residual connection some character."
---

A standard residual connection in a transformer is an additive skip connection: At layer $n$, the output of a layer $n-1$ passes through unchanged from the previous layer output and gets added to the output of $n$. In the case where layer $n$ does not contribute (has zero or near-zero activation magnitude) the network does not collapse. Early layers' outputs are propagated additively into deeper layers. The ideal outcome of the residual connection is that activations remain stable and avoid gradient collapse with increased depth. On its own, this isn't guaranteed, and depends on where we put the pesky normalisations in our transformer layers:

Pre-residual normalisation (pre-norm) vs post-residual normalisation (post-norm) trades off between avoiding gradient vanishing and avoiding representation collapse:

![Pre-norm and post-norm](prepostnorm.png)

1. Post-norm: norm applied at the end of the layer, after the residual is added - thus reducing the influence of the hidden state on subsequent layers. This creates a vanishing gradient problem:
  - Normalisation happens after addition with the previous layer output.
  - The gradient at layer L is multiplied by gradients of all subsequent layer norms - with increased depth, the post normalised gradient becomes <1, and with compounded products this causes activation magnitudes to reduce to zero.
2. Pre-norm: norm applied at the start of the layer. This mitigates gradient norm explosion, but can lead to representation collapse deep into the model.
   - The normalisation of the input avoids gradient explosion (because activations don’t compound)
   - The residual is not normalised, and there is accumulation of residuals over layers.
   - This side channel can outweigh the normalised inputs because deeper layers stop contributing meaningfully to later activations which become dominated by the large residual stream.

For both variants, the architecture fixes the weighting between the layer’s input and its output, rather than learning how to use the residual stream and the layer output, it is implicitly hard-coded. Therefore, if later layers offer tiny contributions to the residual state, their contribution might disappear into the floating point abyss.

---

### What are hyper-connections <a href="#ref-1">[1]</a> ?

<figure>

![Hyper-connections (2024): arxiv.org/abs/2409.19606](hyperconnections.png)

<figcaption>Zhu et al. <a href="#ref-1">[1]</a></figcaption>
</figure>

THe fundamental idea behind hyper-connections is to re-design the residual connection so that it can be trained to apply the strength of connections required to richen the internal representations of the model (improve performance!).

### Learnable depth-connections and width-connections

<figure>

![Hyper-connections: depth connections](depthconnections.png)

<figcaption>Zhu et al. <a href="#ref-1">[1]</a></figcaption>
</figure>

**Depth connections =** **generalised residual connections:** assigning weights to connections between the inputs and outputs of each layer. To enable the model to apply different depth connections simultaneously, they increase the networks input to N copies, as in, replicate the residual connection and give it some learnable weights, and over the process of training the model can learn simultaneous useful channels of representation in the residual stream.

<figure>

![Hyper-connections: width connections](widthconnections.png)

<figcaption>Zhu et al. <a href="#ref-1">[1]</a></figcaption>
</figure>

**Width connections =** **information exchange between channels:**, allow information exchange between the hidden vectors within the same layer. 

Their experiments show that hyper-connections don’t meaningfully improve performance when n=1 (In which case the hyper-connection is just a scalar-weighted residual connection) - i.e., the weighting alone with separate channels doesn't produce meaningful change without the information-mixing element.

At n > 1, as well as improved performance, hyper-connections can (as well as adjusting residual strength) also rearrange layers either sequentially or in parallel (more on this later).

### Hyper-connections:

**Static** **hyper-connections**: Only involve the scalar-weighted sums, firstly entirely linear and independent of the input.

**Dynamic hyper-connections:** Allow the network to adjust connection weights that are dependent on the input. 

**Static hyper-connections**

1. First replicate the initial input to the model N times to form an initial “hyper hidden matrix” `[x] * N` 
2. For *k-*th layer, the input has a hyper hidden matrix from previous layer `X[k-1] = [x[k-1]_0 x[k-1]_1 x[k-1]_2 ... x[k-1]_N]` 
3. Sum the last hyper hidden matrix row-wise to get the final hidden state, which is passed through a final projection layer to produce the final output of the network (i.e., we don't need to produce the residuals in the final layer)

So, we are expanding the hidden states by a factor of N and passing a weighted sum of these into the layer, while propagating an exchanged residual to the next layer based on a weighted sum of the current residual and the output of the current layer.

**The matrix representation**

<figure>

![Matrix representation of hyper-connections](hcmatrix.png)

<figcaption>Zhu et al. <a href="#ref-1">[1]</a></figcaption>
</figure>

This view is an adjacency matrix of the connections made between the N residual states, the layer and the N residual states for the next layer. It forms e.g., for R=2, 8 connections, or `(N+1)^2 - 1` total scalar weights. 

|  | L[n] | rsd1[n+1] | rsd2[n+1] |
| --- | --- | --- | --- |
| L[n] | 0 | B1 POST | B2 POST |
| rsd1[n]→L | a[1,0] PRE | a[1,1] RES | a[2,1] RES |
| rsd2[n]→L | a[2,0] PRE | a[2,1] RES | a[2,2] RES |

                                  *In table: row → col relationship as “from X” → “to X”* 

Then, we can encode these connections into a simplified matrix form as $A_m$,  $B$, $A_r$

- $A_m$ = for the example this is the first column except for [0,0] - this is are the weights for the weighted sum on the input to obtain the input of the current layer
- $B$ = for the example, this is the first row except for [0,0] - These are the weights for the weighted sum of the output of the current layer applied to the residual for the next layer after all of the other weighted sums have been applied.
- $A_r$ = **skip connections:** for the example this is the 2x2 subset [1:2, 1:2] - this connects H and maps it to the next hyper hidden matrix `H’` as `H’ = A_r.T @ H`
    
    

**Dynamic hyper-connections**

Instead of static weights, the entries of the “hyper hidden matrix” can depend on the input x. That is to say: the weight is defined by the normalised initial hidden state weighted and then with an activation applied to it, then:

<figure>

![dynamic hyper-connections](dynamichc.png)

<figcaption>Zhu et al. <a href="#ref-1">[1]</a></figcaption>
</figure>

This works better than static hyper parameters, for which the application is purely a linear weighted sum, rather than a non-linear transformation, so the weights depend on the input. The sum part of the dynamic connection is a *non-input-dependent* static scalar weight.

The norm and activation are supposed to assist training stability (though it doesn’t look like the tanh helps that much from the results).

**Weight initialisation of hyper-connections is not random:** initialised to be equivalent to pre-norm, I think this makes sense because then the residuals can diverge from the baseline normalisation if needed.

---
We can also formulate pre-norm and post-norm equivalents in this hyper-connection form (n=1):

<figure>

![Pre-norm and post-norm expressed as hyper-connections](prepostnormhc.png)

<figcaption>Zhu et al. <a href="#ref-1">[1]</a></figcaption>
</figure>

Where the $\sigma$ represents the standard deviations of the input and output of a layer respectively, and $io$ is the covariance between them. Essentially, a regular residual connection forms a 2x2 hyper-connection of the above form, and a N=2 sized hyper connection is minimum (n+1)x(n+1) 

#### Layer reordering
Given a series of layers, they can be arranged sequentially or in parallel depending on how the hyper-connections are made:

<figure>

![Layer reordering](hclayerreorder.png)

<figcaption>Zhu et al. <a href="#ref-1">[1]</a></figcaption>
</figure>

Assuming specific hyper-connection matrices, we can rearrange them to apply the HC such that layers are arranged sequentially or in parallel, when the HC are arranged differently for odd and even layers, the NN will be arranged in parallel every two consecutive layers, which is similar to the arrangement of parallel transformer blocks.  

This is an interesting view for static architectural modifications like parallel attention-feedforward transformer layers. Where, instead of statically allocating layers which will learn to behave in a disaggregated manner, hyper-connections can fluidly take "the most appropriate form" - they can mutate the arrangement of layers through learned parameters in order to form any given arrangement.

### Compute:

The idea is that we can scale the residual to emulate a width that is N times larger than the model hidden dimension width, without actually increasing the model hidden dimension. The actual hyper-connection matrices are small, increasing N by a factor of N produces hyper-connection weights of `(n+1)^2 - 1` independent of `d` (hidden dim).

Because HC doesn’t *depend* on the layers input dimension alone (since it allows arbitrary scaling of effective parameters) it creates a new angle for creating simultaneous learned representations.

Although **despite the contraction of `N * d → d` in the forward pass, you need sufficient memory or recomputation to materialise the (quite large) intermediate activations for backpropagation.**

## "Manifold" hyper-connections <a href="#ref-2">[2]</a>

Defines Hyper-connections as:

`x[l+1] = H_res[l] * x[l] + H_post[l].T * F(H_pre[l] * x[l], W[l])` 

<figure>

![Hyper-connections formula in manifold hyper connections](mhchcformula.png)

<figcaption>Xie et al. <a href="#ref-2">[2]</a></figcaption>
</figure>

$H^{pre}$ is the residual weighted sum applied to the input to the layer $\mathcal{T}(x_l,W_l)$ - This is $A_m$ . Then, $H^{post}$ is $B$ and $H^{res}$ is $A_r$ (recall the table above for N=2). 

(same formulation as the original paper but they use different symbols 😠)

- $\text{b}$ = static components
- $\theta$ = linear projection parameters dependent on inputs
- $a$ = small learnable gating factors initialized to small values

With longer training, standard hyper-connections introduce instability because they are unconstrained and compromise "the identity mapping property":

- This is the idea that the residual passes through unchanged from the previous layer output and gets added to the layer’s compute. So that if the layer doesn’t contribute, the network propagates the full magnitude of the previous output through deeper layers to avoid losing signal.
- Multiplicative quality of hyper-connections results in compounding features, where HC doesn’t preserve the global mean of the activations - which causes training instability.
- The gradient of `y = F(x) + x` is `dy/dx = dF(x)/dx + 1`. Hyper-connections make that `+x` into `+ax` where a is learned or input-dependent, which can cause the gradient to vanish if `a` is unconstrained, and can result in unstable eigenvalues.
- The "doubly stochastic" matrix that is used in mHC enforces that the spectral norm of the gradients remains ≤ 1, meaning no explode (more on that later).

The idea is to take the $H^{res}$ component of the hyper-connection, which is the majority contributor to the loss, and constrain it so that it doesn’t cause gradient vanishing or explosion, so that we get signal propagation where activation mean is conserved. 

Ablations suggest $H^{res}$ yields the majority of the gain (this is the mixture of residuals from the components) - this also kind of makes sense because it produces the largest weighted sum of components.

Recall formula: `x[l+1] = **H_res[l] * x[l]** + H_post[l].T * F(H_pre[l] * x[l], W[l])`

> Effective signal propagation from layer l to L = $\prod^{L-1}_{i=1} \mathcal{H}_{L-1}^{res}$ 

In the original hyperconnectiosn, since this component is unconstrained, this mapping can deviate from the identity mapping, so activation magnitude can explode or vanish.

- **Amax gain magnitude:** Maximum absolute value of row sums of the mapping $\prod^{L-1}_{i=1} \mathcal{H}_{L-1}^{res}$ captures the worst case expansion of the forward pass, and the maximum absolute value of column sums captures worst-case expansion of backwards pass. Gain = 1 here means that the mapping behaves like the identity in terms of magnitude (conserves the signal) but here the gain is **~3000**, the claim therefore is that this is definitively unstable.
    - Reminder of why rows=forward, cols=backward: `y = sum(H[i,j] * x[i]) therefore row i -> output i, dL/dx = H.T . dL/dy therefore transpose means gradient with regards to activation corresponds to column.`

<figure>

![Manifold-hyper-connections learnable mappings](mhclearnablemappings.png)

<figcaption>Xie et al. <a href="#ref-2">[2]</a></figcaption>
</figure>

- Memory access cost: Increases by a factor of N. Since the H residual components involve learnable parameters → intermediate activations are needed for backpropagation, so activation checkpointing is needed to maintain memory usage. It also creates N-times more comms cost in pipeline parallelism.

### Manifold constrained hyper-connections:

Main idea: constraint the $H^{res}$ residual mapping onto a “specific manifold”

> *The original identity mapping ensures stability by enforcing H_res = $I$, it fundamentally precludes information exchange within residual stream, critical for maximising the potential of multi-stream architectures.*

So, restrict H_res to be doubly stochastic: a doubly-stochastic matrix is one with non-negative entries where rows and columns sum to 1. (AKA the *Birkhoff polytope*).

When n=1, doubly stochastic condition degenerates to scalar 1, recovering the original identity mapping. 

The following bit of maths is just saying that if you multiply the constrained matrix by a ones vector, you

<figure>

![alt text](mhc0.png)

<figcaption>Xie et al. <a href="#ref-2">[2]</a></figcaption>
</figure>

"Doubly stochastic":
- Makes row sums and column sums of the matrix positive and equal to 1.
- Bounds the spectral norm (amplification of the residual state relative to the input is always <= 1) therefore helps keep gradients stable.
- Doubly stochastic matrices are closed under matrix multiplication, so they remain stable as they propagate through the network.

**Formulation of mHC:**

Given input hidden matrix $x_l \in \mathbb{R}^{nxC}$ , following the original HC formulation
    
$$
\left\{
\begin{aligned}
\vec{\mathbf{x}}'_l &= \operatorname{RMSNorm}(\vec{\mathbf{x}}_l) \\
\tilde{\mathcal{H}}_l^{\mathrm{pre}} &= \alpha_l^{\mathrm{pre}} \cdot (\vec{\mathbf{x}}'_l \varphi_l^{\mathrm{pre}}) + \mathbf{b}_l^{\mathrm{pre}} \\
\tilde{\mathcal{H}}_l^{\mathrm{post}} &= \alpha_l^{\mathrm{post}} \cdot (\vec{\mathbf{x}}'_l \varphi_l^{\mathrm{post}}) + \mathbf{b}_l^{\mathrm{post}} \\
\tilde{\mathcal{H}}_l^{\mathrm{res}} &= \alpha_l^{\mathrm{res}} \cdot \operatorname{mat}(\vec{\mathbf{x}}'_l \varphi_l^{\mathrm{res}}) + \mathbf{b}_l^{\mathrm{res}},
\end{aligned}
\right.
$$
    
This is constrained as:
    
$$
\left\{
\begin{aligned}
\mathcal{H}_l^{\mathrm{pre}} &= \sigma(\tilde{\mathcal{H}}_l^{\mathrm{pre}}) \\
\mathcal{H}_l^{\mathrm{post}} &= 2\sigma(\tilde{\mathcal{H}}_l^{\mathrm{post}}) \\
\mathcal{H}_l^{\mathrm{res}} &= \operatorname{Sinkhorn\text{-}Knopp}(\tilde{\mathcal{H}}_l^{\mathrm{res}}),
\end{aligned}
\right.
$$
    
$\sigma$ = Sigmoid. 
      
This is essentially row and column normalization performed iteratively, (set to t_max = 20 in experiments). The reason for repeating these iterations is based on the Sinkhorn theorem, that is, if we normalised the rows of a matrix, then the columns, the rows would no longer have a magnitude of 1. Repeatedly applying these normalisations guarantees convergence to some unique doubly-stochastic scale of that matrix.
        
```python
def sinkhorn_knopps(t, iters = 20):
    dtype = t.dtype
    t = t.float()
    t = t.softmax(dim = -2)

    for _ in range(iters):
        t = F.normalize(t, p = 1, dim = -1)
        t = F.normalize(t, p = 1, dim = -2)

    return t.to(dtype)
```
Consider that when computing the gradient with respect to the input activations, the state matrix is transposed, so just doing row normalisation doesn't guarantee stability of the gradient norm. We want to normalise both directions to preserve stability through the gradient computation of the residual state. 

There are also a bunch of compute optimisations that this paper proposes, as DeepSeek papers almost always do, to fuse and pipeline operations sufficiently so that the optimisation is feasible. The core innovation here is the normalisation that allows the original hyperconnections to be feasible for large scale training.

## References

<ol>
  <li id="ref-1"><a href="https://arxiv.org/abs/2409.19606">Hyper-Connections (Zhu, et al.,)</a></li>
  <li id="ref-2"><a href="https://arxiv.org/abs/2512.24880">mHC: Manifold-Constrained Hyper-Connections (Xie, et al.,)</a></li>
</ol>
