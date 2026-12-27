---
title: "Looped transformers"
date: 2026-12-09
tags: [transformers, training, scaling, architecture, weight-tying, recurrent-depth, scaling-laws, normalisation]
summary: "Weight tying, recurrent depth and the cost of training and serving looped transformers."
---

- There has been a lot of hype around looped transformers for the last year or so, with suspicion that models like Astra and Fable are looped, and more recently frontier open labs have released models that can be considered looped transformers, validating the idea at scale.
- Recurrent depth (treating token representation as “state”) is potentially beneficial for chain-of-thought reasoning, and training this as a native property of the model could be more effective than <em>only</em> test-time latent reasoning. This may be a way to push the capability frontier.
- Looped models can induce better regularisation in models and benefit generalisation, increased compute per parameter and recurrent state behaviour may make training much more data-efficient (we can get more value out of a token for the same parameters by spending a bit more compute on those parameters).

The net here is cast fairly wide because there is no “generally agreed upon” way of implementing looped models. There is some preference given to ideas which demonstrate scaling, and/or seek to specifically address serving inefficiencies. There are interesting ideas buried in various papers, some of which invoke dynamic behaviour in the model which will likely be harder to scale efficiently.

## What’s the point?

Start with the concept of a dense transformer layer: dense multi-head attention and a dense feed-forward layer. Consider that the fundamental building block. A transformer:

- Transforms a series of token IDs into embedding vectors through a vocabulary-sized lookup table.
- Passes these token embedding vectors through multiple identically shaped transformer layers, each of which has its own parameters with an additive residual connection (skip connection) that keeps gradient flow stable through increasing depth (increasing transformer layers).
- The final token hidden states are transformed from embedding space to vocabulary space, scored using a softmax function, from which the highest scoring tokens are eligible to become the next predicted token.

A looped transformer, in its most basic form, is the idea that we can pass the token hidden states through the series of layers more than once. That is, take the final hidden state from the first pass through the series of layers and then feed this back into the first layer. Say the number of iterations of the loop is <strong>L</strong> and the number of layers is <strong>D</strong>, this could also be interpreted as a transformer with L x D independent layers with <em>weight tying</em> across each set of D layers.

### What is weight tying good for?

1. Reducing parameter memory. Particularly in non-autoregressive transformer inference setups (where there is no KV cache cost to contend with), parameter memory on edge-scale hardware setups is a potential bottleneck. Sharing weights across layers allows for larger batches to be processed. This reduction in parameter memory may also be used to increase the effective width (hidden size) of a given layer, which may benefit per-token representations.

<em>In general, absolute compute matters more than aspect ratio. But wider rather than deeper models could potentially lead to different benefits on different tasks. Very briefly, wider models may be less lossy in learning a data distribution, and allow for more parallel computation. Deeper models contain more non-linearities and may improve sequential computation, such as progressively complex steps of logical inference. This is explored in the ALBERT</em> <a href="#ref-1">[1]</a><em> paper, which extends a bi-drectional encoder architecture to reuse weights.</em>

2. Applying the same transformation to a hidden state may encourage the model to do some sort of “iterative refinement” - motivated by the observation that the token hidden state under this scheme can be viewed like a recurrent state in an RNN, eliciting some per-token form of native latent reasoning, generalising recursive behaviours in the model. Universal Transformers <a href="#ref-2">[2]</a> points at a generic transformer having no recurrent inductive bias (there is no structure in the model that elicits conditional state actions on different inputs through the same transformation) which is their motivation for weight tying.

### Compute matching

Weight tying doesn’t reduce the amount of compute needed per token (it increases it by a factor of L, where L is the number of loops). Therefore, an untied model that is “compute-matched” to a tied model will then have less unique parameters. In context of serving a model, we could consider the “fairness” of this comparison to be dependent on whether that parameter-saving benefit leads to a preferable serving scenario.

Take a mixture of experts (MoE) model, for example, where we might compare an MoE to a dense model under equal compute and draw conclusions about its capabilities with respect to a dense model, despite the fact that it is not “memory-matched”. A tied model is similarly (although in the opposite direction) compute-matched, but not memory matched.

In particular for autoregressive decoders, it also doesn’t immediately remove the cost of loading the KV cache (it increases the total storage space required by a factor of L). So with a simple implementation, the serving cost of a naively tied model closely matches a model with equivalent independent depth, in scenarios where decode is KV-cache bound.

### Representations: generalisation and latent reasoning

A looped model changes what different layers can learn: weight tying can implicitly act as regularisation, by constraining what specialisations a layer learns by encountering evolving token hidden states at different points in the model.

A hidden state at layer N may require a different transformation to a hidden state at layer 2N, and the transformation needs to learn to approximate the best representation of both, which is a constraint not present in models with unique depth.

This may lead to iterative refinement of a given transformation. The model could learn to produce hidden states that benefit from similar transformations at depth, but also instead that the layer exercises its dimensionality to encode some sort of conditional behaviour (like a recurrent state). The latter case also supports a weight-tied model benefiting from additional width.

On the idea of token hidden states benefiting from incremental state refinement, there is a case to be made for weight tied models improving chain-of-thought reasoning. Test-time latent reasoning improves “thinking” on complex tasks. A full hidden state can be a richer intermediate state than a discrete output token, where representations are “bottlenecked” by the discrete vocabulary based next-token prediction step. For iterative reasoning steps prior to a final answer or a tool call, multiple iterations over the same parameters with that state can lead to better reasoning. This article <a href="#ref-21">[21]</a> (particularly section 2) is a neat investigation into the fundamental biases of looped vs standard transformers at toy example scale.

<figure>

![](image-20261209-121507.png)

<figcaption>Understanding Looped Transformers with Small Experiments <a href="#ref-21">[21]</a></figcaption>
</figure>

The above uses a small mathematical reasoning task (finding links to form chains in a textual graph) that requires a specific number of hops to get to the answer. Increasing unique depth can solve the same problem, but for problems like these (that are not data recall) the increased parameters aren’t actually needed.

Getting into the weeds with this is probably not worth doing here, but is worth thinking about a bit. We need models to be good at both reasoning and recall. Some weight tying may help modern transformer architectures where transformations learned within a single layer can, over multiple passes over that same layer, be made much more dynamic than with a standard dense transformer (see mixture of experts, hyperconnections) and so the model can learn to simultaneously route evolving hidden states through different or similar transformations.

<strong>In summary:</strong> Increase amount of compute per token while keeping parameter memory constant and improve model capability, at least compared to a <em>parameter-matched</em> model. Additionally, potentially increase capability for extended reasoning tasks against a <em>compute-matched</em> model. This generic assumption may shift with increased dynamic and loop-dependent behaviour within a model. Some of the implementations explored here discuss these and why they might help.

## Scaling dense looped models

Schwethelm, et al., <a href="#ref-3">[3]</a> looks at developing scaling laws for looped language models that look to quantify the trade-off between looped models and non-looped models by splitting the N term into unique parameters and repeated parameters, with an exponent that describes whether the repeated parameters provide a capacity gain. They keep models fixed at a given depth (when counting repetitions of blocks) and vary the recurrence factor within those models by reducing depth (thus remaining flop-matched per step).

<figure>

![](image-20261209-111908.png)

<figcaption>Schwethelm et al., <em>How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models (Figure 1)</em> <a href="#ref-3">[3]</a></figcaption>
</figure>

Interpret this as: as we <em>increase the amount of recurrence</em> while keeping forward flops fixed, the compute-optimal loss at a given fixed amount of FLOPs gets worse as we increase recurrence.

Note that their hyperparameter configuration uses depth-and-width transferable mu-p, so they only tune their smallest baseline for each configuration. They use standard matched weight initialisation over all configurations. They also use Fineweb-Edu as their main dataset.

<figure>

![](image-20261209-112023.png)

<figcaption>Schwethelm et al., - compute-matched looped model architectures <a href="#ref-3">[3]</a></figcaption>
</figure>

Their method of keeping the forward flops fixed is by decreasing the “unique” depth of the model so they can loop more layers. This would theoretically increase “refinement” of latents but decrease the natural depth of the model<em>.</em> It is also quite a small FLOP range (4e17 - 2e19) so the models are likely to be quite small.

<strong>Prelude and coda: </strong>the idea behind having 2 initial and 2 final layers is to let the model learn input processing and prediction as specialisations of those layers (which has been noted in other literature as a pattern that generally develops in autoregressive transformers) and is something common in a lot of literature implementing looped transformers. They also inject the prelude’s output into the input to the next loop iteration at each loop boundary, in this paper, this is done through a projection at the loop boundary that mixes the prelude hidden state with the incoming output state of the previous iteration.

They introduce a recurrence equivalence exponent φ to quantify “how many unique parameters one recurrence is worth”. This exponent is predicted through separating a standard parameter-data scaling law:

$$
L(N, D) = E + AN^{-\alpha} + BD^{-\beta}
$$

into a form which isolates the value of looped parameters and their contribution per recurrence:

$$
L(N_{\text{once}}, N_{\text{rec}}, D, r) = E + A(N_{\text{once}} + r^{\phi}N_{\text{rec}})^{-\alpha} + BD^{-\beta}
$$

Their baseline looped model has φ=0.46, while a model equivalent unrolled unique depth would be φ=1.0. This means each recurrence is worth less than half of a unique block at matched FLOPs.

They find that truncated backpropagation, which is training over the shared depth once using the final hidden states (rather than backpropagating over each intermediate state from each loop iteration) weakens looping and raises inference cost. (φ=0.38)

Additionally, they find that adding standard hyper-connections provides a genuine capacity gain that narrows the compute optimum (φ=0.65).

<figure>

![](image-20261209-112219.png)

<figcaption>Schwethelm et al., - scaling exponents <a href="#ref-3">[3]</a></figcaption>
</figure>

This means that at matched FLOPs, the looped model is much smaller in terms of <em>unique</em> parameters, and requires <em>less tokens</em> to achieve compute optimality. So at equal FLOPs: the looped model optima are more <strong>data-efficient. </strong>As a comparison of <em>unique parameters</em> to data, looped models would require lower tokens per parameter at scale.

The ablation on hyperconnections is inspired by the <a href="#ref-4">[4]</a> paper:

In that paper (and in the ablations in the Schwethelm et al., paper) hyperconnections are applied at loop boundaries rather than at some layer-wise cadence. They don’t add hyperconnections to the baseline, as the Hyperloop Transformer paper finds that hyperconnections are more effective at the loop boundary than e.g., middle and end layers including first iteration. With hyperconnections, their φ exponent goes to 0.63 and returns substantially improved validation loss.

This is a significant improvement to FLOP-optimality relative to independent depth. The Hyperloop Transformers paper appears to show that the looped model beats the unlooped model with fixed effective depth (approximately matched compute). 

<strong>Note that this may be the result of an untuned baseline</strong>, something reported in the appendices of that paper, once they actually tune the models properly (which they didn’t in the main results) they find that the <em>unlooped</em> model with hyperconnections is the strongest model.

This isn’t that surprising if we consider the recurrence equivalence exponent in the Schwethelm paper, which implies the same behaviour. Overall, this is indicating that hyperconnections offer improved capability per <em>recurrent</em> parameter<em> relative to a standard looped baseline</em>. Looped models on at least validation loss should not be expected to be as parameter efficient as a full untied model.

This next diagram outlines the architecture that this paper investigates (both the scaling paper and Hyperloop), and elaborates a bit on how the hyperconnections are implemented in their 2-stream example.

<figure>

![](image-20261209-112309.png)

<figcaption>Looped model with prelude injection and hyperconnections See <a href="#ref-3">[3]</a> and <a href="#ref-4">[4]</a></figcaption>
</figure>

Unfortunately, I chose to draw these horizontally, then realised hyperconnections are a bit hard to draw horizontally, so what is happening there is also shown in text (which might make it easier to understand).

The intent of this investigation is not to dive deep into <a href="#ref-5">[5]</a>, so I won’t bother elaborating on this idea in detail. In short: split the residual stream into multiple separate streams, weighted and combined prior to entry into the layer (so the layer still only processes one stream). The separated streams are carried through the connection to the output, mixed using learned weights and summed with the weighted, split input to the next block.

This means that the residual stream is no longer an identity mapping, which can have untoward effects on stability. The idea was recently re-popularised by DeepSeek: <a href="#ref-6">[6]</a> with stability fixes for large scale training.

---

Geiping et al., (<em>Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach)</em> <a href="#ref-7">[7]</a> is another dense transformer (named <strong>Huginn)</strong> with a repeatedly applied set of middle blocks with a variable number of repetitions. The Schwethelm paper and various looped model scaling papers are established based on the ideas in this paper, so it is worth mentioning.

In the prior paper [Schwethelm et al.,] the architecture implementation used a learned projection to mix the raw prelude output, and the output of the previous loop iteration, to form the input of the next one. Here the input to a recurrent block consists of a randomly initialised state, and the prelude output, these are concatenated and then mixed through a down-projection that maps the concatenation down to the hidden dim size in a similar fashion.

They suggest here (with no explicit evidence) that summation of the embeddings with the state works at small scale but does not work as well at large scale as concatenation and mixing.

<figure>

![](image-20261209-112608.png)

<figcaption>Geiping et al., - architecture <a href="#ref-7">[7]</a></figcaption>
</figure>

Shape-wise, this is a similar structure to the prior paper, but this paper applies dynamic looping, rather than a fixed number of loops ≤ 8, they randomly sample the number of loops during training (approximately 32 loops per token, but can go up to 64). Huginn is also trained with truncated backpropagation over the last 8 loop iterations during training - which the Schwethelm et al., showed to be less effective.

To account for unbounded residual growth, they use pre-norm, and also normalise after every residual add, they also normalise after the recurrent core, and scale the input embedding by square root of dim size.

Their overall findings are that this improves inference performance at significantly higher amounts of compute. They don’t match compute to their baseline. Usefully, even though they test the model with large recurrence, their results also settle on task performance saturation at 8-16 iterations. They also find that the improvement is more significant on chain of thought tasks compared to recall and fact-finding tasks.

<figure>

![](image-20261209-112835.png)

<figcaption>Geiping et al., - Huginn eval performance <a href="#ref-7">[7]</a></figcaption>
</figure>

Inference uses a fixed number of recurrent steps, but they also evaluate “useful” steps through separately using a KL divergence between the probability distribution shift over successive recurrent block outputs, and emulate early exiting when the distribution stops meaningfully changing. There are two peaks in some of these plots, tasks that require more tokens have peaks at larger number of loop iterations, but a significant percentage of tokens stop meaningfully changing distribution at a small number of loops (~5).

<figure>

![](image-20261209-112901.png)

<figcaption>Geiping et al., - exit iterations for token distributions. <a href="#ref-7">[7]</a></figcaption>
</figure>

They also find that increasing the context (number of shots) on downstream tasks increases the use of further recurrent blocks, and improves performance meaningfully at larger recurrent depth.

<figure>

![](image-20261209-112951.png)

<figcaption>Geiping et al., - loop capability under increased context <a href="#ref-7">[7]</a></figcaption>
</figure>

There are a lot of ideas around recurrent depth in this paper, and in general seems a useful starting point for what works and what doesn’t work. Although their particularly large recurrence scheme is not necessarily practical for serving, the implementation is a useful reference for evidence of recurrent behaviour and details around stability.

## A bit more on dynamic recurrent depth

As demonstrated by the Huginn experiments, not all tokens need the maximum amount of recursion available to them, and some tokens benefit from increased recursion. This is in line with the idea of “learned latent reasoning” in looped models: many tokens in a transformer don’t necessarily need the full depth of the model, and don’t benefit from additional refinement. There are a few implementations that focus on early exiting or selective looping.

Zhu et al., - Scaling Latent Reasoning via Looped Language Models <a href="#ref-8">[8]</a> <strong>(Ouro)</strong> is a family of looped models that aims to exploit the recurrent depth capacity of looping for improved reasoning on downstream tasks. Scaled to 7.7T tokens, releasing 1.4B and 2.6B models. Results-wise, they show somewhat surprising evaluation parity over models that were trained on 2-3x more tokens (Qwen 3.5 4B, for example) albeit with approximately higher average compute per token.

This model loops the full stack of transformer layers up to 8 times, with early exiting performed through a scored gate at the end of each loop iteration, that runs in parallel with the LM head. Tokens that exit early can be decoded immediately. The model doesn’t use any additional latent state alongside the loop iteration output, and uses sandwich RMS norm (pre-norm and output normalisation prior to residual add).

Pre-training of the model <em>does not use early exit</em>, the output of every loop is used to compute a next token loss, the losses are weighted by early exit probability with an additive term that reduces the loss further based on the <em>entropy of the distribution of exit probabilities</em> - that is, it is like a load balancing term that encourages the model to spread ideal depth across all possible depths.

$$
\begin{gathered}
L = \sum^R_{r=1}\mathcal{L}_r p_r - \beta H(p) \\
\text{where } H(p) = - \sum^R_{r=1} p_r \log(p_r)
\end{gathered}
$$

So $H(p)$ here is the entropy of exit probabilities over all depths, $\mathcal{L}$ is the cross entropy loss, and $p_r$ is the exit probability at loop iteration $r$. $\beta$ is a tuned hyper-parameter.

The model then learns to produce optimal results at varying loop iterations. They add in a second stage of pre-training here where they only train the exit gate on a frozen model with binary cross entropy. Essentially, they train the gate to recognise hidden states associated with continuing versus diminishing results for the base model. During inference, they then use the exit probabilities as an actual exit gate and decode when a parameterised threshold is exceeded. The range of loops used here is 4-8.

They provide training recipes for their released configurations:

<figure>

![](image-20261209-113156.png)

<figcaption>Zhu et al., - Ouro training stages <a href="#ref-8">[8]</a></figcaption>
</figure>

TODO: More dynamic depth implementions with routing (N-vium, Mixture of Recursions) that especially look at looped implementations where tokens enact adaptive depth, and learn when to exit looping with different mechanisms. While this is interesting, particularly for chain-of-thought token reduction experiments, it is likely to be a big infra pain and require careful management and pipelining to pull off. (Worth nothing that in Ouro’s Hugging Face inference implementation, they actually do not implement the early exit and instead compute next token probabilities using the expected exit iteration’s output after computing all looped iterations in a fixed manner!)

## Scaling sparse looped models

Schwethelm et al., looked at dense transformers, and investigated scaling laws with respect to different amounts of looping under compute-matched scenarios. Wang et al., - SMELT (Scaling Laws for Compute-matched MoE Looped Transformers <a href="#ref-9">[9]</a> evaluates looped transformers with mixture of experts layers.

The SMELT recipe is better aligned with a modern decoder architecture. Its baseline uses a mixture of experts layer instead of a feedforward layer with 3-5% sparsity, GQA attention, pre-norm. They form scaling laws for looped transformers with models ranging from 100M to 1.6B (excl. embeddings).

The looping implementation additionally adds a scaling factor to the residual output between loops, and does not introduce any loop specific latent state or introduce any prelude-mixing into later loop iterations, or use truncated backpropagation.

<figure>

![](image-20261209-113711.png)

<figcaption>Wang et al., - SMELT recipe <a href="#ref-9">[9]</a></figcaption>
</figure>

Their approach to parameter matching is to hack off chunks of the MoE or to make the model dim slightly smaller in order to remain approximately compute matched when looping. Whether this does not bias the model in any particular way and keeps results fair purely on the basis of, for example, matched compute, depends on how much you believe in the bitter lesson. Nevertheless,

They hold three things fixed to evaluate the cost of them:

- per-token FLOPs - in order to match, they shrink the hidden dim size or change the number of physical layers (similar to the earlier paper)
- total parameters - in order to match, they increase the number of experts on the looped model.
- KV cache - in order to match, they change the head size or GQA ratio

They evaluate the models across varying <em>spans</em> (i.e., varying how the ratio of the middle segment of the model which loops to the outer segment.) as well as over aspect ratios, and number of loops. These ablations form their chosen model which they use to form scaling laws. Some core results summarised:

- Two models at 5% and 15% sparse (changing total experts, and therefore total parameters) they find the validation loss optimum is around 50% (6 looped layers out of 12 total, 3 prelude and 3 coda).
- Looped models prefer larger depth to width ratio. Note that the un-looped baseline at the same effective depth (12:12) vs the looped model at (8:12) still shows lower validation loss for the un-looped model. Although, at physical depth equivalence, looped models generally win. Note that this is an aspect ratio sweep, so they are preserving flops-per-token, total parameters and KV cache by shrinking other parts of the model. They find that the winning looped transformer has the same physical depth as the baseline, but will have a reduced width to match parameters. They determine that looped transformers can handle higher depth:width proportions.

<figure>

![](image-20261209-113855.png)

<figcaption>Wang et al., - SMELT aspect ratio sweeps <a href="#ref-9">[9]</a></figcaption>
</figure>

- With their slowly building baseline (50% span, 12 layers with 6 looped) they vary the number of loops and find that 2 loops wins.

They perform these experiments at fairly small active parameter scale (200M) and then evaluate whether the results are preserved with scale, and find that the 50% span, 2 loop configuration beats the parameter-matched, FLOP matched dense baseline. A few things to note: the looped model has more experts, and a slightly narrower hidden width, this allows approximately matched training FLOPs/token, KV cache size and total parameters. This balances the serving cost of the model and generally finds that both validation error and downstream task performance consistently improve.

<figure>

![](image-20261209-113927.png)

<figcaption>Wang et al., SMELT DCLM completion scaling curves <a href="#ref-9">[9]</a></figcaption>
</figure>

This and the Schwethelm et al., paper come to slightly different conclusions, but this is a slightly different experiment. The main difference with SMELT is that they <em>reallocate</em> lost parameter capacity through weight reuse into extra total capacity, which then correlates with improved performance. It is worth considering that the effect of increasing the number of experts can result quite a dramatic shift in scaling minima, and this might be part of the reason for the gain. Crudely, a large shift in total experts might outweigh a small decrease in model dim.

There is something to be said about the ablation methodology here, their method of keeping the comparison fair itself potentially leads to multiple combinations that might be worth separately ablating, and increase uncertainty (what if you matched KV in a different way? what if we only flop-per-token match by taking only attention FLOPs away?) - since the best model from one ablation is the only one used in the next, and then the parameterisation is changed from that base, it is difficult to determine how specific their results may be to their architecture.

Nevertheless, they do show that under some serving-equivalent scheme, some looped model can beat some dense model.

Another paper that does something similar is Chen et al., - LoopMoE: Unifying Iterative Computation with Mixture-of-Experts for Language Modeling <a href="#ref-10">[10]</a> which builds on a MLA (DeepSeek V3 style) baseline. It also doesn’t involve any prelude-mixing or additional latent state between loops like the earlier dense model papers. This paper aims to match compute FLOPs as well as parameters, and does this by increasing the intermediate dimension size of the low-rank matrices for Q and K in MLA (rather than allocating to the MoE) - they similarly find the model improves compared to the baseline under this compute and parameter matched scenario. This isn’t serving matched though, because the MLA dims will change the KV cache allocation.

<figure>

![](image-20261209-114127.png)

<figcaption>Chen et al., - Expert similarity across loop iterations <a href="#ref-10">[10]</a></figcaption>
</figure>

One useful thing they highlight here is an analysis of expert selection across loop iterations, “expert activation similarity” above is the similarity of selected experts (rather than expert activation state), while the router input measures how much the input hidden state to the router changes across loops. They find middle loops are more similar to each other than to the initial and final loops and frame the initial loop as an adapter that projects the prefix state into the recurrent state.

Another looped MoE paper: Lee et al., - Sparse Layers are Critical to Scaling Looped Language Models <a href="#ref-11">[11]</a> specifically aims to isolate the effect of routed experts on the scaling deficit of looped models. It also bundles this in with an investigation of early exit in the looped MoE (which is a bit annoying, because it means the sparse model case is not well isolated) - they study a looped dense and sparse model with 8 layers x 2 loops, and an equivalent dense and sparse 16 layer model.

In this effectively compute matched but lower parameters scenario, they find that looped models scale strictly worse than the dense configuration, and looped MoEs scale better than dense models, while MoEs scale better than looped MoEs. Not entirely surprising under compute matched scenarios.

This paper also assesses expert layer similarity across loop iterations, the same token at the same layer across different loop iterations will select a different subset of experts, indicating that different transformations are being applies across loop iterations. The routing involved here is also not fine-grained (2 out of 8 experts) so variation in selection is possibly more interesting.

<figure>

![](image-20261209-114403.png)

<figcaption>Lee et al., - Expert overlap across loops <a href="#ref-11">[11]</a></figcaption>
</figure>

This could motivate that MoEs have some intrinsic usefulness to looped models. Although I don’t think this paper has much strong evidence or analysis to definitively claim that, it instead inadvertently highlights the general frontier-moving scaling properties of MoEs and that they are still crucial for looped models.

## Parallel Looped Transformers

This section discusses an alternative, slightly rogue implementation for a looped transformer that has meaningful benefits for inference serving. A standard looped transformer iterates during prefill (left) and decode (last two columns) in this manner. It computes one loop iteration at a time for the model’s shared depth.

<figure>

![](image-20261209-114607.png)

<figcaption>Standard stacked looped transformer. Prefill (left) and decode (right, from N+1) See <a href="#ref-12">[12]</a></figcaption>
</figure>

A <strong>parallel looped transformer introduces a right shift between loops that allows for parallelising multiple loop iterations for multiple tokens during decode</strong>, it does this by using the feed-through hidden state of a final token from a delayed earlier position which contains enough information to decode L tokens ahead.

<figure>

![](image-20261209-114652.png)

<figcaption>Parallel looped transformer - prefill is batch parallel as normal, decode is cross-loop parallel. See <a href="#ref-12">[12]</a></figcaption>
</figure>

<strong>Bytedance - Parallel Looped Transformer for Efficient Test-Time Compute Scaling</strong> <a href="#ref-12">[12]</a> introduces shifted re-injection to enable parallel processing of elements of multiple tokens’ loops during decode (cross-loop parallelism). By having L loops, we can perform L tokens worth of single-loop depth in parallel. In this implementation, embeddings are injected into the next loop iteration input additively. There is no learned mixing mechanism. They also loop the entire transformer layer stack, rather than specialising only the middle layers.

Additionally, this paper uses a shared KV cache across the loop iterations, but also performs an <em>additional</em> sliding window attention (size 64) after the shared KV full attention which uses its own private KV cache, the output of the local attention is then mixed with the shared global attention through a head-wise query gate, simply:

```text wrap
G = sigmoid(gate(Q))
attn_output = G * swa(q,k,v) + (1 - G) * attn(q,k_shared,v_shared)
```

Within this scheme, this implementation also lets go of some of the more established ideas around looped transformers (looping a shared block, prelude mixing through a learned projection). In the paper, they make a case for their scheme achieving close to serial-loop quality (read: accuracy does degrade with cross loop parallelism, although not massively).

They compare to a 680M active, 13B total parameter MoE as a baseline, trained on 150B tokens. The looped variants retain roughly the same parameter count and token budget, although they are <em>not</em> compute matched. So the looped variants here have higher compute per token. Their final model comparison uses approximately 25% more compute rather than exact multiplied by number of iterations, because they reduce the total number of layers to compensate.

<figure>

![](image-20261209-114802.png)

<figcaption>Parallel Looped Transformer - results and inference efficiency <a href="#ref-12">[12]</a></figcaption>
</figure>

Under that scheme, they measure downstream task performance <em>and</em> decode latency. The generic “loop 2” model is a serial looping architecture that has 2x the inference latency because it serially loops the model twice for the same parameters. Adding cross-loop parallelism has a minimal effect on accuracy, and KV sharing degrades it further, but under this comparison, they still beat the base model and achieve comparable latency. (G-SWA is the addition of the gated additional sliding window attention in later layers as opposed to just pure KV sharing)

The idea itself is promising in that it demonstrates a increased compute-per-token scenario with equivalent inference cost to the baseline.

### Investigating cross-loop parallelism further

<strong>Ekbote et al., How to Loop Your Transformer: Loop Scaling, Specialisation and Parallel Inference</strong> <a href="#ref-13">[13]</a> does a further investigation of these variants, as well as other ideas:

- Full stack vs middle stack vs per-layer looping
- Cross-loop parallelism, KV sharing, gated SWA studied independently

Unlike the PLT paper and its baseline, this paper uses a ladder of dense models and applies the same architectural modifications. Its worth keeping in mind that sparse models provide different scaling properties to looped models than dense models do.

Their main findings about loop shape and frequency are:

- Moderate looping (L ≤ 16) improves quality at matched unique parameters, after which there are largely diminishing returns. Higher tokens-per-parameter allows for larger L. At
- Full stack and middle stack looping do not regress, while independently looping a single sub-layer multiple times degrades sharply when increasing the number of loops. Under unconstrained compute, full stack looping ends up performing better (lower BPB)

Using a full stack baseline, they address stability issues in the cross-loop-parallelism regime used by parallel looped transformers. Cross-loop parallelism uses previous token state with current token embedding with big difference in RMS magnitude, and so mixing these purely additively results in one outweighing the other. They instead normalise the embedding input, and normalise the prior loop output separately, and combine them using a gate (simply adding them makes them worse). They also find that the exact gate doesn’t matter, a 50/50 combination of inputs doesn’t perform meaningfully differently to a small learned projection.

<figure>

![](image-20261213-220717.png)

<figcaption>Ekbote et al. <a href="#ref-13">[13]</a></figcaption>
</figure>

At a small amount of loops, with normalisation and input gating, the shifted parallel looped transformer is close to the same model <em>without</em> shifting (i.e., without cross-loop parallelism) with the same embedding injection mechanism applied. At a larger number of loops, the shifted variant starts to perform worse, at least on this DCLM BPB metric.

The vanilla (un-looped) model here is not compute-matched, it is approximately parameter matched and trained to the same number of tokens. In the comparison here it is worth making clear that the “vanilla” model is lower compute per token, and likely cheaper to serve than the more expensive models.

The conclusion is that the parallel looping mechanism is less effective as the number of loops grow, and the relative divergence from the model without cross-loop parallelism seems to persist as the data-parameter ratio grows.

### Low-rank adapters for weight specialisation across loops

The same paper also looks at using low-rank adapters to specialise parameters across loop iterations. They compare using different mixtures of the shared weights with learned adapters across later loop iterations, including using a low-rank adapter in later iterations.

<figure>

![](image-20261213-220516.png)

<figcaption>Ekbote et al. <a href="#ref-13">[13]</a></figcaption>
</figure>

There are L (number of loops) A/B low-rank pairs for each parameter matrix. The large parameter matrices are shared across loops (as in the standard looped transformer). The low-rank projection is a per-looped learned addition to the shared parameters. In Loop LoRA, each loop has one dedicated LoRA adapter, learning a specialisation for the weights it uses.

In “LoRA matrix”, each of the L low-rank projections are mixed across all the loops, through an LxL matrix learned for that projection. Essentially, this produces the same number of low-rank projections (so additional parameters overall) but a combination of L low-rank projections providing a mixed contribution to parameters (with the mixing learned per loop) means that the mixture can represent a correction that is <em>effectively</em> higher rank than with a single loop-specific adaptor.

Since the mixing matrix has no numerical constraints, it can have negative or large magnitudes. They additionally ablate treating is as a score matrix to numerically constrain it to be positive with unit rows.

The gains obtained from this loop specific specialisation are small at L=2, but increase with more loop iterations. They find that that the LoRA-mixing (LoRA matrix) variant provides improved gains, note that they fold this into their baseline, and the later cross-loop parallelism experiments use this LoRA mixing for iteration-specific loop specialisation. Overall, the adaptors increase the number of parameters by 1-5%.

<strong>When constrained by training compute, </strong><em><strong>the unique depth model still wins.</strong></em><strong> Applying the loop-specific specialisations along with full-stack looping improves BPB relative to the fully-shared looped baseline, but a model with equivalent unique depth still has lower BPB at matched training compute</strong>. This is consistent with Schwethelm et al., paper’s dense looped model scaling laws. Under a compute constrained regime, unique depth still offers betters returns, at the cost of having L times more parameters.

## Data-efficiency

So far in the prior literature investigated here, what stands out most from existing literature is that looped models could potentially be made data efficient by performing more per-token compute compared to an un-looped model with the same number of parameters. We can be:

1. Somewhat certain that we can improve on a parameter matched model
2. Less certain of capability improvement when we match compute per token.

Optimisation of the architecture (low-rank adaptors, KV sharing, cross-loop parallelism, partial parameter sharing) changes where the serving cost of a looped model lies between (1) and (2).

In terms of training large models, we want to better understand:

- How data-efficient looped models are: The Schwethelm et al., paper’s scaling law studies imply increased data efficiency in looped models (the compute optimal models have larger exponents in N, implying less data growth than token growth with scale). It isn’t clear where looped models stand relative to both parameter-matched and compute-matched models in terms of how much value the extra compute gets out of a token by reusing parameters. This has implications on data-constrained scaling.
- Parameter efficiency: The dense model scaling studies also give us an analysis of the value of a recurrent parameter relative to a unique parameter in terms of <em>effective</em> parameters.

Xiaomi’s MiMiMo <a href="#ref-14">[14]</a> (paper: <em>Scaling Looped Language Models: Regularisation and Efficiency)</em> model is a looped variant of their HySparse2 <a href="#ref-22">[22]</a> architecture. Their experiments provide an analysis of the parameter efficiency and data efficiency of looping.

The MiMiMo base model architecture contains an “encoder” half of the model that does sliding window attention with 2 full attention layers in the first 23 layers, and 4:1 sparse and global attention in the remaining 23 layers. The “decoder” half of the model’s full attention layers bridges KV from specific points in the encoder half to the full attention layers in the decoder, followed by a series of sparse attention layers that reuses selected tokens from the same KV cache as the prior full attention layer. The feedforward component is an MoE.

<figure>

![](image-20261213-220848.png)

<figcaption>MiMiMo (looped variants of Xiaomi’s Hysparse 2) <a href="#ref-14">[14]</a></figcaption>
</figure>

Here, they test a bunch of variants of looped models: looping independent layers, looping the first 23 layers, giving each layer unique attention parameters but sharing the MoE’s experts across those loops, and finally they compare to a model that adds extra unique depth, which is effectively compute matched. Expert-tying is an interesting regime, since the experts make up most of the parameters of the model, tying them but not tying the attention means a very marginal increase in total parameters.

The models trained here continue pretraining from the an existing model checkpoint for the full model (47/69 layers), rather than pretrained from scratch. They also provide studies at smaller scale of a 12/18 layer variant which is pretrained from scratch.

One thing to note is the distinction between the self-decoder and the cross-decoder, prefill only runs the self-decoder, so the looped cross-decoder is only running in decode. Untying attention layers in their expert-tied regime adds minimal KV cache cost, because the cache is mostly shared with the prefill phase for the cross-decoder part of the model.

The looped models generally do better on validation loss and DeepSWE pass rate than the vanilla model (not the “depth upcycled” or compute-matched model). <strong>The model which ties just the experts across loops at minimal parameter cost is roughly on par with the compute-matched (upcycled) model:</strong>

<figure>

![](image-20261213-220930.png)

<figcaption>Zeng et al. <a href="#ref-14">[14]</a></figcaption>
</figure>

This is SFT from their 46 layer base model checkpoint (the base model is not looped). Again, absolute compute matters more than how the architecture is organised. The depth-upcycled model, though, has ~40% more total parameters than the expert-tied looped model.

### Regularisation and data repetition

The paper suggests that the loop acts as a structural regulariser when processing data repeatedly. During SFT, they found that the looped model achieves lower losses on the training data, but generalises better. And specifically, that <em>sharing</em> is what regularises rather than just unique depth.

<figure>

![](image-20261213-220953.png)

<figcaption>Zeng et al. <a href="#ref-14">[14]</a></figcaption>
</figure>

here, the first plot shows loss on seen samples being worse than the un-looped model as the model sees the same sources more times, while held-out loss continues to improve while it <em>degrades on the base model.</em> Again, implications for data-constrained regimes: its possible that looped models could generalise better on repeated data than unique depth.

Note that the above is 87B tokens of SFT. In that scenario, we’ve seen the looped model perform similarly to the full-depth, compute-matched model. They then train their 18 layer model on 162B tokens to try and answer whether the loop generalises better than just adding unique depth. The next two cases are much more interesting:

<figure>

![](image-20261213-221017.png)

<figcaption>Zeng et al. <a href="#ref-14">[14]</a></figcaption>
</figure>

Here, they compare continued training comparing the <em>compute-matched</em> upcycled model against the expert-tied loop, and find strong divergence in the upcycled model compared to the loop, which <em>continues</em> to decrease in held-out loss while the upcycled case stagnates in training loss and its validation loss relative to the baseline diverges.

<figure>

![](image-20261213-221029.png)

<figcaption>Zeng et al. <a href="#ref-14">[14]</a></figcaption>
</figure>

When pretraining from scratch, the robustness to repeated data (and improved generalisation on held-out loss) becomes even more apparent. The looped models do not overfit with 6x repeats while the upcycled model diverges relative to the baseline.

They are pretty convinced that looping is data-efficient at least in a parameter-matched scenario. The same 700B model with loops, compared to the vanilla model (matched parameters) trains to a better held-out loss, and produces fewer tokens per rollout at a higher pass rate on downstream tasks. However, I’d also like to see rollout lengths compared to the upcycled model, that they do not provide.

<figure>

![](image-20261213-221040.png)

<figcaption>Zeng et al. <a href="#ref-14">[14]</a></figcaption>
</figure>

All of this gives me some indication that looped models can exhibit both improved data-efficiency compared to un-looped models, and make better use of tokens during training, particularly in data constrained scenarios.

Its a bit annoying that they plot a loss delta relative to the vanilla model, it makes their plots a bit more of a pain to interpret, but they do provide the raw training losses for all of their experiments:

<figure>

![](image-20261213-221049.png)

<figcaption>Zeng et al. <a href="#ref-14">[14]</a></figcaption>
</figure>

Which do appear to show the looped models generally achieve lower held-out losses under data repeats even when they don’t achieve lower training loss and that the divergence increases with repetitions of data.

## Reasoning performance

One thing that isn’t obvious from the previous papers is how much the looped architecture specifically impacts reasoning tasks. Most of the literature either focuses on test-time latent reasoning, or pre-training evaluation metrics, particularly if they demonstrate scaling laws for looped models.

Something worth investigating is, even if a looped model achieves similar or worse pre-training time perplexity or BPB on QA/recall related tasks against a matched compute baseline (rather than a matched parameter baseline), what is the delta in reasoning performance? The Hysparse variant paper gets close, but somehow doesn’t provide enough information to compare rollout lengths or pass rates on complex downstream tasks against their upcycled (matched compute) baseline.

<strong>Saunshi et al. - Reasoning with Latent Thoughts: On the Power of Looped Transformers</strong> <a href="#ref-15">[15]</a> is a slightly older paper (Feb 25) but it explores this exact question. Summarising their main claims:

1. Reasoning problems need depth but not necessarily parameters. Looping can hypothetically emulate something like chain of thought in the base model.
2. Looped models have an inductive bias towards good reasoning despite worse perplexity to a compute-matched non-looped model
3. Looping behaviour can be induced in unique depth models through regularisation to induce similar transformations across blocks of layers which can increase their inductive bias towards reasoning.

Most of their experiments are on simpler problems which require multiple-step solutions: multi-value addition, p-hop induction, grade school maths. In some ways, this is an extension of the “navigating a DAG” style toy model examples <a href="#ref-21">[21]</a> mentioned in the first section, taken to ~1B model scale.

<figure>

![](image-20261213-221132.png)

<figcaption>Saunshi et al., Table 2 <a href="#ref-15">[15]</a></figcaption>
</figure>

As far as the architecture goes, it is not explicitly specified, but appears to be a very simple “vanilla” looped model (output hidden state feeds input, tested full stack and middle stack looping, no notes on extra normalisation or prelude injection)

The results here consistently indicate that looped models (even under matched compute, e.g., a 24 layer model vs a 12 layer model looped twice) demonstrate disproportionate improvement on these multi-hop reasoning tasks.

<figure>

![](image-20261213-221140.png)

<figcaption>Saunshi et al., Table 3 <a href="#ref-15">[15]</a></figcaption>
</figure>

There are some interesting observations here regarding inductive biases towards reasoning:

- Performance for all tasks continue to improve as number of loops increase
- The impact of loops is higher than that of depth for reasoning primitives
- Adding a regularisation term to condition an un-looped model to replicate looping retains inductive bias towards reasoning.

So, one thing I haven’t found exhibited clearly, outside of this paper, is some representation of this particular reasoning capacity under compute-matched looped models.

Most literature focuses on the benefits of looping under parameter matched scenarios, and when compared with equivalent “effective parameters” (or compute-matched), look at loss / perplexity or pretraining evaluation bits-per-byte metrics. There is, even in the Saunshi paper, little to be gained on QA style tasks or in-distribution next token prediction scores by looping, particularly when compute matched.

However, tasks that are similar to or built on the basis of the “reasoning primitives” (which many real world multi-turn chain of thought tasks are) merit further investigation, at least based on the findings here.

## Technical reports / model releases

Some model releases that use looped transformers are worth mentioning that can provide a meaningful reference for training these models successfully at scale. These are released and served model architectures that use looping as a core mechanism, building on some of the ideas of the above papers. They don’t necessarily carry extensive experimentation or scaling studies, and its difficult to isolate cross-model benchmark comparisons to a specific architectural feature when also considering different pre-training data distributions, post-training setups, etc.,

#### Nanbeige <a href="#ref-16">[16]</a>

<figure>

![](image-20261209-164309.png)

<figcaption>Sebastian Raschka - Nanbeige 4.2 architecture <a href="#ref-23">[23]</a></figcaption>
</figure>

A dense 3B parameter looped model trained on 28T tokens with GQA.

- Compares conversion of an un-looped base to pretraining a looped model from scratch. From scratch is significantly better.
- 2 iterations offer best tradeoff at serving time (retains ~75% of token efficiency with significant capacity gain) - with more passes they found pretraining stability to decrease.
- KV cache sharing across loops reduces performance meaningfully enough for it not to be worth the 50% latency benefit.
- The entire 22 layer stack is looped (no prelude/coda)
- <em>Standard pre-norm and no residual, loop boundary or embedding norm or scaling.</em>

#### Inkling-2 Mini <a href="#ref-17">[17]</a>

<figure>

![](image-20261209-164216.png)

<figcaption>Sebastian Raschka - Inkling 2 Mini architecture <a href="#ref-24">[24]</a></figcaption>
</figure>

Thinking Machine’s model is a 50% 3-iteration middle-stacked looped model.

- Uses three passes over the middle layers, reports diminishing returns after three loops.
- Six layer block uses 5 local attention layers and 1 global attention.
- No KV cache sharing.
- 26.4B total, 3.4B active (5.4B effective compute when including recurrent applications of parameters).
- Attention residuals: allow layers to selectively retrieve information across depth and looped passes, I think this is somewhat similar in intent to applying hyperconnections across layers (but need to look deeper at attention residuals to understand exactly what they are doing)

#### GLM 5.4 <a href="#ref-18">[18]</a>

<figure>

![GLM-5.4 architecture diagram](raschka-glm-5-4.webp)

<figcaption>Sebastian Raschka - GLM-5.4 architecture <a href="#ref-25">[25]</a></figcaption>
</figure>

A pretty large 750B parameter MoE with MLA and sparse attention

- 78 layers, with middle 27 layers repeated twice
- The prelude output is interpolated with the incoming state from the previous loop in the first loop iteration, in later loop iterations, there is a gated and normalised interpolation of the input to the prior loop iteration and its output. The “damp gate” idea is fundamentally to reduce activation norm blow-up over loops. It reduces the magnitude of the update produced by a given loop iteration and applies it to the same iteration’s input.
- Conventional single channel residual stream
- Additionally uses a prefetched lightning indexer sparse attention over the loops. One layer contains the indexer and produces selected indices, and the next N layers reuse those indices. The indexer layers are invoked at a 1:4 ratio.
- Additionally, the second loop reuses the first loop’s KV cache for a sparse prefix outside of a local window, and then performs an additional sliding window attention (window=128) over local context. MLA is computed over a combination of these, and sparse attention indices are reused from the first loop (there is no indexer in the second loop).
- The 23 layer coda then also does 1:4 indexer layout with DSA.

In some ways, this is a fairly weird architecture that seems aggressively geared towards serving efficiency. It implies sparse indices are commonly reused. It reuses the indexed KV cache from the full prior 27-layer loop iteration. It additionally supplements that second loop with sliding window attention for local context.

## Careful normalisation

Looped models need careful normalisation and/or residual scaling to work.

- <strong>How Much Is One Recurrence Worth:</strong> Applies an additional post loop RMS norm prior to the hidden state being fed back into the original loop. Hyperconnections are not normalised (by mHC or otherwise) in this paper. <a href="#ref-3">[3]</a>
- <strong>SMELT:</strong> Applies residual scaling by a factor of 1/R (R=2 in the main implementation) <a href="#ref-9">[9]</a>
- <strong>Huginn</strong>: Applies an additional RMS norm after every residual add (sandwich norm) <a href="#ref-7">[7]</a>
- <strong>LoopMoE:</strong> IterAdaLN pre-norm instead of RMSNorm inside the looped block. Additionally, post attention RMS norm output is gated by a learned alpha parameter before the residual add. <a href="#ref-10">[10]</a>

An alternative to full mHC for hyperconnection normalisation is mHC-lite <a href="#ref-19">[19]</a>.

The core motivation here is that looped transformers have higher effective depth than they have parameters for, and repeating computation with residual connections while retaining the depth scaling properties of a non-looped transformer implies that some normalisation handling is needed at the loop boundary.

Although not unique to looped transformers, pre-norm itself does not normalise incoming residual streams, which can make increased depth ineffective where small layer contributions at depth are squashed by large accumulating residuals. Another set of dense looped model scaling laws, <a href="#ref-20">[20]</a>, ablates normalisation of the prelude.

In that paper, they discover that at 1.3B scale, training exhibited state explosion and loss spikes in stemming from the residual norm, which was fixed by adding a normalisation layer to the prelude block output, which stabilised inputs to the looped blocks, and stabilises gradient flow to the prelude block.

## Takeaways

So far we can take away a few things:

- <strong>When compared to a parameter matched baseline, </strong>the extra compute that looped models perform can make them more data efficient. Their inherent regularisation better allows them to generalise better from the same data and afford more data reuse without degradation. However, while only parameter matching significantly improves capability, it also increases serving cost, but optimisations like cross-loop parallelism and KV sharing can bring the serving cost much closer to the baseline at potentially minimal capability cost.
- <strong>When compared to a compute-matched baseline,</strong> Looped models may exhibit lower general performance, particularly on held-out NTP loss, recall related evaluations, but may demonstrate disproportionately improvement on certain complex reasoning tasks.
    - However, based on the literature, I generally expect that looped models are unlikely to <em>beat</em> unique depth at matched per-token-compute. Weight tying alone is more restrictive than unique depth, even if the recurrent state behaviour helps the model learn certain types of functions faster.
- A looped model can benefit from MoE sparsity, and those saved parameters can be reallocated to experts, which do not change the compute-per-token, to regain and even beat a unique depth baseline on matched compute.

## References

<ol>
  <li id="ref-1"><a href="https://arxiv.org/abs/1909.11942">ALBERT: A Lite BERT for Self-supervised Learning of Language Representations (Lan, et al.,)</a></li>
  <li id="ref-2"><a href="https://arxiv.org/abs/1807.03819">Universal Transformers (Dehghani, et al.,)</a></li>
  <li id="ref-3"><a href="https://arxiv.org/abs/2604.21106">How Much Is One Recurrence Worth? Iso-Depth Scaling Laws for Looped Language Models (Schwethelm, et al.,)</a></li>
  <li id="ref-4"><a href="https://arxiv.org/abs/2604.21254">Hyperloop Transformers (Zeitoun, et al.,)</a></li>
  <li id="ref-5"><a href="https://arxiv.org/abs/2409.19606">Hyper-Connections (Zhu, et al.,)</a></li>
  <li id="ref-6"><a href="https://arxiv.org/abs/2512.24880">mHC: Manifold-Constrained Hyper-Connections (Xie, et al.,)</a></li>
  <li id="ref-7"><a href="https://arxiv.org/abs/2502.05171">Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Geiping, et al.,)</a></li>
  <li id="ref-8"><a href="https://arxiv.org/abs/2510.25741">Scaling Latent Reasoning via Looped Language Models (Zhu, et al.,)</a></li>
  <li id="ref-9"><a href="https://arxiv.org/abs/2609.01343">SMELT: Scaling Laws for Compute-Matched MoE Looped Transformers (Wang, et al.,)</a></li>
  <li id="ref-10"><a href="https://arxiv.org/html/2606.04438v1">LoopMoE: Unifying Iterative Computation with Mixture-of-Experts for Language Modeling (Chen, et al.,)</a></li>
  <li id="ref-11"><a href="https://arxiv.org/abs/2605.09165">Sparse Layers are Critical to Scaling Looped Language Models (Lee, et al.,)</a></li>
  <li id="ref-12"><a href="https://arxiv.org/html/2510.24824v1">Parallel Loop Transformer for Efficient Test-Time Computation Scaling (Wu, et al.,)</a></li>
  <li id="ref-13"><a href="https://arxiv.org/abs/2610.40325">How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference (Ekbote, et al.,)</a></li>
  <li id="ref-14"><a href="https://arxiv.org/abs/2612.13385v1">Scaling Looped Language Models: Regularization and Efficiency in Depth (Zeng, et al.,)</a></li>
  <li id="ref-15"><a href="https://arxiv.org/abs/2502.17416">Reasoning with Latent Thoughts: On the Power of Looped Transformers (Saunshi, et al.,)</a></li>
  <li id="ref-16"><a href="https://arxiv.org/abs/2607.22083">Nanbeige4.2-3B: Unlocking Agentic Capabilities in a Compact Model (Nanbeige Lab)</a></li>
  <li id="ref-17"><a href="https://thinkingmachines.ai/model-card/inkling-2-mini/">Inkling-2 Mini (Thinking Machines)</a></li>
  <li id="ref-18"><a href="https://z.ai/blog/glm-5.4">GLM 5.4 (Z.ai)</a></li>
  <li id="ref-19"><a href="https://arxiv.org/abs/2601.05732">mHC-lite: You Don't Need 20 Sinkhorn-Knopp Iterations (Yang and Gao)</a></li>
  <li id="ref-20"><a href="https://arxiv.org/abs/2604.12946v1">Parcae: Scaling Laws For Stable Looped Language Models (Prairie, et al.,)</a></li>
  <li id="ref-21"><a href="https://dlouapre-looped-transformers.hf.space/?__theme=light#understanding-looped-transformer-with-small-experiments">Understanding Looped Transformers with Small Experiments</a></li>
  <li id="ref-22"><a href="https://arxiv.org/abs/2609.26368">HySparse2: Hybrid Sparse Attention with Two-Level KV Sharing (Wei, et al.,)</a></li>
  <li id="ref-23"><a href="https://sebastianraschka.com/llm-architecture-gallery/models/nanbeige-4-2-3b/">Sebastian Raschka — Nanbeige 4.2 3B Architecture</a></li>
  <li id="ref-24"><a href="https://sebastianraschka.com/llm-architecture-gallery/models/inkling-2-mini/">Sebastian Raschka — Inkling 2 Mini Architecture</a></li>
  <li id="ref-25"><a href="https://sebastianraschka.com/llm-architecture-gallery/models/glm-5-4/">Sebastian Raschka — GLM-5.4 Architecture</a></li>
</ol>
