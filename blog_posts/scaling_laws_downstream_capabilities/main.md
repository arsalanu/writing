---
title: "Scaling laws for downstream task capabilities"
date: 2026-07-27
tags: [scaling-laws, evaluation, training, scaling, emergent-abilities, model-ladders, downstream-performance]
summary: "Notes on predicting task performance for trained models."
---

We know that scaling laws generally use some variant of the validation-during-pre-training loss on some held out test dataset. What is not clearly defined is whether there is some function to map this validation loss to downstream task performance. There has previously been a general impression around pre-training language models that downstream task performance is in some way “emergent” - that is, performance on downstream tasks stays random and bad until we scale to a certain amount of compute or model size where it suddenly becomes non-random and good (<a href="#ref-1">[1]</a> ).

When we do try to predict it, we find that downstream task performance is hard to predict: <a href="#ref-2">[2]</a>. This paper demonstrates that under some downstream tasks, accuracy measured against training loss is noise, or in some cases non-monotonic, or showing inverse scaling trends. While they don’t directly address downstream performance prediction methods that use continuous metrics (what we discuss later) they do make what I think is a good point that eval prediction is heavily format and setup dependent, rather than just task specific, so curves cannot be reused across eval configurations.

<figure>

![image-20260721-124712.png](image-20260721-124712.png)

<figcaption>A reality check <a href="#ref-2">[2]</a></figcaption>
</figure>

<a href="#ref-3">[3]</a>: Emergent evolution of downstream capabilities in large models is guided by sharp evidence of functionality that seemingly appears “all of a sudden”. That sharp emergence is produced by discontinuous metrics (accuracy, exact-match) applied to smoothly improving log-likelihoods (loss scaling) - if we use continuous metrics (they give examples of token edit distance, or Brier score) we can recover smooth scaling of capabilities.

Validation loss is an average of log-probabilities over million of tokens, it is (relatively) smooth and monotonic with increased compute. In evals, accuracy is raw argmax decoding over a narrow distribution of short samples. The choice of measurement itself induces non-linear scaling properties. Per token losses change continuously, non-linear gate-like metrics invoke a non-linear deformation of this error rate. Models can be steadily concentrating probability mass towards correct answers, accuracy stays random and only flips when the correct-option likelihood crosses the incorrect-option likelihood threshold.

Also, test data is limited in its sampling and so fails to capture, under these discontinuous circumstances, an accurate estimation of the task performance of smaller models.

## Two stage methods

<a href="#ref-4">[4]</a> identifies the emergent nature of performance on downstream tasks links to the pretraining loss - as in, performance can be mapped directly to the loss, rather than any specific property of the model or compute (but of course, the loss itself scales with those properties)

One thing that this allows us to do which is very useful is to <em>not need to decay</em> in typical WSD schedules - you don’t just care about the final validation loss, because intermediate losses even during the stable phase can be used as data points which correlates to points on the loss axis that map to downstream task performance. However, below a certain pretraining loss value, some tasks’ performance remains random, exhibiting the same (apparent) emergence mentioned earlier.

They map the pretraining loss directly to task accuracy, and find that while tasks like TriviaQA, HellaSwag, RACE, WinoGrande, NLPCC, ClozeT, C3, CLUESWC show linear scaling trends with the loss - MMLU, C-Eval, GSM8K show non-linear sigmoid shaped scaling trends.

My take here is that while they show that mapping validation loss to accuracy shows good monotonic and linear relationships for some evals, other evaluation tasks do not show this trend. Tasks like GSM8K (and I hypothesise that other reasoning oriented and more complex downstream tasks) are likely to show a more sigmoid-like discontinuous scaling on these axes. Nevertheless, there is something useful here: using the validation loss as the axis has very useful consequences on how we model downstream task performance and how much we can validate it, and should be more reliable than mapping to absolute compute or model parameters.

### FLP (Flops-Loss-Performance)

<a href="#ref-5">[5]</a> A two-stage prediction of downstream performance in LLMs:

1. FLOPs→loss: Standard scaling laws to fit the loss to compute FLOPs, they use only the absolute compute FLOPs in relation to the loss in their power law. This phase has no emergent properties, and so can fit a clean power law.

2. Loss → accuracy: Loss-to-accuracy mapping is approximately scale invariant within a model family and data mix → 300M vs 1B with same task loss sit on the same curve which means you can harvest (loss, performance) pairs from intermediate checkpoints of every sampling run instead of only final checkpoints (implied earlier) - here they fit a linear model to the predicted loss against task performance (accuracy).

The main insight here is that absolute compute does not have a direct relationship with downstream task performance, but pretraining loss does, and gives significantly lower prediction error under validation of their scaling laws at larger model sizes. Note that they use pretraining loss rather than NLL or task-specific continuous metrics.

<strong>FLP-M</strong>: Changes in pretraining data mixtures directly impact model capability. Validation sets don’t capture variations in downstream tasks. Here they use domain specific losses in the two step process. The relevance of this is if it is not guaranteed that all of the models trained see the same data mixture. This might be relevant e.g., if we use different data sharding that results in different scaling points using different data mixtures, but I am not certain if the problem being tackled here is wider than that. Regardless, domain specific losses on dataset mixtures is perhaps a bit too implementation-heavy to realistically do.

### Model Ladders (AI2)

<a href="#ref-6">[6]</a>

The FLP context is useful to understand the AllenAI implementation. This method uses the same two-stage skeleton to evaluate downstream task performance. But they make some key changes:

1. Instead of using pre-training losses, use the average of the golden answer bits-per-byte, over various downstream tasks.

2. Instead of fitting loss directly to absolute compute FLOPs, fit the Chinchilla form to this (N and D terms with two coefficents). If we just use the product C with one exponent, the risk is that many ND terms collapse into the same C but don’t represent the same compute optimality. Under overtraining, we want models that are intentionally <em>off</em> the compute-optimal ratio.

3. They construct a fixed principled ladder of models and fix the data mixture across the models, they do this by scaling dim size, and scaling batch size across data size scaling.

4. Model ladders work fits a sigmoid: `Acc(L) = a/(1+e^(−k(L−L₀))) + b,` - this is motivated by weak models having high loss and random accuracy while strong models saturate towards 100% with points from all ladder models falling on shared sigmoid curve

They use MMLU, HellaSwag, ARC-challenge, ARC-easy, PIQA, CommonSenseQA, Social IQa, OpenBookQA and exclude BoolQ and Winogrande as they find the task loss and accuracy too noisy for these. This leads to another important finding in this paper: they use variance analysis to determine task predictability:

> <em>Some tasks are inherently more challenging to predict reliably with the ladder models; for example, a test set with an inadequate sample size, low-quality test instances or questions that are too difficult for small models.</em>

This aligns with the findings of the Lourie et al., paper (Scaling Laws are Unreliable for Downstream Tasks: A Reality Check) <a href="#ref-2">[2]</a> - each task is constructed differently, and some tasks do not scale well.

Model Ladders assesses this through measuring the standard deviation of target metrics across a number of previous checkpoints, and the standard deviation normalised by the mean of the last N checkpoints (coefficient of variation). They find N=10 captures apparent noise between adjacent checkpoints.

While the stage-2 fit is usually a sigmoid, which means it does demonstrate apprarent emergent properties, what the stage-1 fit provides is <em>transparency</em> - i.e., we know that under some continuous translation of downstream task performance, we can get a continuous and monotonic fit against compute. This provides a very useful indicator about whether the emergent property of the stage-2 fit will even occur.

### Llama 3

<a href="#ref-7">[7]</a>

Meta does something very similar to AllenAI’s implementation: predict negative log-likelihood of correct answers on benchmarks from compute-optimal scaling law models, then mapping the NLL of correct answers to accuracy, which fits a sigmoid. (side note: It should be plausible to map the validation loss to the correct answer NLL and then map the NLL to downstream performance, which may give us some useful information about how overall validation loss maps to task loss, but more links in the chain can also lead to increased error).

They were able to extrapolate the evaluation accuracy of their 405B model with this model. Their methodology (despite not being massively expanded on in the technical report) seems extremely similar to AllenAI’s, with the caveat that they use the NLL directly rather than measure BPB (or at least, they don’t specify if they do). Here is a clean picture of the two stage fit from the Llama 3 paper:

<figure>

![image-20260721-133417.png](image-20260721-133417.png)

<figcaption>Llama 3 two-stage method <a href="#ref-7">[7]</a></figcaption>
</figure>

## Infinite resolution evaluation

### PassUntil

<a href="#ref-8">[8]</a> suggests an alternative approach:

- Discontinuous downstream metrics can be made continuous (as suggested by Schaeffer et al., Emergent Abilities are a Mirage) <a href="#ref-3">[3]</a> through either changing metrics (as the two-stage approach does) or by changing <em>resolution.</em> They go down the resolution path.

- They instead employ a large amount of random sampling during decoding and evaluate each sample until it passes. Which, in theory, provides infinite resolution as long as we are not bounded by compute (which everyone is, but nevertheless, we are bounded by however many times we can feasibly afford to sample during decoding)

These pass rates at small model scales will be sub-1, but this metric translates into a continuous property at scale, giving smooth power laws that allow extrapolation from tiny models.

The idea is that for any particular kind of task, the model at a given training state will have some true per-attempt probability of success. While the benchmark itself will continuously fail, its pass rate on P on smaller models will climb from a very small exponent to a smaller exponent until it approaches the “emergence” property in the discontinuous metric. But the probability will remain continuous.

The metric is P(s) = r / K → Probability that a model passes a task (s) is measured when r successes (success = correct answer) have occurred for K samples. The idea here is to estimate the expectation of P(s). They use the log of this pass rate as their scaling axis.

The probabilistic argument here is that this this can be reframed as the sum of per-token log likelihoods of solution tokens, such that its information content is aligned with something like a standard NLL - which is what the two-stage solutions do. This means, in theory, it should produce the same conclusions as the two-stage method.

In some form: What is being estimated here is the total probability that the model assigns to the set of correct outputs; correct outputs are a result of per-token softmax log-probs. Therefore, the log of the <em>fraction that succeeds</em> is a (Monte Carlo) estimate of the log-probability of the “correct answer event”.

### GPT-4 <a href="#ref-9">[9]</a>

Worth mentioning because OpenAI talk about how they do downstream eval performance in the report, and it sounds very much aligned with the PassUntil line of thinking around predicting downstream performance.

- Standard validation loss based scaling laws, predicted HumanEval performance by extrapolating from models trained on 1000x less compute: mean log pass rate as metric.

- Mean log pass rate behaves like a continuous quantity, difficulty bucketing handles per-problem performance getting worse with scale

This method also makes apparent an inherent bias in the two-stage method for complex downstream tasks. Complex tasks, like instruction following, logical reasoning, maths etc., often have a series of tokens where the actually correct answer sequence can be represented by many different token distributions. That is, the two-stage method uses a golden answer and a negative log likelihood of the decoded tokens against it. It is therefore implied that there <em>must</em> be a golden answer, and so the distribution of correct answers is not measured correctly. Given this, it may be that the infinite-resolution based methods are actually more useful for complex downstream tasks than the FLP-like fits, which are nevertheless fine for multiple-choice or exact-answer problems.

## References

<ol>
  <li id="ref-1"><a href="https://arxiv.org/abs/2206.07682">Emergent Abilities of Large Language Models (Wei, et al.,)</a></li>
  <li id="ref-2"><a href="https://arxiv.org/abs/2507.00885">Scaling Laws Are Unreliable for Downstream Tasks: A Reality Check (Lourie, et al.,)</a></li>
  <li id="ref-3"><a href="https://arxiv.org/abs/2304.15004">Are Emergent Abilities of Large Language Models a Mirage? (Schaeffer, et al.,)</a></li>
  <li id="ref-4"><a href="https://arxiv.org/abs/2403.15796v3">Understanding Emergent Abilities of Language Models from the Loss Perspective (Du, et al.,)</a></li>
  <li id="ref-5"><a href="https://arxiv.org/abs/2410.08527">Scaling Laws for Predicting Downstream Performance in LLMs (Chen, et al.,)</a></li>
  <li id="ref-6"><a href="https://arxiv.org/abs/2412.04403">Establishing Task Scaling Laws via Compute-Efficient Model Ladders (Bhagia, et al.,)</a></li>
  <li id="ref-7"><a href="https://arxiv.org/abs/2407.21783">The Llama 3 Herd of Models (Grattafiori, et al.,)</a></li>
  <li id="ref-8"><a href="https://arxiv.org/abs/2310.03262">Predicting Emergent Abilities with Infinite Resolution Evaluation (Hu, et al.,)</a></li>
  <li id="ref-9"><a href="https://arxiv.org/abs/2303.08774">GPT-4 Technical Report (OpenAI, et al.,)</a></li>
</ol>
