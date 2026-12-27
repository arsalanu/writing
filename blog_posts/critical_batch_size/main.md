---
title: "Some notes on critical batch size"
date: 2026-02-01
tags: [training, optimization, batch-size, scaling, gradient-noise, regularisation, generalisation]
summary: ""
---

Noise acts as implicit regularisation: Noisy gradients add stochastic perturbations that help escape sharp minima:
- sharp minima (high curvature) generalise poorly
- flat minima (low curvature) generalise well

This is why we use optimizers that build on *stochastic* gradient descent. Learning over batches allows accounting for a certain amount of noise in our batch, as opposed to trying to take one optimal step over the entire dataset, consider that when the loss landscape is non-convex (it always is for typical transformer training), taking a large linear step weighted over the whole dataset is unlikely to get us anywhere good, there are multiple local minimums and saddle points, valleys, etc., that require more random exploration - we want to make some small linear approximations that allow us to step over a non-linear landscape over a number of steps, rather than optimising fully in one step. Our first order gradient based approximation of the direction of steepest descent is not good enough for that.

So we need a compromise between a large batch size and a tiny batch size that adds a "good amount of noise" such that we can navigate the loss landscape in a way that allows for good generalisation. 

What we are trying to optimize our batch size for is to not be so small that it is extremely noisy and rapidly oscillates with low certainty (the gradient variance would be enormous), and to not be so large that it contributes too much signal and no noise, such that it makes redundant steps over the loss landscape that are unable to sufficiently explore. We can measure the mean and variance of gradients across batches:


 This can be interpreted as:
 - mean gradient across batches (signal)
 - variance of gradient across batches (noise)
 
 The S-N ratio here tells us how reasonable the noise is (central limit theorem):
 - Variance enormous relative to mean: batch is too small
 - Variance near zero: batch is too large

 Critical batch size = transition point between being noise dominated to being signal dominated. That is, like a roofline analysis on S/N ratio. Beyond the critical noise threshold, increasing our learning rate per batch no longer improves our learning dynamics, and so we are effectively "wasting" tokens. 
 The loss is also less likely to reach an optimal point and saturate earlier. This is similar to the effect of adding too much regularisation to a model, flattening the space allows the parameters to move more easily over the loss landscape, but acts like a low-pass filter that diminishes the ability of the model to explore interesting minima in the high dimensional space if we flatten "too much".

 The literature uses the following to describe the noise ceiling: 
 
$$
B_{noise} = \frac{\text{tr}(\Sigma)}{|G|^2}
$$
 
  where $\Sigma$ is the covariance of per-example gradients, and $G$ is the mean gradient.
 
 An initial intuition could be that larger models inherently have a larger noise threshold because they are trained over more tokens. An intuitive view we could take here is that larger models have more parameters, their parameters (and gradients) are higher dimensional, this induces more separability of features in samples, which makes samples more orthogonal to each other in high dimensional space. So we get more inherent noise out of more samples because we can represent more information in our model. 
 
 Empirically though, this doesn't necessarily hold - e.g., this <a href="#ref-1">[1]</a> implies that the relationship between CBS and model size is more to do with tokens trained over. Increasing our dataset size increases our CBS, likely because the overall noise per batch relative to what the model must learn over the entire dataset increases as a function of the *relative* batch size (percentage of the full data space). 

 Empirically, we could try and use the theoretical equation to work out the best case for a given model. In practice, it is more likely that we need to run sweeps to understand when the returns from increasing LR proportionally to batch size start offering diminishing returns in our loss.

## References

<ol>
  <li id="ref-1"><a href="https://kempnerinstitute.harvard.edu/research/deeper-learning/how-does-critical-batch-size-scale-in-pre-training-decoupling-data-and-model-size/">Kempner Institute — How Does Critical Batch Size Scale in Pre-training?</a></li>
</ol>
