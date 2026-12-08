
# NeurIPS 2026

## Tutorial: The Principles of Diffusion Models

**Speakers:** Jesse Lai, Subham Sahoo, Stefano Ermon

Stefano Ermon's talk

---

### Test-Time Scaling

Instead of producing one answer in a single pass, the system spends more computation exploring, checking, and revising.

- **Sampling:** generate multiple candidates, then select the best one. (Best by which criteria?)
  - **Claude:** It depends on the setup. Common choices are:
    - a **verifier / reward model** that scores each candidate, either on the final answer (outcome reward model) or step by step (process reward model)
    - **majority voting / self-consistency**, where the most frequent final answer wins
    - the model's own **likelihood or confidence**
    - **external checkers** where they exist, such as unit tests for code or a solver for math.

    "Best-of-N" usually means using a verifier or reward model.

---

### Autoregressive LLM vs. Diffusion LLM

| Autoregressive LLM | Diffusion LLM |
|---|---|
| Processes tokens sequentially (left to right) | Processes tokens in parallel |
| Causal attention | Bidirectional attention |
| Left-to-right prediction | Any-order token prediction |

**Issues with autoregressive LLMs:**
- **Sampling drift:** predicted tokens are fed back into the model again and again, so early errors accumulate.
- **Not a reasonable inductive bias for non-language tasks** (e.g., DNA, images).
- **Constrained architecture** (left-to-right processing only).
- **Slow generation** (one token per forward pass).

---

### Diffusion Basics (Image Case)

- **Denoiser:** a network trained to denoise a noisy image.
- **Training and inference are decoupled.** (Isn't that true for all neural nets?)
  - **Claude:** Not in the same way. In a standard network, inference is the same single forward pass used in training. In diffusion, training is a simple, *simulation-free* regression: pick a random noise level, corrupt the data, and predict the noise or clean data. The *generation* procedure is an iterative process (solving an SDE/ODE over many steps) that is never run during training. So you can change the sampler, the number of steps, the solver, or the guidance at inference time without retraining. This differs from GANs, where generation is part of the training loop. Autoregressive LLMs are similar in one way: with teacher forcing, the model only ever sees ground-truth prefixes during training. That train/inference mismatch is exactly what causes the sampling drift mentioned above.

---

### Noise Process for LLMs (Discrete Diffusion)

- We need to add noise and then train the network to remove it.
- We cannot add Gaussian noise to discrete tokens. Instead we corrupt them, e.g.:
  - **masking** words (absorbing / masked diffusion, the most common)
  - **replacing** words with random tokens (uniform diffusion)
  - shuffling words

---

### Diffusion as a Hierarchical VAE

- A diffusion model can be seen as a **hierarchical VAE** where the **encoder is fixed** (just the noising process, with no learned parameters).
- Only the **decoder** (the denoiser) is learned, by maximizing the **ELBO**, as in a VAE.

---

### Other Notes

- Diffusion can also be defined over **graphs**.


Subham Sahoo's talk

Issues with Difussion LLM:
The speed which is big claim happend at the first batch (lossy speed-up, diffusion Gemma paper)
The perofmrance is not comparable with Auto-reg models (they have poor perofmrance)
One sultion is Diffusion model with Cuasual trnasformer (ICML 2026)
another trick is Psi-spec samplers

Training overview
Diffussion adpator (did not get what is the adaptor?!)

At the time of inference
You run diffusion path, then iterate again with output like AR pathway (diffusion darafting to AR verification)
which is indeed papallel generation from the AR distribution visa rejection sampling


Training diffusion distullation
 using a KLD instead of ELBO (?)

results
diff drafter generated, AR verifier

Draft sampler type:
linear sampler (good for larger batch size)
Tree sampler (?) using Tree attention



Jess's talk 

discrete diffusion


masked diffusion vs uniform diffusion

Conitnuuse diffusion for discrete data generation


one naive method is to project data to latent space which oncinouse token embedding and does the cont diffusion
The risk is joint emebdding learning + denosing process
Another risk mode collapse and information of token disaapper in the noise injection process in the emebdding

another project to simplex

consistenscy trajectory models, CTM (ICLR 20204, need to learn more)

didd model learn slop
flow map learns integration (flow)
