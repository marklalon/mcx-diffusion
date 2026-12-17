# mcx-diffusion · Technical report

December 2026

**How can a model animate a rig when the only example of that rig is its rest pose?** A skeleton gives us bone lengths, joint frames and connectivity. It tells us little about how far each joint usually moves, which limbs should move together or how fast a gait should repeat. Existing animation clips would reveal these patterns. With only a rest pose, the model must learn them from other rigs.

mcx-diffusion (MCX) takes a rest-pose rig in GLB or glTF format and a body-plan tag such as `Quadruped`. The rig’s skin defines the joint list. An optional action label such as `walk, forward` specifies the motion. MCX exports the animated skeleton as a GLB file.

## Architecture overview

MCX retains [AnyTop’s graph transformer](https://github.com/Anytop2025/Anytop/blob/9e0085c6bd6d85425bd1af0312d8e2cd7425aee3/model/anytop.py) [1]. Each motion token represents one joint at one frame. Spatial attention connects joints within a pose, and temporal attention follows each joint through the clip. The model can handle rigs with different joint counts without computing attention over all pairs of joint–frame tokens.

![AnyTop and MCX Tiny from skeleton conditioning through denoising to animation export](figures/architecture.png)

MCX shares motion statistics across rigs and encodes each joint’s anatomy in its token. A new attention block helps the denoiser coordinate limbs across time. Separate inputs tell it what action to generate and how to time it. At export, MCX applies the predicted rotations directly to the target skeleton.

## A shared motion space for unseen rigs

The key difference is what each model needs to convert a normalized prediction $z$ into a position coordinate $p$ on a new rig $r$.

| | AnyTop | MCX |
| --- | --- | --- |
| **Normalization statistics** | [Estimated from the target rig’s clips](https://github.com/Anytop2025/Anytop/blob/9e0085c6bd6d85425bd1af0312d8e2cd7425aee3/data_loaders/truebones/truebones_utils/motion_process.py#L404) | [Shared across rigs and stored with the checkpoint](../mcx_diffusion/data/inference_assets.py) |
| **Position denormalization** | $p = \mu_r + \sigma_r z$ | $p = L_r(\mu + \sigma z)$ |
| **For a new rig** | Supply rig-specific statistics for [input](https://github.com/Anytop2025/Anytop/blob/9e0085c6bd6d85425bd1af0312d8e2cd7425aee3/sample/generate.py#L123) and [output](https://github.com/Anytop2025/Anytop/blob/9e0085c6bd6d85425bd1af0312d8e2cd7425aee3/sample/generate.py#L91) | Compute $L_r$ from the rest pose alone |

**MCX separates body size from motion statistics.** For a rig with $J$ joints, let $d_{ij}$ be the sum of bone lengths along the path between joints $i$ and $j$. Because these distances follow the bones, changing the joint angles leaves the [scale](../mcx_diffusion/data/param_utils.py#L162) $L_r$ unchanged.

$$
L_r = \max\left(L_{\min},\sqrt{\frac{1}{6J^2}\sum_{i,j}d_{ij}^2}\right).
$$

MCX divides positions by $L_r$ before pooling training statistics across rigs. Each training subset contributes equally to the shared means and scales, with separate position statistics for the root.

The same pose can have different local rotations on rigs with different joint axes. Joint positions alone cannot tell us how far a bone has twisted about its axis. MCX therefore [represents each non-root joint](../mcx_diffusion/data/canonical_features.py) by its position, world-space bone direction and local twist. Horizontal coordinates are relative to the root, while height stays in world space. The root stores its world position and orientation.

The denoiser uses the same input and output projections for every joint, with three channels for position and six for rotation. After retiming, MCX computes the root’s frame-to-frame displacement from its final trajectory.

## Conditioning the model on anatomy

**How does MCX identify each joint’s role on a new rig?** A shared motion space makes movement comparable across rigs, but joint indices have no consistent anatomical meaning. To transfer a trot to a new quadruped, the model must identify the front and hind paws, then distinguish diagonal pairs from pairs on the same side.

AnyTop provides joint names, a rest-pose frame and graph relations [1]. Two ambiguities remain. Joint names can be missing or inconsistent across rigs. Graph distance alone can also be ambiguous. On a symmetric skeleton, for example, both hind paws may be the same number of hops from the left front paw. MCX addresses these ambiguities at two levels in the [graph transformer](../mcx_diffusion/model/motion_diffusion.py).

**Joint features describe each part.** Let $x_{tj}$ be the noisy motion of joint $j$ at frame $t$, $n_j$ its name embedding and $b$ the body-plan code. MCX uses FiLM [2] to adapt the name embedding to the body plan. A small network takes both inputs and predicts a scale adjustment and a shift for each joint. The input token is

$$
\begin{aligned}
(\gamma_j,\beta_j) &= f_\theta(n_j,b),\\
h_{tj} &= E_x(x_{tj}) + E_n\big((1+\gamma_j)\odot n_j+\beta_j\big)\\
       &\quad + E_g(g_j) + E_s(s_j) + e_t .
\end{aligned}
$$

The $E$ terms are learned projections, $\odot$ denotes elementwise multiplication and $e_t$ encodes time. MCX adds rest geometry $g_j$ and branch structure $s_j$ to every frame. Even when MCX masks a joint’s name during training, the model can still use the bone’s orientation, its position along a limb and whether it ends a chain to infer its role.

**Attention biases describe relationships.** For nearby joints, MCX encodes the number of hops between them. For more distant pairs, it encodes ancestry, branching and the relative depth of their common ancestor. MCX also marks [mirror pairs and body sides](../mcx_diffusion/data/topology_relations.py). When the model updates the left front paw’s token, it can give the two hind paws different attention weights even if their graph distances match.

These cues help MCX identify diagonal pairs without a hand-authored joint map. The model still needs to learn when those paws should move together.

## Modeling coordination across limbs

Each paw can follow a plausible path while the gait as a whole looks wrong. In AnyTop, spatial attention connects different paws at the same instant, while temporal attention follows one paw across frames. To relate one paw’s movement to another’s at a different time, the model must combine both operations.

MCX adds a [cross-limb attention block](../mcx_diffusion/model/motion_transformer.py) in the last four of Tiny’s eight transformer layers. Inspired by Perceiver IO [3], the block summarizes each pose in a small set of latent vectors and tracks them across frames. Let $H_t$ contain the joint tokens at frame $t$, $X_t=P_{\mathrm{in}}(H_t)$ their projection to a narrower space and $Q$ a bank of $K=8$ learned queries. With $A$ denoting multi-head attention, $\mathrm{SA}$ self-attention and $\mathrm{LN}$ layer normalization, the block computes

$$
\begin{aligned}
Z_t &= A_{\mathrm{read}}(Q,X_t,X_t),\\
U &= Z + \mathrm{SA}_{\mathrm{time}}(Z),\\
V_t &= U_t + \alpha\,\mathrm{SA}_{\mathrm{latent}}(\mathrm{LN}(U_t)),\\
H'_t &= \mathrm{LN}\big(H_t + P_{\mathrm{out}}(A_{\mathrm{write}}(X_t,V_t,V_t))\big).
\end{aligned}
$$

Each query pools information from the joints into one latent vector per frame. Temporal self-attention links these vectors across frames for each query. A learned gate $\alpha$ controls how much information the vectors share within a frame. Each joint then reads the result through cross-attention.

For $T$ frames, the block computes $2TJK+KT^2+TK^2$ attention scores per head per clip. Its cost grows linearly with joint count at fixed $K$ and $T$, while the original spatial attention still scales quadratically in $J$.

**Learning relative timing.** For each pair of limb tips, MCX measures how their movements relative to the root correlate at different time offsets. Training penalizes differences between these correlations in the predicted and reference clips. In a trot, this helps the model learn which paws move together and which pairs alternate.

## Separating action control from timing

A walk can be fast or slow, and it can loop or play once. If the model treats duration and loop mode as action labels, it may mistake timing cues for instructions about what to do. For example, a model trained on many idle loops may produce little movement whenever a user requests a loop.

**Action controls what the body does.** MCX [encodes action words, modifiers and directions separately](../mcx_diffusion/model/motion_conditioning.py) so it can combine familiar terms in new ways. The denoiser adds the resulting action vector to the diffusion timestep embedding. It also uses that vector to modulate temporal attention and feed-forward layers through adaptive layer normalization.

For [classifier-free guidance](../mcx_diffusion/model/cfg_sampler.py) [4], let $D_k(a)$ denote the clean motion predicted at diffusion step $k$ with action $a$. The sampler runs the denoiser with and without the action label, keeping the noisy motion, skeleton, body plan and timing fixed.

$$
\hat x_0 = D_k(\varnothing) + w_k\big[D_k(a)-D_k(\varnothing)\big].
$$

Here $\varnothing$ is the learned null action. A scale $w_k>1$ amplifies the effect of the label. At low noise the sampler returns to $w_k=1$, using the labeled prediction alone.

**Why a fixed 60-frame window?** [AnyTop’s sampler](https://github.com/Anytop2025/Anytop/blob/9e0085c6bd6d85425bd1af0312d8e2cd7425aee3/sample/generate.py) denoises as many frames as the user requests and limits temporal attention with a [window mask](https://github.com/Anytop2025/Anytop/blob/9e0085c6bd6d85425bd1af0312d8e2cd7425aee3/data_loaders/truebones/data/dataset.py#L29). MCX Tiny lets each joint attend across the entire clip. The cost of full temporal attention grows with the square of the frame count. To keep that cost fixed, Tiny resamples training clips to 60 frames and denoises the same number of frames at inference.

**How does MCX generate clips of different lengths?** For a requested length of $M$ frames (20–120), the denoiser receives the [duration ratio](../mcx_diffusion/sample/output_lengths.py) $M/60$. The [time encoding](../mcx_diffusion/model/motion_conditioning.py#L118) tracks elapsed time for a clip that plays once. For a loop, it tracks the phase within the cycle and the cycle’s duration. For a 90-frame jump, the 60 internal samples are evenly spaced from output frame 0 to frame 89. The model can use that timing to plan takeoff and landing before MCX resamples the motion to 90 frames.

## Returning motion to the target rig

| | AnyTop | MCX |
| --- | --- | --- |
| **Joint rotations** | Fits rotations to joint positions using [iterative inverse kinematics](https://github.com/Anytop2025/Anytop/blob/9e0085c6bd6d85425bd1af0312d8e2cd7425aee3/sample/generate.py) | [Decodes predicted rotations](../mcx_diffusion/pipeline.py) from the root outward using the rig’s rest geometry |
| **Bone twist** | Several twist angles can fit the same positions | Predicts twist explicitly for each non-root joint |
| **Animation export** | BVH with the rig’s joint names | GLB in the input rig’s orientation and units |

MCX [checks joint positions using forward kinematics](../mcx_diffusion/data/features.py#L1175). If they differ from the predicted positions beyond a tolerance, MCX adjusts local joint translations, which can change bone lengths.

## Inference performance

**The full MCX model generated and saved a 4-second animation in 1.33 seconds** on an NVIDIA RTX PRO 6000 Blackwell Workstation Edition at the default 50 sampling steps. Doubling the output from 60 to 120 frames added just 19 ms to the median time in this test. Both lengths use the same 60-frame denoising window.

| Sampling steps | Output at 30 fps | Generation | GLB to GLB | Playback duration / total time |
| ---: | ---: | ---: | ---: | ---: |
| 50 (default) | 60 frames | 1,209 ms | 1,310 ms | 1.53× |
| 50 (default) | 120 frames | 1,222 ms | 1,329 ms | 3.01× |
| 25 | 60 frames | 631 ms | 733 ms | 2.73× |
| 10 | 60 frames | 257 ms | 359 ms | 5.57× |

Generation measures [`generate()`](../mcx_diffusion/pipeline.py#L125) on a prepared rig. GLB to GLB also includes loading the rest pose and writing the animation to disk. Fewer sampling steps reduce latency, but we did not evaluate their effect on motion quality.

We generated one clip at a time on a 41-joint quadruped rig using `run, forward`. Each timing is the median of 20 CUDA-synchronized runs after three warm-ups, with the model already loaded. The workstation used a Ryzen 9 9950X3D and PyTorch 2.11 with CUDA 12.8 and FP16 mixed precision.

## Motion examples

You can try generating motion yourself on the [official MotionCross website](https://motioncross.ai/).

The same full MCX model generated both the benchmark clips and the examples below. The architecture diagram shows the Tiny configuration.

Each row uses one rig and the same rest pose for all four prompts. No reference animation was supplied. The camera follows horizontal movement so jumps and falls stay visible.

| Body plan | Run | Jump | Attack | Die |
| :--- | :---: | :---: | :---: | :---: |
| **Biped** | <img src="figures/examples/biped-run.gif" alt="Biped · run" width="100%"> | <img src="figures/examples/biped-jump.gif" alt="Biped · jump" width="100%"> | <img src="figures/examples/biped-attack.gif" alt="Biped · attack" width="100%"> | <img src="figures/examples/biped-die.gif" alt="Biped · die" width="100%"> |
| **Quadruped** | <img src="figures/examples/quadruped-run.gif" alt="Quadruped · run" width="100%"> | <img src="figures/examples/quadruped-jump.gif" alt="Quadruped · jump" width="100%"> | <img src="figures/examples/quadruped-attack.gif" alt="Quadruped · attack" width="100%"> | <img src="figures/examples/quadruped-die.gif" alt="Quadruped · die" width="100%"> |
| **Multiped** | <img src="figures/examples/multiped-run.gif" alt="Multiped · run" width="100%"> | <img src="figures/examples/multiped-jump.gif" alt="Multiped · jump" width="100%"> | <img src="figures/examples/multiped-attack.gif" alt="Multiped · attack" width="100%"> | <img src="figures/examples/multiped-die.gif" alt="Multiped · die" width="100%"> |
| **Winged** | <img src="figures/examples/winged-run.gif" alt="Winged · run" width="100%"> | <img src="figures/examples/winged-jump.gif" alt="Winged · jump" width="100%"> | <img src="figures/examples/winged-attack.gif" alt="Winged · attack" width="100%"> | <img src="figures/examples/winged-die.gif" alt="Winged · die" width="100%"> |
| **Winged, Fluttering** | <img src="figures/examples/winged-fluttering-run.gif" alt="Winged, Fluttering · run" width="100%"> | <img src="figures/examples/winged-fluttering-jump.gif" alt="Winged, Fluttering · jump" width="100%"> | <img src="figures/examples/winged-fluttering-attack.gif" alt="Winged, Fluttering · attack" width="100%"> | <img src="figures/examples/winged-fluttering-die.gif" alt="Winged, Fluttering · die" width="100%"> |
| **Aquatic** | <img src="figures/examples/aquatic-run.gif" alt="Aquatic · run" width="100%"> | <img src="figures/examples/aquatic-jump.gif" alt="Aquatic · jump" width="100%"> | <img src="figures/examples/aquatic-attack.gif" alt="Aquatic · attack" width="100%"> | <img src="figures/examples/aquatic-die.gif" alt="Aquatic · die" width="100%"> |

## Limitations

**Generalization depends on training coverage.** A rest pose tells MCX how the parts of a body connect. The model learns how they move from other characters. Two rigs with similar proportions can have different gaits, and the rest pose alone cannot recover a particular character’s style. For body plans and actions rarely seen together in training, the model may transfer an unsuitable gait.

**Clip length and control.** The [generation API](../mcx_diffusion/pipeline.py#L125) accepts a controlled vocabulary. A request such as `walk, forward` leaves the route, stride length and footfall timing to the model. Tiny generates each clip in a single 60-frame window. Resampling to 120 frames adds intermediate poses, but it cannot recover motion detail missing from the original 60 samples.

**Ground contact remains unconstrained.** A paw can slide across the ground even when its position agrees with the predicted joint rotations. Reconstruction checks that the skeleton matches the model’s predictions, but it uses neither scene geometry nor contact constraints to keep the paw planted.

**Scope of the comparison.** This release contains inference code only. We compared MCX Tiny with the published AnyTop architecture and code. Without an official AnyTop checkpoint for a matched evaluation, we cannot quantify the difference in motion quality on the same unseen rigs.

## References and acknowledgments

1. Inbar Gat, Sigal Raab, Guy Tevet, Yuval Reshef, Amit H. Bermano and Daniel Cohen-Or. [AnyTop: Character Animation Diffusion with Any Topology](https://arxiv.org/abs/2502.17327). SIGGRAPH, 2025.
2. Ethan Perez et al. [FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871). AAAI, 2018.
3. Andrew Jaegle et al. [Perceiver IO: A General Architecture for Structured Inputs & Outputs](https://arxiv.org/abs/2107.14795). ICLR, 2022.
4. Jonathan Ho and Tim Salimans. [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598). arXiv, 2022.

**Code acknowledgments.** MCX builds on [AnyTop](https://github.com/Anytop2025/Anytop) for the model, diffusion and data processing. The diffusion implementation and timestep respacing also derive from OpenAI’s [guided-diffusion](https://github.com/openai/guided-diffusion). Rotation conversions derive from [PyTorch3D](https://github.com/facebookresearch/pytorch3d). See [NOTICE](../NOTICE) and [LICENSES](../LICENSES/) for attribution and license terms.
