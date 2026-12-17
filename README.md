# mcx-diffusion

**Generate motion for a new skeleton without any reference animation.**

[Technical report](docs/technical_report.md) · <a href="https://motioncross.ai/" target="_blank" rel="noopener noreferrer">MotionCross Official</a> ·
[Model weights](#model-weights) · [Installation](#installation) · [Usage](#usage)

Give MCX a rest-pose skeleton (GLB or glTF), a body-plan tag such as
`Quadruped`, and optionally an action such as `walk, forward`. It returns an
animated GLB on the same skeleton, preserving the original joint hierarchy,
coordinate system and units.

### Animate any species

| Biped | Quadruped | Multiped | Winged |
| :---: | :---: | :---: | :---: |
| ![Biped running](docs/figures/examples/biped-run.gif) | ![Quadruped running](docs/figures/examples/quadruped-run.gif) | ![Multiped running](docs/figures/examples/multiped-run.gif) | ![Winged running](docs/figures/examples/winged-run.gif) |

The full MCX model generated all four clips from the same action label,
`run`. [See all 24 examples across six body plans](docs/technical_report.md#motion-examples).

## Architecture

A rest pose tells us where the paws are. How does a model know which paws
should move together in a trot? MCX learns these patterns across rigs using
the graph transformer from [AnyTop](https://github.com/Anytop2025/Anytop).
Each token represents one joint at one frame.

![AnyTop and MCX Tiny from skeleton conditioning through denoising to animation export](docs/figures/architecture.png)

### Key contributions

- **Shared motion statistics.** MCX measures body size along the skeleton's
  bone paths so it can use the same motion statistics for rigs of different sizes.
- **Joint anatomy.** Joint names, body plan, branching and left-right symmetry
  help the model distinguish joints even when their indices differ across rigs.
- **Limb coordination.** Attention across joints and frames lets a paw's motion
  depend on what the other paws do earlier or later in the stride.
- **Action and timing.** Separate inputs describe the action, clip duration
  and loop phase. MCX Tiny denoises 60 frames and resamples to 20–120 output frames.

### Comparison with AnyTop

| What does inference require? | AnyTop | MCX |
| --- | --- | --- |
| Motion statistics | Estimated from clips of the target rig | Shared across rigs and stored with the checkpoint |
| Preparing a new rig | Supply statistics for that rig | Compute its scale from the rest pose |

This comparison covers the published architectures and code. A matched
motion-quality evaluation would require an official AnyTop checkpoint.

The [full technical report](docs/technical_report.md) explains the equations
and links to the implementation. It also covers
[inference performance](docs/technical_report.md#inference-performance) and
[limitations](docs/technical_report.md#limitations), including foot sliding
and generalization to unfamiliar gaits.

## Model weights

**Model weights have not been released yet.** This repository contains
inference code only. A Tiny checkpoint trained on the Truebones Zoo motion
set is planned for release on Hugging Face. You can run the CPU smoke tests
without weights. The generation examples below require a checkpoint.

### Model files

The pipeline loads a model directory with this layout:

| file | purpose |
| --- | --- |
| `model.pt` | network weights |
| `args.json` | architecture and checkpoint version |
| `inference_assets.pt` | normalization statistics and the joint-name embedding table |
| `species_descriptor_embs.npy` | body-plan descriptor embeddings |
| `action_direction_prior.json` | direction statistics used to complete labels |

All five files must sit in the same directory.

## Installation

```bash
pip install -e .
```

The dependencies are PyTorch (CPU or CUDA), NumPy, SciPy and tqdm. No T5 or
other text encoder runs at inference: the embeddings ship with the model.

## Usage

### Command line

```bash
mcx-generate --model path/to/model.pt \
  --skeleton Wolf.glb --species-tags Quadruped \
  --action "walk, forward" --frames 60 --seed 0 --out wolf_walk.glb
```

### Python

```python
from mcx_diffusion import MotionDiffusionPipeline

pipe = MotionDiffusionPipeline("path/to/model.pt")          # cuda if available
skeleton = pipe.load_skeleton("Wolf.glb", species_tags="Quadruped")
motions = pipe.generate(skeleton, action_label="walk", num_frames=60, seed=0)
pipe.save_glb(skeleton, motions[0], "wolf_walk.glb")
```

### Inputs

- **Skeleton:** a `.glb` or `.gltf` file whose skin declares the joints. The
  mesh is optional. The skeleton should be in its rest pose. `root_name`
  chooses the root joint when the automatic choice is wrong.
- **Species tags:** the body plan, for example `Quadruped`, `Biped`,
  `Multiped` or `Winged`.
- **Action label:** comma-separated words from a controlled vocabulary,
  such as `walk`, `run, forward`, `fly, glide, left` or `idle`. Leave it empty
  for unconditioned motion. A `cfg_scale` above 1 strengthens the label.
- **Loop:** `auto` (decided from the label), `on` or `off`.

### Output

Skeleton-only GLB files with the motion on the input rig, in the input file's
own space and units.

## Tests

```bash
pip install -e ".[test]"
pytest                                   # CPU smoke tests on a procedural rig
MCX_MODEL_PATH=path/to/model.pt pytest   # also runs end-to-end generation
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Parts of the code derive from
AnyTop, guided-diffusion and PyTorch3D. Their licenses are in
[LICENSES/](LICENSES), and [NOTICE](NOTICE) lists which parts come from where.
This license covers the code. The weights, once released, will carry their
own terms on their Hugging Face model card.
