# MAD Image Generation

Companion code for the paper
[**MAD: Manifold Attracted Diffusion**](https://arxiv.org/abs/2509.24710)
by Dennis Elbrächter, Giovanni S. Alberti, and Matteo Santacesaria
(ICML 2026).

This repository provides the implementation of the MAD
sampling procedure for EDM-compatible diffusion models.


## Requirements

- Python 3.10 or newer
- An EDM-compatible `.pkl` network snapshot or snapshot URL
- A CUDA-capable GPU is recommended but not required

The repository includes the `dnnlib` and `torch_utils` modules needed to load
EDM snapshots. Model snapshots are not included here because they are
larger than GitHub's 100 MB per-file limit.

## Network snapshots

Pass either a local snapshot:

```text
--network network.pkl
```

or an HTTPS URL to a compatible snapshot:

```text
--network https://example.com/path/to/network.pkl
```

## Usage

Every command provides built-in help:

```bash
python generate.py --help
python generate.py single --help
python generate.py grid --help
python generate.py sample-grid --help
```

### Generate one image

The modified sampler requires explicit `a` and `b` values:

```bash
python generate.py single --network network.pkl --a 1 --b 1 --seed 0 --output image.png
```

Use the Euler sampler:

```bash
python generate.py single --network network.pkl --mode euler --seed 0 --output euler.png
```


`--device auto` uses CUDA when available and otherwise uses the CPU. You can
also select `--device cuda` or `--device cpu` explicitly.

### Save the sampling path

`--generate-path` saves every sampler state as one horizontal strip. State `0`
is the initial noisy image and state `num-steps` is the final image:

```bash
python generate.py single --network network.pkl --a 1 --b 1 --generate-path --output full_path.png
```

Use an inclusive, zero-based range to save only part of the path:

```bash
python generate.py single --network network.pkl --a 1 --b 1 --generate-path --path-range 10:20 --output partial_path.png
```

### Generate a parameter grid

The x parameter varies across columns and the y parameter varies down rows:

```bash
python generate.py grid --network network.pkl --x-param a --x-values 0.003,0.004,0.005 --y-param b --y-values 0.3,0.5,0.7 --output ab_grid
```

Supported grid parameters are `seed`, `a`, `b`, `p`, `num-steps`, `n-start`,
`delta`, `sigma-min`, `sigma-max`, `rho`, `s-min`, and `s-max`.

For a grid, `a` and `b` must each be supplied either as a fixed value or as a
grid axis. For example, this grid varies `p` and `delta` while holding `a` and
`b` fixed:

```bash
python generate.py grid --network network.pkl --a 1 --b 1 --x-param p --x-values 2,4,6 --y-param delta --y-values 0.05,0.1,0.2 --output p_delta_grid
```


The command saves the individual images in the output directory and saves the
combined grid beside it as `<output>.png`.

#### Reproduce Figures 12, 15, and 16

The following commands reproduce the figures qualitatively rather than exactly, as the implementation has changed since the original generation. Specifically the computation of \(\gamma\) uses a different numerical solver, which may yield slightly different values. Since diffusion inference is highly sensitive to small numerical variations, these differences can lead the generation trajectory to converge to a different, yet qualitatively similar, result.


Generate the Figure 12 a,b-grid from the pretrained FFHQ model:

```bash
python generate.py grid --network "https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-ffhq-64x64-uncond-vp.pkl"  --seed 94743 --delta 0.0001 --p 8 --x-param b --x-values 1,2,3,4,5,6,7,8,9,10 --y-param a --y-values 1,3,5,7 --output example
```


Generate the Figure 15 a,b-grid from the synthetic data model:

```bash
python generate.py grid --network "https://zenodo.org/api/records/21134820/files/Synthetic_data.pkl/content" --seed 9223735 --delta 0.02 --p 8 --sigma-max 7 --num-steps 39 --x-param b --x-values 10,15,20,25,30,35,40,45,50,55,60,65,70,75 --y-param a --y-values 0.0015,0.002,0.0025,0.003,0.0035,0.004,0.0045,0.005,0.0055 --output figure15fixed7
```

Generate the Figure 16 a,b-grid from the EMPIAR-11618 model:

```bash
python generate.py grid --network "https://zenodo.org/api/records/21134820/files/EMPIAR-11618.pkl/content" --seed 9223735 --delta 0.001 --p 8 --sigma-max 13 --sigma-min 0.001 --num-steps 39 --x-param b --x-values 0.25,0.5,1,2,4,8,16,32,64,128,256,512,1024,2048 --y-param a --y-values 0.0005,0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2 --output figure16d --normalize-grayscale
```

In order to enhance the contrast of the EMPIAR-11618 samples, the `--normalize-grayscale` option is used here to normalize each grayscale image to the full intensity range before applying the viridis colormap.

### Generate a seed grid

Generate a fixed-size grid in which only the seed changes:

```bash
python generate.py sample-grid --network network.pkl --rows 3 --cols 4 --seed 0 --a 1 --b 1 --output seed_grid
```

This example uses seeds `0` through `11`.


#### Reproduce Figure 8-10:

Generate the Figure 8 FFHQ Gaussian-noise grid:

```bash
python generate.py sample-grid --network "https://zenodo.org/api/records/21134820/files/FFHQ_gaussian_noise.pkl/content" --rows 10 --cols 10 --delta 0.001 --p 8 --a 0.0008 --b 0.07 --output figure8_ffhq_gaussian
```

Generate the Figure 9 FFHQ Poisson-noise:

```bash
python generate.py sample-grid --network "https://zenodo.org/api/records/21134820/files/FFHQ_poisson_noise.pkl/content" --rows 10 --cols 10 --delta 0.1 --p 4 --a 0.005 --b 0.5 --output figure9_ffhq_poisson
```

Generate the Figure 10 FFHQ pixel-removal:

```bash
python generate.py sample-grid --network "https://zenodo.org/api/records/21134820/files/FFHQ_pixel_removal.pkl/content" --rows 10 --cols 10 --delta 0.05 --p 8 --a 0.5 --b 10 --output figure10_ffhq_pixel_removal
```

Grid ordering has changed since publication, so these outputs will not match
the figures exactly.

For the Euler inference portion of the figures, add `--mode euler` to the
corresponding command.

## Outputs and reproducibility

- Single-image filenames contain the sampler and seed when `--output` is omitted.
- Each successful command saves a JSON metadata file beside its final PNG.
- Metadata contains the UTC timestamp, network, device, parameters, and paths
  of all generated files.
- Codex was used to improve the code's accessibility and usability. Although
  its core functionality was tested against the original implementation,
  unexpected behavior may still occur.

## Citation


```bibtex
@inproceedings{
elbrachter2026mad,
title={{MAD}: Manifold Attracted Diffusion},
author={Dennis Elbr{\"a}chter and Giovanni S Alberti and Matteo Santacesaria},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=CL6Byu4aIA}
}
```

## Repository contents

- `generate.py` — command-line interface and sampler implementation
- `requirements.txt` — Python runtime dependencies
- `dnnlib/` and `torch_utils/` — NVIDIA EDM compatibility modules

## License and attribution

This project is licensed under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](LICENSE.txt)
(CC BY-NC-SA 4.0).

The sampling procedure was adapted from code provided by
[NVIDIA’s EDM project](https://github.com/NVlabs/edm).

The bundled `dnnlib` and `torch_utils` files originate from NVIDIA's EDM
project and retain their original notices. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
