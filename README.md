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
python generate.py single --network network.pkl --mode euler --a 1 --b 1 --seed 0 --output euler.png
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

#### Reproduce Figure 12

The following command (qualitatively) reproduces the parameter grid from Figure 12 of
[arXiv version 3](https://arxiv.org/abs/2509.24710v3), using seed `94743` and
the pretrained FFHQ model:

```powershell
.\.venv\Scripts\python.exe generate.py grid --network "https://nvlabs-fi-cdn.nvidia.com/edm/pretrained/edm-ffhq-64x64-uncond-vp.pkl" --device cuda --seed 94743 --delta 0.0001 --p 8 --x-param b --x-values 1,2,3,4,5,6,7,8,9,10 --y-param a --y-values 1,3,5,7 --output example
```

This command reproduces the figure qualitatively rather than exactly, as the implementation has changed since that figure was generated. Specifically the computation of \(\gamma\) uses a different numerical solver, which may yield slightly different values. Since diffusion inference is highly sensitive to small numerical variations, these differences can lead the generation trajectory to converge to a different, yet qualitatively similar, result.

### Generate a seed grid

Generate a fixed-size grid in which only the seed changes:

```bash
python generate.py sample-grid --network network.pkl --rows 3 --cols 4 --seed 0 --a 1 --b 1 --output seed_grid
```

This example uses seeds `0` through `11`.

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
@article{2025MAD,
  title   = {MAD: Manifold Attracted Diffusion},
  author  = {Elbr\"achter, Dennis and Alberti, Giovanni S. and Santacesaria, Matteo},
  journal = {arXiv:2509.24710},
  year    = {2025}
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
