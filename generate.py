"""MAD image generation."""

import argparse
import json
import math
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import dnnlib
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import torch
import tqdm
from scipy.optimize import fsolve


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRID_PARAM_ALIASES = {
    "seed": "seed",
    "a": "a",
    "b": "b",
    "p": "p",
    "num_steps": "num_steps",
    "num-steps": "num_steps",
    "n_start": "n_start",
    "n-start": "n_start",
    "delta": "delta",
    "sigma_min": "sigma_min",
    "sigma-min": "sigma_min",
    "sigma_max": "sigma_max",
    "sigma-max": "sigma_max",
    "rho": "rho",
    "s_min": "S_min",
    "s-min": "S_min",
    "S_min": "S_min",
    "s_max": "S_max",
    "s-max": "S_max",
    "S_max": "S_max",
}
INT_GRID_PARAMS = {"seed", "num_steps", "n_start"}


def resolve_device(device=None):
    """Return a usable torch device, defaulting to CUDA when available."""
    if device is None or device == "auto":
        return DEFAULT_DEVICE

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested, but is not available. Falling back to CPU.")
        return torch.device("cpu")
    return resolved


def load_network(network_pkl, device=None):
    """Load an EDM network snapshot once and move it to the requested device."""
    device = resolve_device(device)
    if hasattr(network_pkl, "img_channels") and hasattr(network_pkl, "img_resolution"):
        return network_pkl.to(device)

    network_path = os.fspath(network_pkl)
    if network_path.startswith("https"):
        print(f'Loading network from "{network_path}"...')
        with dnnlib.util.open_url(network_path) as file:
            return pickle.load(file)["ema"].to(device)

    if not os.path.isfile(network_path):
        raise FileNotFoundError(f"Network snapshot not found: {network_path}")

    print(f'Loading network from "{network_path}"...')
    with open(network_path, "rb") as file:
        return pickle.load(file)["ema"].to(device)


def validate_sampling_args(
    mode,
    n_start,
    delta,
    p,
    a,
    b,
    num_steps,
    sigma_min,
    sigma_max,
    rho,
):
    """Fail early with readable errors before a long generation run starts."""
    if mode not in {"modified", "euler"}:
        raise ValueError("mode must be 'modified' or 'euler'.")
    if num_steps < 2:
        raise ValueError("num_steps must be at least 2.")
    if n_start < 0:
        raise ValueError("n_start must be at least 0.")
    if n_start > num_steps:
        raise ValueError("n_start cannot be greater than num_steps.")
    if delta <= 0:
        raise ValueError("delta must be greater than 0.")
    if p <= 0:
        raise ValueError("p must be greater than 0.")
    if mode == "modified":
        missing = [name for name, value in (("a", a), ("b", b)) if value is None]
        if missing:
            options = " and ".join(f"--{name}" for name in missing)
            raise ValueError(f"{options} must be specified for modified sampling.")
        if a < 0:
            raise ValueError("a must be greater than or equal to 0.")
        if a == 0 and b == 0:
            raise ValueError("a and b cannot both be 0.")
    if sigma_min <= 0:
        raise ValueError("sigma_min must be greater than 0.")
    if sigma_max <= sigma_min:
        raise ValueError("sigma_max must be greater than sigma_min.")
    if rho <= 0:
        raise ValueError("rho must be greater than 0.")


def path_range(value):
    """Parse an inclusive generation-path range written as START:END."""
    try:
        start_text, end_text = value.split(":", maxsplit=1)
        start, end = int(start_text), int(end_text)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError(
            "Expected --path-range in START:END format, for example 10:20."
        ) from exc
    if start < 0 or end < start:
        raise argparse.ArgumentTypeError(
            "--path-range requires 0 <= START <= END."
        )
    return start, end


def validate_path_selection(generate_path, selected_range, num_steps):
    """Validate optional state indices used for a generated path strip."""
    if selected_range is None:
        return
    if not generate_path:
        raise ValueError("--path-range can only be used with --generate-path.")
    if selected_range[1] > num_steps:
        raise ValueError(
            f"--path-range ends at {selected_range[1]}, but the largest state "
            f"index for --num-steps {num_steps} is {num_steps}."
        )


def format_value_token(value):
    """Format numeric values for readable, filesystem-safe filenames."""
    return f"{value:g}".replace("-", "neg").replace(".", "p")


def image_filename(mode, seed, p=None, a=None, b=None, index=None):
    """Create a descriptive filename for generated images."""
    parts = [mode]
    if index is not None:
        parts.append(f"{index:03d}")
    parts.append(f"seed{seed}")
    if mode == "modified":
        parts.extend(
            [
                f"p{format_value_token(p)}",
                f"a{format_value_token(a)}",
                f"b{format_value_token(b)}",
            ]
        )
    return "_".join(parts) + ".png"


def sample_grid_filename(mode, seed, index):
    """Create a filename for a sample-grid image."""
    return f"{mode}_{index:03d}_seed{seed}.png"


def sample_grid_basename(args):
    """Create a descriptive default folder/grid name for a sample-grid run."""
    total = args.rows * args.cols
    final_seed = args.seed + total - 1
    parts = [
        "sample_grid",
        args.mode,
        f"{args.rows}x{args.cols}",
        f"seed{args.seed}to{final_seed}",
    ]
    if args.mode == "modified":
        parts.extend(
            [
                f"p{format_value_token(args.p)}",
                f"a{format_value_token(args.a)}",
                f"b{format_value_token(args.b)}",
                f"n{args.n_start}",
                f"delta{format_value_token(args.delta)}",
                f"s{format_value_token(args.s_min)}to{format_value_token(args.s_max)}",
            ]
        )
    parts.extend(
        [
            f"steps{args.num_steps}",
            f"sig{format_value_token(args.sigma_min)}to{format_value_token(args.sigma_max)}",
            f"rho{format_value_token(args.rho)}",
        ]
    )
    return "_".join(parts)


def grid_image_filename(mode, seed, index, grid_values):
    """Create a filename that includes the parameters swept in a grid."""
    parts = [mode, f"{index:03d}", f"seed{seed}"]
    for name, value in grid_values.items():
        parts.append(f"{name}{format_value_token(value)}")
    return "_".join(parts) + ".png"


def normalize_grid_param(name):
    """Normalize user-facing parameter names to generate_image keyword names."""
    try:
        return GRID_PARAM_ALIASES[name]
    except KeyError as exc:
        supported = ", ".join(sorted(GRID_PARAM_ALIASES))
        raise argparse.ArgumentTypeError(
            f"Unsupported grid parameter '{name}'. Choose one of: {supported}"
        ) from exc


def coerce_grid_value(param, value):
    """Cast grid values to the type expected by the sampler."""
    if param in INT_GRID_PARAMS:
        if not float(value).is_integer():
            raise ValueError(f"{param} values must be whole numbers.")
        return int(value)
    return float(value)


def sampling_kwargs_from_args(args):
    """Build generate_image keyword arguments from parsed CLI arguments."""
    return {
        "n_start": args.n_start,
        "delta": args.delta,
        "p": args.p,
        "a": args.a,
        "b": args.b,
        "seed": args.seed,
        "generate_path": args.generate_path,
        "path_range": args.path_range,
        "normalize_grayscale": args.normalize_grayscale,
        "num_steps": args.num_steps,
        "sigma_min": args.sigma_min,
        "sigma_max": args.sigma_max,
        "rho": args.rho,
        "S_churn": args.s_churn,
        "S_min": args.s_min,
        "S_max": args.s_max,
        "S_noise": args.s_noise,
    }


def validate_sampling_kwargs(mode, kwargs):
    """Validate a generate_image keyword dictionary."""
    validate_sampling_args(
        mode,
        kwargs["n_start"],
        kwargs["delta"],
        kwargs["p"],
        kwargs["a"],
        kwargs["b"],
        kwargs["num_steps"],
        kwargs["sigma_min"],
        kwargs["sigma_max"],
        kwargs["rho"],
    )
    validate_path_selection(kwargs["generate_path"], kwargs["path_range"], kwargs["num_steps"])


def generate_set(
    size,
    network_pkl,
    dest_folder,
    mode,
    n_start=2,
    delta=0.001,
    p=1,
    a=1,
    b=1,
    seed=6,
    device=None,
    generate_path=False,
    path_range=None,
    normalize_grayscale=False,
    num_steps=40,
    sigma_min=0.002,
    sigma_max=80,
    rho=7,
    S_churn=0,
    S_min=0,
    S_max=float("inf"),
    S_noise=1,
):
    """Generate a set of images with the modified or Euler sampler."""
    if size < 1:
        raise ValueError("size must be at least 1.")
    validate_sampling_args(mode, n_start, delta, p, a, b, num_steps, sigma_min, sigma_max, rho)
    validate_path_selection(generate_path, path_range, num_steps)

    device = resolve_device(device)
    net = load_network(network_pkl, device)
    os.makedirs(dest_folder, exist_ok=True)

    for index in range(size):
        current_seed = seed + index
        destination = os.path.join(
            dest_folder,
            image_filename(mode, current_seed, p=p, a=a, b=b, index=index),
        )
        print(
            f"Generating {mode} image {index + 1}/{size}: "
            f"seed={current_seed}, output={os.path.basename(destination)}"
        )
        generate_image(
            net,
            destination,
            mode,
            n_start=n_start,
            delta=delta,
            p=p,
            a=a,
            b=b,
            seed=current_seed,
            device=device,
            generate_path=generate_path,
            path_range=path_range,
            normalize_grayscale=normalize_grayscale,
            num_steps=num_steps,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            rho=rho,
            S_churn=S_churn,
            S_min=S_min,
            S_max=S_max,
            S_noise=S_noise,
            verbose=False,
        )


def generate_image(
    network_pkl,
    dest_path,
    mode,
    n_start=2,
    delta=0.001,
    p=1,
    a=1,
    b=1,
    seed=6,
    device=None,
    generate_path=False,
    path_range=None,
    normalize_grayscale=False,
    num_steps=18,
    sigma_min=0.002,
    sigma_max=80,
    rho=7,
    S_churn=0,
    S_min=0,
    S_max=float("inf"),
    S_noise=1,
    verbose=True,
):
    """Generate one image with a supported sampler."""
    validate_sampling_args(mode, n_start, delta, p, a, b, num_steps, sigma_min, sigma_max, rho)
    validate_path_selection(generate_path, path_range, num_steps)
    device = resolve_device(device)
    net = load_network(network_pkl, device)

    if mode == "euler":
        if verbose:
            print(f"Generating euler image: seed={seed}, output={dest_path}")
        generate_image_path_euler(
            net,
            dest_path,
            seed,
            device,
            generate_path,
            path_range,
            normalize_grayscale,
            num_steps,
            sigma_min,
            sigma_max,
            rho,
        )
        return

    if verbose:
        print(
            f"Generating modified image: seed={seed}, p={p}, a={a}, b={b}, "
            f"output={dest_path}"
        )
    generate_image_path_modified(
        net,
        dest_path,
        n_start,
        delta,
        p,
        a,
        b,
        seed,
        device,
        generate_path,
        path_range,
        normalize_grayscale,
        num_steps,
        sigma_min,
        sigma_max,
        rho,
        S_churn,
        S_min,
        S_max,
        S_noise,
    )


def generate_image_path_euler(
    net,
    dest_path,
    seed,
    device,
    generate_path,
    path_range,
    normalize_grayscale,
    num_steps,
    sigma_min,
    sigma_max,
    rho,
):
    """Generate an image using first-order Euler sampling."""
    torch.manual_seed(seed)
    batch_size = 1

    latents = torch.randn(
        [batch_size, net.img_channels, net.img_resolution, net.img_resolution],
        device=device,
    )
    class_labels = None
    if net.label_dim:
        class_labels = torch.eye(net.label_dim, device=device)[
            torch.randint(net.label_dim, size=[batch_size], device=device)
        ]

    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1 / rho)
        + step_indices
        / (num_steps - 1)
        * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    t_steps = torch.cat([net.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

    intermediate_images = []
    x_next = latents.to(torch.float64) * t_steps[0]
    if generate_path and path_state_selected(0, path_range):
        intermediate_images.append(_tensor_to_image(x_next))
    sampling_steps = zip(t_steps[:-1], t_steps[1:])
    for index, (t_cur, t_next) in enumerate(
        tqdm.tqdm(sampling_steps, total=len(t_steps) - 1, unit="step")
    ):
        x_cur = x_next
        denoised = net(x_cur, t_cur, class_labels).to(torch.float64)
        derivative = (x_cur - denoised) / t_cur
        x_next = x_cur + (t_next - t_cur) * derivative
        if generate_path and path_state_selected(index + 1, path_range):
            intermediate_images.append(_tensor_to_image(x_next))

    if not generate_path:
        intermediate_images.append(_tensor_to_image(x_next))
    _save_image_sequence(
        intermediate_images, dest_path, normalize_grayscale=normalize_grayscale
    )


def generate_image_path_modified(
    net,
    dest_path,
    n_start,
    delta,
    p,
    a,
    b,
    seed,
    device,
    generate_path,
    path_range,
    normalize_grayscale,
    num_steps,
    sigma_min,
    sigma_max,
    rho,
    S_churn,
    S_min,
    S_max,
    S_noise,
):
    """Run the modified sampler and save its final image or image path."""
    torch.manual_seed(seed)
    batch_size = 1

    latents = torch.randn(
        [batch_size, net.img_channels, net.img_resolution, net.img_resolution],
        device=device,
    )
    class_labels = None
    if net.label_dim:
        class_labels = torch.eye(net.label_dim, device=device)[
            torch.randint(net.label_dim, size=[batch_size], device=device)
        ]

    sigma_min = max(sigma_min, net.sigma_min)
    sigma_max = min(sigma_max, net.sigma_max)
    step_indices = torch.arange(num_steps + 1, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1 / rho)
        + step_indices
        / num_steps
        * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho

    if n_start == 0:
        t_steps_euler = t_steps[:0]
        t_steps_modified = t_steps
    else:
        t_steps_euler = t_steps[:n_start]
        t_steps_modified = t_steps[n_start - 1 :]
    intermediate_images = []

    x_next = latents.to(torch.float64) * t_steps[0]
    state_index = 0
    if generate_path and path_state_selected(state_index, path_range):
        intermediate_images.append(_tensor_to_image(x_next))
    euler_steps = zip(t_steps_euler[:-1], t_steps_euler[1:])
    for t_cur, t_next in tqdm.tqdm(euler_steps, total=len(t_steps_euler) - 1, unit="step"):
        x_cur = x_next
        derivative = (net(x_cur, t_cur, class_labels).to(torch.float64) - x_cur) / t_cur
        x_next = x_cur - (t_next - t_cur) * derivative
        state_index += 1
        if generate_path and path_state_selected(state_index, path_range):
            intermediate_images.append(_tensor_to_image(x_next))

    modified_steps = zip(t_steps_modified[:-1], t_steps_modified[1:])
    for index, (t_cur, t_next) in enumerate(
        tqdm.tqdm(modified_steps, total=len(t_steps_modified) - 1, unit="step")
    ):
        x_cur = x_next

        gamma_churn = (
            min(S_churn / num_steps, np.sqrt(2) - 1)
            if S_min <= t_cur <= S_max
            else 0
        )
        t_hat = net.round_sigma(t_cur + gamma_churn * t_cur)
        x_cur = x_cur + (t_hat**2 - t_cur**2).sqrt() * S_noise * torch.randn_like(x_cur)
        t_cur = t_hat

        gamma = gamma_solve(t_cur.cpu().item(), p, a, b)[0]
        score = (net(x_cur, t_cur, class_labels).to(torch.float64) - x_cur) / t_cur**2

        shifted_time = (1 + delta) * t_cur
        shifted_score = (
            net(x_cur, shifted_time, class_labels).to(torch.float64) - x_cur
        ) / shifted_time**2
        score_derivative = (shifted_score - score) / (delta * t_cur)
        score_derivative = score_derivative / (2 * t_cur)

        derivative = t_cur * (score + gamma * (score + b * score_derivative))
        multiplier = 1 / (1 + gamma * (1 - b / t_cur**2))
        x_next = x_cur - (t_next - t_cur) * multiplier * derivative
        state_index += 1
        if generate_path and path_state_selected(state_index, path_range):
            intermediate_images.append(_tensor_to_image(x_next))

    if not generate_path:
        intermediate_images.append(_tensor_to_image(x_next))
    _save_image_sequence(
        intermediate_images, dest_path, normalize_grayscale=normalize_grayscale
    )


def path_state_selected(state_index, selected_range):
    """Return whether a sampler state belongs in the requested path strip."""
    return selected_range is None or selected_range[0] <= state_index <= selected_range[1]


def _tensor_to_image(tensor):
    image = (tensor.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255)
    return image.to(torch.uint8)[0].cpu().numpy()


def _normalize_grayscale_image(image):
    """Min-max normalize one grayscale image to the full uint8 range."""
    image = image.astype(np.float32)
    minimum = image.min()
    value_range = image.max() - minimum
    if value_range == 0:
        return np.zeros_like(image, dtype=np.uint8)
    return np.rint((image - minimum) * (255 / value_range)).astype(np.uint8)


def _save_image_sequence(images, destination, normalize_grayscale=False):
    if normalize_grayscale and images[0].shape[2] == 1:
        images = [_normalize_grayscale_image(image) for image in images]
    combined_image = np.concatenate(images, axis=1)
    if combined_image.shape[2] == 1:
        plt.imsave(destination, np.squeeze(combined_image), cmap="viridis", vmin=0, vmax=255)
    else:
        PIL.Image.fromarray(combined_image).save(destination)


def gamma_solve(t, p, a, b):
    """Solve a*x^(2/p) + b*x = t^2 for x."""
    if a == 0:
        return np.array([t**2 / b])
    if b == 0:
        return np.array([(t**2 / a) ** (p / 2)])

    def equation(x):
        return a * x ** (2 / p) + b * x - t**2

    a_estimate = (t**2 / a) ** (p / 2)
    b_estimate = t**2 / b
    initial = a_estimate if abs(equation(a_estimate)) < abs(equation(b_estimate)) else b_estimate
    return fsolve(equation, initial)


def grid_from_files(image_files, cols):
    """Create a grid from an explicit ordered list of PNG images."""
    if cols < 1:
        raise ValueError("cols must be at least 1.")
    if not image_files:
        raise ValueError("No PNG images were provided for the grid.")

    image_files = [Path(path) for path in image_files]
    images = [PIL.Image.open(path).convert("RGB") for path in image_files]
    image_width, image_height = images[0].size
    for path, image in zip(image_files, images):
        if image.size != (image_width, image_height):
            raise ValueError(
                f"Image size mismatch: {path.name} is {image.size}, expected "
                f"{(image_width, image_height)}"
            )

    rows = math.ceil(len(images) / cols)
    empty_image = PIL.Image.new("RGB", (image_width, image_height), color="white")
    images.extend([empty_image] * (rows * cols - len(images)))

    grid = PIL.Image.new("RGB", (cols * image_width, rows * image_height))
    for index, image in enumerate(images):
        row, column = divmod(index, cols)
        grid.paste(image, (column * image_width, row * image_height))
    return grid


def grid_from_folder(folder_path, cols):
    """Create a grid from the PNG images currently in a folder."""
    folder = Path(folder_path)
    image_files = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".png")
    if not image_files:
        raise ValueError(f"No PNG images found in {folder}")
    return grid_from_files(image_files, cols)


def metadata_value(value):
    """Convert command values to portable JSON values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [metadata_value(item) for item in value.tolist()]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else "-inf"
    return value


def save_run_metadata(args, device, metadata_path, generated_files):
    """Save enough information to reproduce a completed command."""
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": args.command,
        "network": resolve_network(args.network),
        "device": str(device),
        "parameters": {
            key: metadata_value(value)
            for key, value in vars(args).items()
            if key not in {"command", "network", "output"}
        },
        "generated_files": [str(Path(path).resolve()) for path in generated_files],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved run metadata to {metadata_path}")


def csv_floats(value):
    """Parse comma-separated floats from the command line."""
    try:
        parsed = np.array([float(item.strip()) for item in value.split(",") if item.strip()])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected comma-separated numbers: {value}") from exc
    if len(parsed) == 0:
        raise argparse.ArgumentTypeError("Expected at least one number.")
    return parsed


def add_common_args(parser, require_a_b=True):
    parser.add_argument("--network", required=True, help="Path or URL to the network snapshot.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Compute device.")
    parser.add_argument("--mode", choices=("modified", "euler"), default="modified", help="Sampling method.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--num-steps", type=int, default=40, help="Sampling steps.")
    parser.add_argument(
        "--generate-path",
        action="store_true",
        help=(
            "Save the complete sampling trajectory as a horizontal image strip, "
            "from the initial noisy state to the final generated image."
        ),
    )
    parser.add_argument(
        "--path-range",
        type=path_range,
        default=None,
        metavar="START:END",
        help=(
            "Include only the specified inclusive range of sampling states in "
            "the trajectory strip (for example, 10:20). Requires --generate-path."
        ),
    )
    parser.add_argument(
        "--normalize-grayscale",
        action="store_true",
        help=(
            "Min-max normalize each grayscale image to the full intensity "
            "range before applying the viridis colormap. RGB images are unchanged."
        ),
    )
    parser.add_argument(
        "--n-start",
        type=int,
        default=0,
        help=(
            "Number of initial sampling steps performed with Euler's method "
            "before switching to the modified sampler. Use 0 to apply the "
            "modified sampler from the first step."
        ),
    )
    parser.add_argument("--delta", type=float, default=0.01, help="Finite-difference delta.")
    requirement = "required for modified sampling"
    if not require_a_b:
        requirement += " unless swept by the grid"
    parser.add_argument(
        "--a",
        type=float,
        help=f"Modified sampler a parameter ({requirement}).",
    )
    parser.add_argument(
        "--b",
        type=float,
        help=f"Modified sampler b parameter ({requirement}).",
    )
    parser.add_argument("--p", type=float, default=6, help="Modified sampler p parameter.")
    parser.add_argument(
        "--sigma-min",
        type=float,
        default=0.002,
        help=(
            "Lowest noise level in the sampling schedule. The value is "
            "automatically clamped to the minimum supported by the loaded network."
        ),
    )
    parser.add_argument(
        "--sigma-max",
        type=float,
        default=80,
        help=(
            "Starting noise level for generation. The value is automatically "
            "clamped to the maximum supported by the loaded network."
        ),
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=7,
        help="Noise schedule parameter rho. See edm paper for details.",
    )
    parser.add_argument(
        "--s-churn",
        type=float,
        default=0,
        help=(
            "Amount of additional stochastic noise introduced during sampling. "
            "Use 0 to disable churn."
        ),
    )
    parser.add_argument(
        "--s-min",
        type=float,
        default=0.02,
        help="Minimum noise level at which churn is applied.",
    )
    parser.add_argument(
        "--s-max",
        type=float,
        default=80,
        help="Maximum noise level at which churn is applied.",
    )
    parser.add_argument(
        "--s-noise",
        type=float,
        default=1,
        help=(
            "Multiplier for the random noise added by churn. Has no effect "
            "when --s-churn is 0."
        ),
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    single = subparsers.add_parser("single", help="Generate one image.")
    add_common_args(single)
    single.add_argument("--output", type=Path, default=None, help="Output PNG path.")

    grid = subparsers.add_parser("grid", help="Generate a two-parameter grid.")
    add_common_args(grid, require_a_b=False)
    grid.add_argument("--output", type=Path, default=PROJECT_DIR / "parameter_grid", help="Output folder.")
    grid.add_argument(
        "--x-param",
        type=normalize_grid_param,
        default="a",
        help="Parameter varied across the grid columns.",
    )
    grid.add_argument(
        "--x-values",
        type=csv_floats,
        required=True,
        help=(
            "Comma-separated values for the column parameter, ordered from "
            "left to right."
        ),
    )
    grid.add_argument(
        "--y-param",
        type=normalize_grid_param,
        default="b",
        help="Parameter varied across the grid rows.",
    )
    grid.add_argument(
        "--y-values",
        type=csv_floats,
        required=True,
        help=(
            "Comma-separated values for the row parameter, ordered from top "
            "to bottom."
        ),
    )

    sample_grid = subparsers.add_parser("sample-grid", help="Generate a grid of image samples from sequential seeds using a given choice of parameters.")
    add_common_args(sample_grid)
    sample_grid.add_argument("--output", type=Path, default=None, help="Output folder.")
    sample_grid.add_argument("--rows", type=int, required=True, help="Number of grid rows.")
    sample_grid.add_argument("--cols", type=int, required=True, help="Number of grid columns.")
    return parser.parse_args()


def resolve_network(path):
    if path.startswith("https"):
        return path
    return str(Path(path).expanduser().resolve())


def resolve_output_path(path, default=None):
    """Resolve an output file/folder path relative to the project directory."""
    output = Path(default) if path is None else path
    if not output.is_absolute():
        output = PROJECT_DIR / output
    return output


def single_output_path(args):
    """Return the final image path for a single-image command."""
    return resolve_output_path(
        args.output,
        image_filename(
            args.mode,
            args.seed,
            p=args.p,
            a=args.a,
            b=args.b,
        ),
    )


def grid_output_dir(args):
    """Return the output folder for a parameter grid command."""
    return resolve_output_path(args.output, "parameter_grid")


def sample_grid_output_dir(args):
    """Return the output folder for a sample-grid command."""
    return resolve_output_path(args.output, sample_grid_basename(args))


def ensure_output_image_available(path):
    """Prevent accidental overwrites of the final output image."""
    if path.exists():
        raise ValueError(
            f"Output image already exists: {path}. "
            "Choose a new name with --output."
        )


def ensure_command_output_available(args):
    """Check the final image output path for the parsed command."""
    if args.command == "single":
        ensure_output_image_available(single_output_path(args))
    elif args.command == "grid":
        ensure_output_image_available(grid_output_dir(args).with_suffix(".png"))
    elif args.command == "sample-grid":
        ensure_output_image_available(sample_grid_output_dir(args).with_suffix(".png"))


def validate_grid_base_parameters(args, x_param, y_param):
    """Require a and b unless their values come from a grid axis."""
    swept_parameters = {x_param, y_param}
    missing = [
        f"--{name}"
        for name in ("a", "b")
        if name not in swept_parameters and getattr(args, name) is None
    ]
    if missing:
        joined = " and ".join(missing)
        raise ValueError(
            f"{joined} must be specified unless the corresponding parameter "
            "is selected with --x-param or --y-param."
        )


def warn_overridden_grid_parameters(x_param, y_param, argv=None):
    """Warn when an explicitly supplied fixed value is replaced by a grid axis."""
    arguments = sys.argv[1:] if argv is None else argv
    supplied_options = {
        argument.split("=", maxsplit=1)[0]
        for argument in arguments
        if argument.startswith("--")
    }
    for axis, parameter in (("x", x_param), ("y", y_param)):
        option = "--" + parameter.lower().replace("_", "-")
        if option in supplied_options:
            print(
                f"Warning: {option} was specified as a fixed value, but "
                f"{parameter} is also the {axis}-axis parameter. The values "
                f"from --{axis}-values will override {option}."
            )


def generate_single(args, net, device):
    output = single_output_path(args)
    ensure_output_image_available(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    kwargs = sampling_kwargs_from_args(args)
    generate_image(
        net,
        str(output),
        args.mode,
        device=device,
        **kwargs,
    )
    print(f"Saved image to {output}")
    save_run_metadata(args, device, output.with_suffix(".json"), [output])


def generate_grid(args, net, device):
    output_dir = grid_output_dir(args)
    grid_path = output_dir.with_suffix(".png")
    ensure_output_image_available(grid_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_param = normalize_grid_param(args.x_param)
    y_param = normalize_grid_param(args.y_param)
    if x_param == y_param:
        raise ValueError("--x-param and --y-param must be different parameters.")

    x_values = [coerce_grid_value(x_param, value) for value in args.x_values]
    y_values = [coerce_grid_value(y_param, value) for value in args.y_values]
    total = len(x_values) * len(y_values)
    print(f"Generating {total} images in {output_dir}")
    print(f"Columns: {x_param} = {', '.join(f'{value:g}' for value in x_values)}")
    print(f"Rows: {y_param} = {', '.join(f'{value:g}' for value in y_values)}")

    image_index = 0
    generated_files = []
    for row, y_value in enumerate(y_values):
        for column, x_value in enumerate(x_values):
            image_index += 1
            kwargs = sampling_kwargs_from_args(args)
            kwargs[x_param] = x_value
            kwargs[y_param] = y_value
            validate_sampling_kwargs(args.mode, kwargs)

            grid_values = {x_param: x_value, y_param: y_value}
            out_path = output_dir / grid_image_filename(
                args.mode,
                args.seed,
                index=(row * len(x_values) + column),
                grid_values=grid_values,
            )
            seed_text = "" if "seed" in grid_values else f", seed={args.seed}"
            print(
                f"Generating {args.mode} image {image_index}/{total}: "
                f"{x_param}={x_value:g}, {y_param}={y_value:g}{seed_text}, "
                f"output={out_path.name}"
            )
            generate_image(
                net,
                str(out_path),
                args.mode,
                device=device,
                verbose=False,
                **kwargs,
            )
            generated_files.append(out_path)

    grid_image = grid_from_files(generated_files, len(x_values))
    grid_image.save(grid_path)
    print(f"Saved grid to {grid_path}")
    save_run_metadata(args, device, grid_path.with_suffix(".json"), [*generated_files, grid_path])


def generate_sample_grid(args, net, device):
    """Generate a rows-by-cols grid where each image uses the next seed."""
    if args.rows < 1:
        raise ValueError("--rows must be at least 1.")
    if args.cols < 1:
        raise ValueError("--cols must be at least 1.")

    output_dir = sample_grid_output_dir(args)
    grid_path = output_dir.with_suffix(".png")
    ensure_output_image_available(grid_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = args.rows * args.cols
    print(f"Generating {total} images in {output_dir}")
    print(f"Grid: {args.rows} rows x {args.cols} columns")
    print(f"Seeds: {args.seed} through {args.seed + total - 1}")

    generated_files = []
    for index in range(total):
        current_seed = args.seed + index
        out_path = output_dir / sample_grid_filename(args.mode, current_seed, index)
        kwargs = sampling_kwargs_from_args(args)
        kwargs["seed"] = current_seed
        validate_sampling_kwargs(args.mode, kwargs)

        print(
            f"Generating {args.mode} image {index + 1}/{total}: "
            f"seed={current_seed}, output={out_path.name}"
        )
        generate_image(
            net,
            str(out_path),
            args.mode,
            device=device,
            verbose=False,
            **kwargs,
        )
        generated_files.append(out_path)

    grid_image = grid_from_files(generated_files, args.cols)
    grid_image.save(grid_path)
    print(f"Saved grid to {grid_path}")
    save_run_metadata(args, device, grid_path.with_suffix(".json"), [*generated_files, grid_path])


def main():
    args = parse_args()
    device = resolve_device(args.device)

    validation_kwargs = sampling_kwargs_from_args(args)
    if args.command == "grid":
        x_param = normalize_grid_param(args.x_param)
        y_param = normalize_grid_param(args.y_param)
        if x_param == y_param:
            raise ValueError("--x-param and --y-param must be different parameters.")
        if args.mode == "modified":
            validate_grid_base_parameters(args, x_param, y_param)
        warn_overridden_grid_parameters(x_param, y_param)

        validation_kwargs[x_param] = coerce_grid_value(x_param, args.x_values[0])
        validation_kwargs[y_param] = coerce_grid_value(y_param, args.y_values[0])
    elif args.command == "sample-grid":
        if args.rows < 1:
            raise ValueError("--rows must be at least 1.")
        if args.cols < 1:
            raise ValueError("--cols must be at least 1.")
    validate_sampling_kwargs(args.mode, validation_kwargs)
    ensure_command_output_available(args)

    print(f"Using device: {device}")
    net = load_network(resolve_network(args.network), device)

    if args.command == "single":
        generate_single(args, net, device)
    elif args.command == "grid":
        generate_grid(args, net, device)
    else:
        generate_sample_grid(args, net, device)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
