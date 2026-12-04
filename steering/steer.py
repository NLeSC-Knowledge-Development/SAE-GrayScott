"""Steer block-6 SAE features in free emulator rollouts.

At every cell and every call, the chosen features are multiplied by one number (the dose) and
the change is written back into the token, keeping the SAE reconstruction error:

    token' = token + (dose - 1) * z_f @ d_f        (z_f: activations, d_f: decoder columns)

Rollouts start from evenly spaced validation states. For every dose and start it records
splits and merges between consecutive calls (components and links of
``block6_division_study.py``; split = one blob linked to exactly two blobs that have no other
parent, merge = the reverse), and at the last call the number of blobs, the fraction of cells
inside blobs, the mean v outside blobs and the horizontal shift of v relative to the unedited
rollout (see ``METRICS``).

Outputs in ``--out``: ``dose_response.json`` (every metric), ``dose_response.png`` (the
``--plots`` panels) and ``rollout.gif`` (the ``--gif-doses`` columns).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
import numpy as np
import torch

from division.block6_division_study import components, links
from pipeline.generate_data import load_dataset
from pipeline.train_emulator import load_emulator
from pipeline.train_sae import SparseAutoencoder


def load_models(model_dir):
    model, _ = load_emulator(Path(model_dir) / "emulator.pt")
    checkpoint = torch.load(Path(model_dir) / "sae.pt", map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    if cfg["layer"] != "blocks.6":
        raise ValueError("requires the block-6 SAE")
    sae = SparseAutoencoder(cfg["n_input"], cfg["n_latent"], cfg["k"])
    sae.load_state_dict(checkpoint["state_dict"])
    sae.eval()
    return model, sae


def edit_hook(sae, features, dose):
    """Forward hook on blocks.6 multiplying ``features`` by ``dose`` at every cell."""
    directions = sae.decoder.weight[:, features]

    def hook(module, args, output):
        b, c, n, m = output.shape
        tokens = output.permute(0, 2, 3, 1).reshape(-1, c)
        z = sae.encode(tokens)[:, features]
        tokens = tokens + ((dose - 1.0) * z) @ directions.T
        return tokens.reshape(b, n, m, c).permute(0, 3, 1, 2)

    return hook


def rollout(model, sae, features, dose, starts, calls):
    """Free rollout with the edit at every call: (calls + 1, starts, 2, n, n), standardised."""
    handle = (None if dose == 1 else
              model.get_submodule("blocks.6").register_forward_hook(edit_hook(sae, features, dose)))
    window, fields = torch.as_tensor(starts), [starts[:, -1]]
    with torch.no_grad():
        for _ in range(calls):
            prediction = model(window)
            window = torch.cat([window[:, 1:], prediction[:, None]], dim=1)
            fields.append(prediction.numpy())
    if handle is not None:
        handle.remove()
    return np.stack(fields)


def events(frames, threshold):
    """Per transition: list of split positions and number of merges; and blobs per frame."""
    segmented = [components(frame, threshold) for frame in frames]
    out = []
    for (before, objects), (after, _) in zip(segmented, segmented[1:]):
        outgoing, incoming = links(before, after, objects)
        splits = [(o["row"], o["col"]) for o in objects
                  if len(outgoing[o["label"]]) == 2
                  and all(len(incoming[c]) == 1 for c in outgoing[o["label"]])]
        merges = sum(len(p) == 2 and all(len(outgoing[q]) == 1 for q in p)
                     for p in incoming.values())
        out.append((splits, merges))
    return out, [len(objects) for _, objects in segmented]


def horizontal_shift(a, b):
    """Horizontal displacement of ``a`` relative to ``b`` (cells, + = right), periodic."""
    a, b = a - a.mean(), b - b.mean()
    profile = np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))).max(axis=0)
    n, peak = len(profile), int(np.argmax(profile))
    left, centre, right = profile[peak - 1], profile[peak], profile[(peak + 1) % n]
    denom = left - 2 * centre + right
    shift = peak + (0.5 * (left - right) / denom if denom else 0.0)
    return float(shift - n if shift > n / 2 else shift)


METRICS = {  # key: panel title
    "shift": "horizontal shift of v vs unedited (cells)",
    "splits": "splits per call",
    "merges": "merges per call",
    "blobs": "blobs at the last call",
    "coverage": "fraction of cells inside blobs (last call)",
    "background": "mean v outside blobs (last call)",
}


def measure(v, unedited, threshold, calls):
    """All metrics for one rollout of v (calls + 1, n, n) against the unedited rollout."""
    per_call, blobs = events(v, threshold)
    outside = v[-1] <= threshold
    return {"shift": horizontal_shift(v[-1], unedited[-1]),
            "splits": sum(len(s) for s, _ in per_call) / calls,
            "merges": sum(m for _, m in per_call) / calls,
            "blobs": blobs[-1],
            "coverage": float((~outside).mean()),
            "background": float(v[-1][outside].mean()) if outside.any() else 0.0}


def dose_figure(results, label, keys, out_path):
    doses = sorted(results)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.8 * len(keys), 4.6), squeeze=False)
    for ax, key in zip(axes[0], keys):
        values = np.array([results[d][key] for d in doses])
        # a start whose pattern has scrambled gives a meaningless shift, so the shift uses the median
        name, centre = ("median", np.median) if key == "shift" else ("mean", np.mean)
        ax.plot(doses, centre(values, axis=1), "-o", color="#1b2a49",
                label=f"edited: {name} over starts")
        ax.axhline(centre(values[doses.index(1)]), color="#4c72b0", ls="--",
                   label="unedited rollout (1x)")
        if key != "shift":
            ax.set_ylim(0, 1.15 * values.mean(axis=1).max())  # from 0: honest sizes
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xticks(doses, [f"{d:g}x" for d in doses], rotation=60, fontsize=7)
        ax.set_xlabel("multiplier (1 = untouched, 0 = removed, negative = reversed)")
        ax.set_title(METRICS[key])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{label}: edit at every cell and every call, {len(values[0])} starts")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def rollout_gif(panels, names, threshold, label, out_path):
    """Top row: v for each dose (unedited blobs outlined in white). Bottom row: v minus the
    unedited rollout at the same call."""
    doses = list(panels)
    counts = {d: np.cumsum([0] + [len(s) for s, _ in events(panels[d], threshold)[0]])
              for d in doses}
    v_max = max(float(p.max()) for p in panels.values())
    fig, axes = plt.subplots(2, len(doses), figsize=(3.2 * len(doses) + 1.5, 7.0))
    images = [ax.imshow(panels[d][0], cmap="magma", vmin=0, vmax=v_max)
              for ax, d in zip(axes[0], doses)]
    diffs = [ax.imshow(panels[d][0] - panels[1][0], cmap="RdBu_r", vmin=-0.3, vmax=0.3)
             for ax, d in zip(axes[1], doses)]
    for ax, d in zip(axes[1], doses):
        ax.set_title(f"{names[d]} minus unedited" if d != 1 else "", fontsize=9)
        ax.set_visible(d != 1)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(images[0], ax=axes[0].tolist(), shrink=0.8, label="v")
    fig.colorbar(diffs[0], ax=axes[1].tolist(), shrink=0.8,
                 label="v difference (red = more v, blue = less)")
    contours, title = [], fig.suptitle("")

    def update(t):
        for item in contours:
            item.remove()
        contours.clear()
        for ax, image, diff, d in zip(axes[0], images, diffs, doses):
            image.set_data(panels[d][t])
            diff.set_data(panels[d][t] - panels[1][t])
            if d != 1:
                contours.append(ax.contour(panels[1][t], levels=[threshold], colors="white",
                                           linewidths=0.6))
            ax.set_title(f"{names[d]}\nsplits so far: {counts[d][t]}", fontsize=9)
        title.set_text(f"{label} | call {t} ({100 * t} simulator steps) | white = unedited blobs")

    anim = animation.FuncAnimation(fig, update, frames=len(panels[1]))
    anim.save(out_path, writer=animation.PillowWriter(fps=2))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data/gray_scott.npz")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--out", required=True)
    parser.add_argument("--features", type=int, nargs="+", required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--doses", type=float, nargs="+", required=True)
    parser.add_argument("--gif-doses", type=float, nargs="+", required=True,
                        help="GIF columns in this order; 1 (unedited) is added first if absent")
    parser.add_argument("--gif-names", nargs="+", default=None,
                        help="column titles for the edited GIF columns, in order")
    parser.add_argument("--plots", nargs="+", choices=list(METRICS),
                        default=["shift", "splits", "merges", "blobs"],
                        help="panels of dose_response.png, in order (all are saved in the JSON)")
    parser.add_argument("--starts", type=int, default=32)
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--gif-calls", type=int, default=12)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    label = args.label or "Feature(s) " + ", ".join(map(str, args.features))
    data = load_dataset(args.data)
    mean_v, std_v = data["mean"][1], data["std"][1]
    model, sae = load_models(args.model_dir)
    val = data["splits"]["val"]["inputs"]
    index = np.linspace(0, len(val) - 1, args.starts).astype(int)
    starts = val[index].astype(np.float32)

    def v_of(dose, n, calls):
        return rollout(model, sae, args.features, dose, starts[:n], calls)[:, :, 1] * std_v + mean_v

    doses = sorted(set(args.doses) | {1.0})
    runs = {d: v_of(d, len(starts), args.calls) for d in doses}
    results = {}
    for d in doses:
        per_start = [measure(runs[d][:, s], runs[1][:, s], args.threshold, args.calls)
                     for s in range(len(starts))]
        results[d] = {key: [m[key] for m in per_start] for key in METRICS}
        print(f"{d:+g}x: " + "  ".join(
            f"{key} {(np.median if key == 'shift' else np.mean)(results[d][key]):.3f}"
            for key in METRICS), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dose_response.json").write_text(json.dumps(
        {"args": vars(args), "start_indices": index.tolist(),
         "results": {f"{d:g}": r for d, r in results.items()}}, indent=2) + "\n")
    dose_figure(results, label, args.plots, out / "dose_response.png")
    gif_doses = args.gif_doses if 1 in args.gif_doses else [1.0] + args.gif_doses
    kind = lambda d: ("removed" if d == 0 else "reversed" if d < 0 else
                      "diminished" if d < 1 else "enhanced")
    names = {d: "unedited (1x)" if d == 1 else f"{d:g}x ({kind(d)})" for d in gif_doses}
    names.update(zip([d for d in gif_doses if d != 1], args.gif_names or []))
    rollout_gif({d: v_of(d, 1, args.gif_calls)[:, 0] for d in gif_doses}, names,
                args.threshold, f"{label} | validation start {index[0]}", out / "rollout.gif")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
