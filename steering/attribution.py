"""Direct attribution of the predicted change of v at division waists to block-6 SAE features.

After block 6 the emulator applies only a per-cell layer norm and a 1x1 convolution, so with
the layer-norm scale sigma of each cell held at its actual value the predicted change of v is
exactly a sum of pieces:

    dv = sum_f z_f * w_f / sigma  +  (SAE error piece)  +  constant,
    w_f = sum_c head_v[c] * gamma[c] * (d_f[c] - mean_c d_f)

with z_f the activation, d_f the decoder column, gamma the layer-norm weight and head_v the
head's weights for v. Pieces are reported in physical v units.

Events are those of ``block6_waist_scan.py`` (strict, clean, with a waist and a matched
control); the state is the last one before separation. For every feature the script averages
its piece over the 3x3 waist and over the 3x3 control centre and takes waist - control.

A feature is a **candidate** if waist - control is below ``-min_difference`` on the pooled
discovery events and negative on every evaluation seed. For every candidate the script then
compares the attribution with an actual removal of that feature for one call.

Outputs in ``--out``: ``features.csv``, ``summary.json`` and ``ranking.png``.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from division.block6_division_study import components
from division.block6_waist_scan import select_events
from pipeline.generate_data import advance, integrate, load_dataset, seed_pattern
from steering.steer import edit_hook, load_models
from pipeline.train_emulator import token_activations


def writes(model, sae):
    """What one unit of each feature writes into v before dividing by sigma (standardised)."""
    d = sae.decoder.weight.detach()
    gamma = model.head_norm.weight.detach()
    head_v = model.head.weight.detach()[1, :, 0, 0]
    return ((head_v * gamma)[:, None] * (d - d.mean(dim=0))).sum(dim=0)


def attribute(model, sae, inputs, w):
    """Activations, pieces (cells, features), error piece, constant and the model's own dv."""
    tokens = token_activations(model, inputs, "blocks.6")
    with torch.no_grad():
        z = sae.encode(tokens)
        sigma = torch.sqrt(tokens.var(dim=1, unbiased=False) + 1e-5)
        error = tokens - sae.decoder(z)
        head_v = model.head.weight[1, :, 0, 0]
        error_piece = ((error - error.mean(1, keepdim=True)) * model.head_norm.weight
                       * head_v).sum(1) / sigma
        constant = float((head_v * model.head_norm.bias).sum() + model.head.bias[1])
        dv = (model(torch.as_tensor(inputs)) - torch.as_tensor(inputs)[:, -1])[:, 1].reshape(-1)
    return z, z * w / sigma[:, None], error_piece, constant, dv, sigma


def removal_effect(model, sae, inputs, features, waist, control):
    """Actual change of (waist - control) dv when ``features`` are set to 0 for one call."""
    x = torch.as_tensor(inputs)
    with torch.no_grad():
        base = model(x)[0, 1].numpy()
        handle = model.get_submodule("blocks.6").register_forward_hook(
            edit_hook(sae, features, 0.0))
        edited = model(x)[0, 1].numpy()
        handle.remove()
    delta = edited - base
    return delta[waist].mean() - delta[control].mean()


def ranking_figure(rows, evaluation, selected, out_path, top=15):
    rows = sorted(rows, key=lambda r: -abs(r["discovery_difference"]))[:top]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(y, [r["discovery_difference"] for r in rows], color="#cccccc",
            label="discovery seeds (used to choose)")
    for marker, seed in zip("os^", evaluation):
        ax.scatter([r[f"seed_{seed}"] for r in rows], y, marker=marker, color="#c44e52",
                   zorder=3, label=f"evaluation seed {seed}")
    ax.set_yticks(y, [f"feature {r['feature']}" + (" *" if r["feature"] in selected else "")
                      for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_xlabel("waist minus control contribution to predicted dv (v units per call)\n"
                  "negative = makes the waist lose v faster than a matched blob")
    ax.set_title("Which features make the waist drain faster?  (* = candidate)")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="data/gray_scott.npz")
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--source", default="results/division_candidates/summary.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-difference", type=float, default=0.001)
    parser.add_argument("--group", type=int, nargs="+", default=None,
                        help="a feature group to summarise and check as a whole")
    parser.add_argument("--top", type=int, default=15, help="features shown in ranking.png")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    source = json.loads(Path(args.source).read_text())
    discovery, evaluation = source["discovery_seeds"], source["evaluation_seeds"]
    data = load_dataset(args.data)
    s, mean, std = data["settings"], data["mean"], data["std"]
    offset = len(data["splits"]["train"]["inputs"]) + s["gap"] + 60
    if offset != source["simulation_start_calls_after_warmup"]:
        raise ValueError("dataset settings do not match the source simulations")
    model, sae = load_models(args.model_dir)
    w = writes(model, sae)
    val = data["splits"]["val"]["inputs"][::12].astype(np.float32)
    with torch.no_grad():
        rate = (sae.encode(token_activations(model, val, "blocks.6")) > 0).float().mean(0).numpy()

    threshold, n = source["component_threshold"], s["N"]
    events, example, max_error = [], None, 0.0
    for seed in discovery + evaluation:
        seed_data = next(e for e in source["per_seed"] if e["seed"] == seed)
        print(f"seed {seed}: simulating", flush=True)
        u, v = seed_pattern(n, s["n_spots"], np.random.default_rng(seed))
        u, v = advance(u, v, s["warm_up"] + offset * s["stride"], s["F"], s["k"], s["dt"])
        trajectory = integrate(u, v, (seed_data["state_count"] - 1) * s["stride"], s["F"],
                               s["k"], s["dt"], sample_every=s["stride"])
        segmented = [components(frame[1], threshold) for frame in trajectory]
        selected, _ = select_events(trajectory, segmented, seed_data, threshold, 0.03)
        for item in selected:
            if item["control_mask"] is None:
                continue
            t = item["event"]["state"]
            inputs = ((trajectory[None, [t - 1, t]] - mean[None, None, :, None, None])
                      / std[None, None, :, None, None]).astype(np.float32)
            z, pieces, error_piece, constant, dv, sigma = attribute(model, sae, inputs, w)
            total = pieces.sum(1) + error_piece + constant
            max_error = max(max_error, float((total - dv).abs().max()))
            waist, control = item["waist_mask"], item["control_mask"]
            pieces = pieces.numpy().reshape(n, n, -1) * std[1]
            events.append({"seed": seed, "inputs": inputs, "waist": waist, "control": control,
                           "difference": pieces[waist].mean(0) - pieces[control].mean(0),
                           "dv_waist": float(dv.reshape(n, n)[waist].mean()) * std[1],
                           "dv_control": float(dv.reshape(n, n)[control].mean()) * std[1]})
            if example is None:  # the receipt of the first waist cell and control centre
                cells = {"waist": item["waist"], "control": (item["event"]["control"]["row"],
                                                             item["event"]["control"]["col"])}
                example = {"seed": seed, "state": t}
                for name, (r, c) in cells.items():
                    i = r * n + c
                    active = torch.nonzero(z[i]).flatten().tolist()
                    example[name] = {
                        "cell": [int(r), int(c)], "sigma": float(sigma[i]),
                        "model_dv": float(dv[i]) * std[1],
                        "error_piece": float(error_piece[i]) * std[1],
                        "constant": constant * std[1],
                        "features": sorted(({"feature": f, "activation": float(z[i, f]),
                                             "write": float(w[f]) * std[1],
                                             "piece": float(pieces[r, c, f])} for f in active),
                                           key=lambda e: -abs(e["piece"]))}

    difference = np.stack([e["difference"] for e in events])
    seeds = np.array([e["seed"] for e in events])
    disc = difference[np.isin(seeds, discovery)].mean(0)
    per_seed = {seed: difference[seeds == seed].mean(0) for seed in evaluation}
    write_v = w.numpy() * std[1]
    candidates = [f for f in range(len(disc)) if disc[f] < -args.min_difference
                  and all(per_seed[x][f] < 0 for x in evaluation)]
    print(f"candidates: {candidates}", flush=True)

    rows = [{"feature": f, "write": float(write_v[f]), "firing_rate": float(rate[f]),
             "discovery_difference": float(disc[f]),
             **{f"seed_{x}": float(per_seed[x][f]) for x in evaluation},
             "fraction_events_negative": float((difference[:, f] < 0).mean()),
             "candidate": f in candidates} for f in range(len(disc))]
    checks = {}
    for features in [[f] for f in candidates] + ([args.group] if args.group else []):
        predicted = -difference[:, features].sum(1)
        actual = np.array([removal_effect(model, sae, e["inputs"], features, e["waist"],
                                          e["control"]) for e in events]) * std[1]
        checks[",".join(map(str, features))] = {
            "attribution_predicts": float(predicted.mean()), "actual": float(actual.mean()),
            "correlation_over_events": float(np.corrcoef(predicted, actual)[0, 1])}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "features.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ranking_figure(rows, evaluation, candidates, out / "ranking.png", args.top)
    summary = {
        "events_per_seed": {str(x): int((seeds == x).sum()) for x in discovery + evaluation},
        "max_abs_attribution_error_standardised": max_error,
        "predicted_dv": {"waist": float(np.mean([e["dv_waist"] for e in events])),
                         "control": float(np.mean([e["dv_control"] for e in events]))},
        "arguments": vars(args), "candidates": candidates,
        "removal_check": checks, "worked_example": example}
    if args.group:
        group_sum = difference[:, args.group].sum(1)
        summary["group_difference"] = {"mean": float(group_sum.mean()),
                                       "fraction_events_negative": float((group_sum < 0).mean())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary.get(k) for k in ("events_per_seed", "predicted_dv", "candidates",
                                                  "group_difference", "removal_check")}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
