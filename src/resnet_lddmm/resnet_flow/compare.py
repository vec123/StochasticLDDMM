"""Compare finished (or running) runs by their loss logs.

    python -m src.resnet_lddmm.resnet_flow.compare RUN_DIR [RUN_DIR ...]
        [--terms total data kinetic] [--out compare.png] [--log]

Reads each run's ``loss_logs/loss_history.jsonl`` (training steps) and
``loss_logs/val_history.jsonl`` (eval-mode passes, train.val_every). Prints the
last logged value of every term per run and split; with ``--out``, plots one
panel per term, train solid and val dashed, one colour per run.

Under noise the training values are Monte Carlo estimates of E_W[loss], while
val (noise.eval_policy "zero") scores the drift alone -- so compare a noisy and a
deterministic run on val.
"""

import argparse
import json
import os

SPLITS = {"train": "loss_history.jsonl", "val": "val_history.jsonl"}


def load_history(run_dir, split):
    """The run's records for ``split``, oldest first; [] when it logged none."""
    path = os.path.join(run_dir, "loss_logs", SPLITS[split])
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def series(records, term):
    """[(step, value)] of one term, unweighted; "total" is the composed loss."""
    points = []
    for record in records:
        if term == "total":
            value = record.get("total")
        else:
            value = record.get("terms", {}).get(term, {}).get("value")
        if value is not None:
            points.append((record["step"], value))
    return points


def summary(histories, terms):
    """The last value of each term, one line per run and split."""
    name_width = max(len(_label(run)) for run in histories)
    lines = [f"{'run':{name_width}s}  split   step" + "".join(f"{t:>14s}" for t in terms)]
    for run, splits in histories.items():
        for split, records in splits.items():
            if not records:
                continue
            cells = []
            for term in terms:
                points = series(records, term)
                cells.append(f"{points[-1][1]:14.6g}" if points else f"{'-':>14s}")
            lines.append(f"{_label(run):{name_width}s}  {split:5s} {records[-1]['step']:6d}"
                         + "".join(cells))
    return "\n".join(lines)


def plot(histories, terms, out, log=False):
    """One panel per term: train solid, val dashed, a colour per run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(terms), figsize=(5 * len(terms), 4), squeeze=False)
    for ax, term in zip(axes[0], terms):
        for i, (run, splits) in enumerate(histories.items()):
            for split, style in (("train", "-"), ("val", "--")):
                points = series(splits[split], term)
                if points:
                    steps, values = zip(*points)
                    ax.plot(steps, values, style, color=f"C{i}", label=f"{_label(run)} {split}")
        ax.set_title(term)
        ax.set_xlabel("step")
        if log:
            ax.set_yscale("log", nonpositive="mask")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _label(run_dir):
    return os.path.basename(os.path.normpath(run_dir))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare runs by their loss logs.")
    parser.add_argument("runs", nargs="+", help="run output directories")
    parser.add_argument("--terms", nargs="+", default=["total", "data", "kinetic"],
                        help="terms to show (default: total data kinetic)")
    parser.add_argument("--out", help="write the curves to this image")
    parser.add_argument("--log", action="store_true", help="log-scale y axes")
    args = parser.parse_args(argv)

    histories = {run: {split: load_history(run, split) for split in SPLITS}
                 for run in args.runs}
    empty = [run for run, splits in histories.items() if not any(splits.values())]
    if empty:
        parser.error(f"no loss_logs found in: {', '.join(empty)}")

    print(summary(histories, args.terms))
    if args.out:
        plot(histories, args.terms, args.out, log=args.log)
        print(f"curves -> {args.out}")


if __name__ == "__main__":
    main()
