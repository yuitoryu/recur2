"""Plot relative output distances from an evaluation JSONL file."""

import argparse
import json
import math
import re
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO, NamedTuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


ADJACENT_LAYERS = "adjacent_layers"
EVEN_FFN = "even_ffn"
FIRST_LOOP_INPUT = "first_loop_input"
LOOP_REFERENCES = {
    "from_first_loop": ("first", "Loop 1"),
    "adjacent_loops": ("previous", "Previous Loop"),
}


class Location(NamedTuple):
    group: int
    kind: str
    loop: int
    earlier: int
    later: int

    @classmethod
    def from_record(cls, record):
        kind = record["kind"]
        if kind in (ADJACENT_LAYERS, EVEN_FFN):
            return cls(record["group"], kind, record["loop"], record["from_layer"], record["to_layer"])
        if kind in LOOP_REFERENCES or kind == FIRST_LOOP_INPUT:
            return cls(record["group"], kind, 0, record["from_loop"], record["to_loop"])
        raise ValueError(f"Unknown comparison kind {kind!r}")


class Means(NamedTuple):
    tokenwise: np.ndarray
    whole: float


def filtered_mean(values):
    finite = values[np.isfinite(values)].astype(np.float64, copy=False)
    if not finite.size:
        return math.nan
    q1, q3 = np.quantile(finite, [0.25, 0.75], method="linear")
    return float(finite[finite <= q3 + 3 * (q3 - q1)].mean())


@dataclass
class Samples:
    tokens: BinaryIO
    lengths: list[int] = field(default_factory=list)
    whole: list[float] = field(default_factory=list)

    def append(self, tokens, whole):
        # The evaluator serializes FP32 distances. Keep them on disk until aggregation.
        self.tokens.write(np.asarray(tokens, dtype=np.float32).tobytes())
        self.lengths.append(len(tokens))
        self.whole.append(whole)

    def means(self):
        self.tokens.seek(0)
        values = np.fromfile(self.tokens, dtype=np.float32)
        max_length = max(self.lengths)
        if min(self.lengths) == max_length:
            by_position = values.reshape(len(self.lengths), max_length).T.copy()
        else:
            by_position = np.full((max_length, len(self.lengths)), np.nan, dtype=np.float32)
            offset = 0
            for index, length in enumerate(self.lengths):
                by_position[:length, index] = values[offset:offset + length]
                offset += length
        return Means(np.array([filtered_mean(position) for position in by_position]),
                     filtered_mean(np.asarray(self.whole, dtype=np.float64)))


def load_distances(source):
    samples = {}
    with ExitStack() as stack, source.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            for record in json.loads(line)["comparisons"]:
                if record["kind"] == FIRST_LOOP_INPUT:
                    continue
                if "tokenwise" not in record:
                    raise ValueError("Use a distance evaluation JSONL file. This file has no tokenwise distances.")
                location = Location.from_record(record)
                if location not in samples:
                    samples[location] = Samples(stack.enter_context(TemporaryFile()))
                samples[location].append(record["tokenwise"], record["whole"])
        if not samples:
            raise ValueError(f"No distance comparisons found in {source}")
        return {location: data.means() for location, data in samples.items()}


def make_figure(title, details, *, rows=1, columns=1, legend_items=0, width=9.4):
    legend_columns = min(legend_items, 5 if columns == 1 else 7)
    legend_rows = math.ceil(legend_items / legend_columns) if legend_columns else 0
    header_height = (0.3 if details else 0.12) + 0.29 * legend_rows
    panel_height = 3.5 if rows == 1 else 2.75
    fig = plt.figure(figsize=(width, rows * panel_height + header_height + 0.85), layout="constrained")
    fig.suptitle(title, fontsize=17, fontweight="bold")
    grid = fig.add_gridspec(rows + 1, columns, height_ratios=[header_height] + [panel_height] * rows)
    header = fig.add_subplot(grid[0, :])
    header.set_axis_off()
    if details:
        header.text(0.5, 1, details, ha="center", va="top", fontsize=10, color="#45566a")
    axes = [fig.add_subplot(grid[row + 1, column]) for row in range(rows) for column in range(columns)]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce6ee", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    return fig, header, axes, legend_columns


def draw_legend(header, handles, columns):
    header.legend(handles.values(), handles.keys(), loc="lower center", ncol=columns, frameon=False)


def token_line(ax, values, **style):
    y = values[1:-1]
    x = np.arange(2, 2 + len(y))
    # A finite point surrounded by gaps needs a marker to be visible.
    finite = np.pad(np.isfinite(y), 1)
    isolated = finite[1:-1] & ~finite[:-2] & ~finite[2:]
    line, = ax.plot(x, y, linestyle="-", marker="o", markersize=3,
                    markevery=np.flatnonzero(isolated), **style)
    return line


def set_token_axis(ax, token_count):
    start, end = 2, token_count - 1
    if end < start:
        ax.set_xticks([])
        return
    limits = (start, end) if start < end else (start - 0.5, start + 0.5)
    ax.set_xlim(*limits)
    ax.set_xticks(np.linspace(start, end, num=min(5, end - start + 1)).round().astype(int))
    ax.margins(y=0.065)


def save_figure(fig, path):
    for extension in (".png", ".svg"):
        fig.savefig(path.with_suffix(extension), dpi=320, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_loops(records, kind, details, output_dir, *, cosine=False, save=save_figure):
    suffix, reference = LOOP_REFERENCES[kind]
    if any(location.kind == FIRST_LOOP_INPUT for location, _ in records):
        details = " · ".join(filter(None, (details, "Loop 1 compared with its input")))
    fig, header, (ax,), columns = make_figure(f"Token Cosine Similarity to {reference}" if cosine else f"Token Distance from {reference}", details,
                                              legend_items=len(records))
    handles = {}
    for location, means in records:
        label = "Input → Loop 1" if location.kind == FIRST_LOOP_INPUT else f"Loop {location.earlier} → {location.later}"
        handles[label] = token_line(ax, means.tokenwise)
    draw_legend(header, handles, columns)
    set_token_axis(ax, max(len(means.tokenwise) for _, means in records))
    ax.set(xlabel="Token position", ylabel="Mean cosine similarity" if cosine else "Mean relative L2 distance")
    save(fig, output_dir / f"loops-vs-{suffix}-tokenwise")

    fig, _, (ax,), _ = make_figure(f"Sequence Cosine Similarity to {reference}" if cosine else f"Sequence Distance from {reference}", details)
    whole = {location.later: means.whole for location, means in records}
    if not cosine:
        whole[1] = 0.0
    loops = range(min(whole), max(whole) + 1)
    ax.plot(loops, [whole.get(loop, np.nan) for loop in loops], linestyle="-", marker="o")
    ax.set(xlabel="Loop", ylabel="Mean cosine similarity" if cosine else "Mean relative Frobenius distance", ylim=(None, None) if cosine else (0, None))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    save(fig, output_dir / f"loops-vs-{suffix}-whole")


def plot_layer_pairs(records, details, output_dir, kind, *, cosine=False, save=save_figure):
    even = kind == EVEN_FFN
    title = "Between Even-Layer FFN Outputs" if even else "Between Layers"
    prefix = "even-ffn" if even else "adjacent-layers"
    by_loop = defaultdict(dict)
    for location, means in records:
        by_loop[location.loop][location.earlier, location.later] = means
    pairs = sorted({pair for layers in by_loop.values() for pair in layers})
    labels = {pair: f"{pair[0]} → {pair[1]}" for pair in pairs}
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = {pair: palette[index % len(palette)] for index, pair in enumerate(pairs)}

    columns = min(2, len(by_loop))
    rows = math.ceil(len(by_loop) / columns)
    fig, header, axes, legend_columns = make_figure(
        f"Token Cosine Similarity {title}" if cosine else f"Token Distance {title}", details, rows=rows, columns=columns,
        legend_items=len(pairs), width=12.8 if columns == 2 else 9.4,
    )
    token_count = max(len(means.tokenwise) for _, means in records)
    handles = {}
    for ax, (loop, layers) in zip(axes, sorted(by_loop.items())):
        for pair, means in sorted(layers.items()):
            handles[labels[pair]] = token_line(ax, means.tokenwise, color=colors[pair])
        set_token_axis(ax, token_count)
        ax.set_title(f"Loop {loop}", loc="left")
    for ax in axes[len(by_loop):]:
        ax.set_visible(False)
    draw_legend(header, {labels[pair]: handles[labels[pair]] for pair in pairs}, legend_columns)
    fig.supxlabel("Token position")
    fig.supylabel("Mean cosine similarity" if cosine else "Mean relative L2 distance")
    save(fig, output_dir / f"{prefix}-tokenwise")

    fig, header, (ax,), legend_columns = make_figure(
        f"Sequence Cosine Similarity {title}" if cosine else f"Sequence Distance {title}", details, legend_items=len(by_loop),
        width=max(9.4, min(22, 0.55 * len(pairs))),
    )
    handles = {}
    positions = range(len(pairs))
    for loop, layers in sorted(by_loop.items()):
        values = [layers[pair].whole if pair in layers else np.nan for pair in pairs]
        handles[f"Loop {loop}"], = ax.plot(positions, values, linestyle="-", marker="o", markersize=4)
    draw_legend(header, handles, legend_columns)
    ax.set_xticks(positions, list(labels.values()), rotation=45 if len(pairs) > 12 else 0)
    ax.set(xlabel="Even layer pair" if even else "Adjacent layer pair", ylabel="Mean cosine similarity" if cosine else "Mean relative Frobenius distance")
    save(fig, output_dir / f"{prefix}-whole")


def render_distances(means, source, output_dir):
    groups = defaultdict(lambda: defaultdict(list))
    for location, values in sorted(means.items()):
        groups[location.group][location.kind].append((location, values))
    checkpoint = re.match(r"output_differences-(\d+)(?:-|$)", source.stem)
    multiple_groups = len(groups) > 1
    for group, comparisons in groups.items():
        folder = output_dir / f"group-{group}" if multiple_groups else output_dir
        folder.mkdir(parents=True, exist_ok=True)
        details = [f"Checkpoint {checkpoint[1]}"] if checkpoint else []
        if multiple_groups or group != 1:
            details.append(f"Group {group}")
        subtitle = " · ".join(details)
        for kind in LOOP_REFERENCES:
            if kind in comparisons:
                plot_loops(comparisons[kind], kind, subtitle, folder)
        for kind in (ADJACENT_LAYERS, EVEN_FFN):
            if kind in comparisons:
                plot_layer_pairs(comparisons[kind], subtitle, folder, kind)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Evaluation JSONL file containing tokenwise and whole distances")
    parser.add_argument("--output-dir", type=Path, help="Defaults to analysis/<input stem> beside the input file")
    args = parser.parse_args()
    output_dir = args.output_dir or args.input.parent / "analysis" / args.input.stem
    try:
        print(f"Aggregating distances from {args.input}", flush=True)
        means = load_distances(args.input)
        render_distances(means, args.input, output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Wrote distance figures to {output_dir}")


if __name__ == "__main__":
    main()
