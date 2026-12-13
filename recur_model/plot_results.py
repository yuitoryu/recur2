"""Regenerate the six model figure sets from combined evaluation JSONL files."""
import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np

from . import plot_output_distances as plots

try:
    from orjson import loads
except ImportError:
    loads = json.loads


class Comparison:
    def __init__(self, stack, scratch, *, measure_distance):
        self.distance = None
        if measure_distance:
            self.distance = plots.Samples(stack.enter_context(TemporaryFile(dir=scratch, buffering=1024 * 1024)))
        self.cos_sum = np.zeros(0)
        self.cos_count = np.zeros(0, dtype=np.int64)
        self.whole_cos = []

    def add(self, record):
        cos = np.asarray(record["tokenwise_cosine"])
        if self.distance is not None:
            tokens = record["tokenwise"]
            if len(tokens) != len(cos):
                raise ValueError("Token metric lengths differ")
            self.distance.append(tokens, record["whole"])
        if len(cos) > len(self.cos_sum):
            self.cos_sum.resize(len(cos))
            self.cos_count.resize(len(cos))
        valid = np.isfinite(cos)
        self.cos_sum[:len(cos)] += np.where(valid, cos, 0)
        self.cos_count[:len(cos)] += valid
        self.whole_cos.append(record["whole_cosine"])

    def means(self):
        distance = self.distance.means() if self.distance is not None else None
        cos = np.divide(self.cos_sum, self.cos_count, where=self.cos_count > 0,
                        out=np.full(len(self.cos_sum), np.nan))
        whole = np.asarray(self.whole_cos)
        finite = whole[np.isfinite(whole)]
        return distance, plots.Means(cos, finite.mean() if len(finite) else np.nan)


def generate(model, step, source, output, *, include_even_ffn=True):
    comparisons = {}
    with ExitStack() as stack:
        with source.open("rb", buffering=8 * 1024 * 1024) as stream:
            for line in stream:
                for record in loads(line)["comparisons"]:
                    if not include_even_ffn and record["kind"] == plots.EVEN_FFN:
                        continue
                    loc = plots.Location.from_record(record)
                    if loc not in comparisons:
                        comparisons[loc] = Comparison(stack, output.parent,
                                                      measure_distance=loc.kind != plots.FIRST_LOOP_INPUT)
                    comparisons[loc].add(record)
        means = {loc: data.means() for loc, data in comparisons.items()}
    if {loc.group for loc in means} != {1}:
        raise ValueError(f"Unexpected groups for {model}")
    kinds = (*plots.LOOP_REFERENCES, plots.ADJACENT_LAYERS)
    if include_even_ffn:
        kinds += (plots.EVEN_FFN,)
    for index, metric in enumerate(("distance", "cosine")):
        def save(fig, path):
            comparison, scale = path.name.rsplit("-", 1)
            for ext in ("png", "svg"):
                folder = output / ext / model
                folder.mkdir(parents=True, exist_ok=True)
                fig.savefig(folder / f"{model}-{comparison}-{metric}-{scale}.{ext}",
                            dpi=320, bbox_inches="tight", pad_inches=0.15)
            plots.plt.close(fig)

        groups = defaultdict(list)
        for loc, values in sorted(means.items()):
            if values[index] is not None:
                groups[loc.kind].append((loc, values[index]))
        checkpoint_label = "Final model" if step == "final" else f"Checkpoint {step}"
        details = f"{model} · {checkpoint_label}"
        for kind in kinds:
            if not groups[kind]:
                raise ValueError(f"Missing {kind} for {model}")
            kwargs = dict(cosine=metric == "cosine", save=save)
            if kind in plots.LOOP_REFERENCES:
                records = groups[plots.FIRST_LOOP_INPUT] + groups[kind]
                plots.plot_loops(records, kind, details, output, **kwargs)
            else:
                plots.plot_layer_pairs(groups[kind], details, output, kind, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    for model, step in (("r2", 24880), ("neo_fsr2", 24880), ("r4", 25399),
                        ("neo_fsr4", 25399), ("r6", 24880), ("neo_fsr6", 25399)):
        source = args.runs / model / f"output_differences-{step}-layers-loops-even-ffn.jsonl"
        print(f"Reading {model} ({source.stat().st_size / 1e9:.1f} GB)", flush=True)
        generate(model, step, source, args.output)
        print(f"Rendered {model}", flush=True)
