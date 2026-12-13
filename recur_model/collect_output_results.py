"""Evaluate all six recurrent models and export distance and cosine figures."""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp


REPO_ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZES = {"r2": 32, "r4": 32, "r6": 32, "neo_fsr2": 16, "neo_fsr4": 16, "neo_fsr6": 12}
FULL_EVALUATION = re.compile(r"output_differences-(\d+|final)-layers-loops-even-ffn\.jsonl")
LAYER_LOOP_EVALUATION = re.compile(r"output_differences-(\d+|final)\.jsonl")


def run_directory(runs, model):
    names = (model, model.replace("_", ""), model.replace("_", "-")) if "_" in model else (model,)
    for name in names:
        directory = runs / name
        if directory.is_dir():
            return directory
    raise ValueError(f"No run directory for {model} in {runs} (looked for {', '.join(names)})")


def collect_and_plot(model, run, config, output, *, compile_layers, include_even_ffn=True):
    from .plot_results import generate

    with TemporaryDirectory(prefix=f".{model}-", dir=output) as temp:
        work = Path(temp)
        command = [
            sys.executable, "-m", "recur_model.evaluate_outputs", str(config), str(run),
            "--layers", "--loops", "--batch-size", str(BATCH_SIZES[model]),
            "--output-dir", str(work),
        ]
        if include_even_ffn:
            command.append("--even-ffn")
        if compile_layers:
            command.append("--compile")
        print(f"[{model}] Evaluating {run}", flush=True)
        subprocess.run(command, cwd=REPO_ROOT, check=True)
        evaluation_name = FULL_EVALUATION if include_even_ffn else LAYER_LOOP_EVALUATION
        files = [path for path in work.iterdir() if evaluation_name.fullmatch(path.name)]
        if len(files) != 1 or not files[0].is_file() or files[0].stat().st_size == 0:
            raise ValueError("Expected one nonempty evaluation JSONL")
        captured = files[0]
        step = evaluation_name.fullmatch(captured.name)[1]
        data_dir = output / "jsonl" / model
        data_dir.mkdir(parents=True, exist_ok=True)
        capture_dir = Path(mkdtemp(prefix="run-", dir=data_dir))
        jsonl = capture_dir / captured.name
        captured.replace(jsonl)

        print(f"[{model}] Plotting {jsonl}", flush=True)
        figures = work / "figures"
        generate(model, step, jsonl, figures, include_even_ffn=include_even_ffn)
        for extension in ("png", "svg"):
            dest = output / extension / model
            dest.mkdir(parents=True, exist_ok=True)
            for figure in (figures / extension / model).iterdir():
                figure.replace(dest / figure.name)
        jsonl.unlink()
        capture_dir.rmdir()
        print(f"[{model}] Done. Removed the evaluation JSONL.", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Each run uses the checkpoint with the highest step number.",
    )
    parser.add_argument("runs", type=Path, help="Directory containing the six model runs")
    parser.add_argument("output", type=Path, help="Directory for figures and any retained evaluation JSONL")
    parser.add_argument("--no-compile", action="store_true", help="Evaluate without torch.compile")
    parser.add_argument("--no-even-ffn", action="store_true", help="Skip measuring and plotting even-layer FFN comparisons")
    args = parser.parse_args()
    runs = args.runs.resolve()
    if not runs.is_dir():
        parser.error(f"Runs directory does not exist: {runs}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    for model in BATCH_SIZES:
        try:
            run = run_directory(runs, model)
            config = REPO_ROOT / "configs2" / model
            if not (config / "train.yaml").is_file():
                raise ValueError(f"Missing training config: {config / 'train.yaml'}")
            collect_and_plot(model, run, config, output, compile_layers=not args.no_compile,
                             include_even_ffn=not args.no_even_ffn)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            parser.exit(1, f"[{model}] {exc}\n")
    print(f"Collected and plotted all six models in {output}", flush=True)


if __name__ == "__main__":
    main()
