"""Run ordinary lm-eval scoring separately for each R2 and Neo-FSR2 multiplier."""
import argparse
import gc
import json
import os
from datetime import datetime
from pathlib import Path

SCHEDULE = {"r2": 32, "neo_fsr2": 16}
TASK_DIRS = {"mmlu": "mmlu/default", "piqa": "piqa", "commonsense_qa": "commonsense_qa",
             "hellaswag": "hellaswag", "arc_easy": "arc"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r2", type=Path, default=Path("runs/r2"))
    parser.add_argument("--neo-fsr2", type=Path, default=Path("runs/neo_fsr2"))
    parser.add_argument("--models", nargs="+", choices=SCHEDULE, default=list(SCHEDULE))
    parser.add_argument("--multipliers", nargs="+", type=int, choices=range(2, 7), default=list(range(2, 7)))
    parser.add_argument("--tasks", nargs="+", choices=TASK_DIRS, default=list(TASK_DIRS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    jobs = [(name, getattr(args, name), SCHEDULE[name], m)
            for name in args.models for m in args.multipliers]
    if args.dry_run:
        for name, path, batch, m in jobs:
            print(f"{name} x{m} batch={batch} checkpoint={path}")
        return

    os.environ.setdefault("HF_HOME", str(Path.cwd() / ".cache/huggingface"))
    import torch
    import lm_eval.tasks
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager
    from lm_eval.utils import handle_non_serializable
    from .configuration_recur import RecurConfig
    from .modeling_scaled_repeat import RecurrentTransformerScaledRepeat
    from .modeling_neo_repeat import RecurrentTransformerScaledBlockAttnResRepeat

    class SingleLM(HFLM):
        def _get_config(self, pretrained, **kwargs):
            self._config = RecurConfig.from_pretrained(pretrained, **kwargs)

    class R2LM(SingleLM):
        AUTO_MODEL_CLASS = RecurrentTransformerScaledRepeat

    class NeoLM(SingleLM):
        AUTO_MODEL_CLASS = RecurrentTransformerScaledBlockAttnResRepeat

    for name in args.models:
        checkpoint = getattr(args, name)
        if not (checkpoint / "config.json").is_file():
            parser.error(f"Missing {checkpoint}/config.json. Set --{name.replace('_', '-')}.")
        config = RecurConfig.from_pretrained(checkpoint)
        expected = "scaled_plain" if name == "r2" else "scaled_block_attnres"
        if config.variant != expected or [n for _, n in config.recur_pattern] != [2]:
            parser.error(f"{checkpoint} is not a {name} checkpoint")

    task_root = Path(lm_eval.tasks.__file__).parent
    paths = [task_root / TASK_DIRS[t] for t in args.tasks]
    for name, checkpoint, batch, m in jobs:
        print(f"Starting {name} x{m} batch={batch} checkpoint={checkpoint}", flush=True)
        model_args = dict(pretrained=str(checkpoint), loop_multiplier=m, dtype="float32", backend="causal")
        loader = R2LM if name == "r2" else NeoLM
        lm = loader(**model_args, batch_size=batch, device=args.device)
        if lm.model.config.loop_multiplier != m:
            raise RuntimeError("Model did not load the requested multiplier")
        results = simple_evaluate(
            model=lm, model_args=model_args, tasks=args.tasks,
            task_manager=TaskManager(include_defaults=False, include_path=paths),
            num_fewshot=5, batch_size=batch, device=args.device, limit=args.limit,
            random_seed=0, numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0,
            log_samples=False,
        )
        root = Path(f"runs/lm-eval/{name}-repeat/5shot-seed0")
        if args.limit:
            root /= f"limit-{args.limit}"
        folder = root / f"x{m}"
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"results_{datetime.now():%Y-%m-%dT%H-%M-%S.%f}.json"
        output.write_text(json.dumps(results, default=handle_non_serializable, indent=2), encoding="utf-8")
        print(output, {task: results["results"][task]["acc,none"] for task in args.tasks}, flush=True)
        del lm, results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
