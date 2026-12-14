"""One pass per input batch, with a likelihood result for each Neo-FSR exit."""
import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import torch
import lm_eval.tasks
from lm_eval import simple_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from lm_eval.utils import handle_non_serializable
from tqdm import tqdm

from .configuration_recur import RecurConfig
from .modeling_neo_repeat import RecurrentTransformerScaledBlockAttnResRepeat

TASKS = ("mmlu", "piqa", "commonsense_qa", "hellaswag", "arc_easy")


@register_model("recur-repeat")
class RepeatLM(HFLM):
    AUTO_MODEL_CLASS = RecurrentTransformerScaledBlockAttnResRepeat

    def _get_config(self, pretrained, **kwargs):
        self._config = RecurConfig.from_pretrained(pretrained, **kwargs)

    def __init__(self, pretrained, multipliers, **kwargs):
        super().__init__(pretrained=pretrained, backend="causal", **kwargs)
        self.multipliers = multipliers

    @torch.inference_mode()
    def _loglikelihood_tokens(self, requests, disable_tqdm=False, override_bs=None):
        # As in HFLM, options differing only in the final token share an input.
        groups = defaultdict(list)
        answers = [{} for _ in requests]
        for index, (_, context, continuation) in enumerate(requests):
            if not context or not 0 < len(continuation) <= self.max_length:
                raise ValueError("Invalid context or continuation length")
            inp = tuple((context + continuation)[-self.max_length - 1:-1])
            groups[inp].append((index, continuation))

        inputs = sorted(groups, key=len, reverse=True)
        size = override_bs or self.batch_size
        for start in tqdm(range(0, len(inputs), size), disable=disable_tqdm, desc="Shared batches"):
            batch = inputs[start:start + size]
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(x, device=self.device) for x in batch], batch_first=True
            )
            # Only project positions that actually predict answer tokens.
            rows, cols, choices = [], [], []
            for row, inp in enumerate(batch):
                width = max(len(tokens) for _, tokens in groups[inp])
                rows.extend([row] * width)
                cols.extend(range(len(inp) - width, len(inp)))
                for index, tokens in groups[inp]:
                    choices.append((index, slice(len(rows) - len(tokens), len(rows)),
                                    torch.tensor(tokens, device=self.device)))
            positions = (torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device))

            def consume(multiplier, logits):
                probs = logits.log_softmax(-1, dtype=self.softmax_dtype)
                greedy = probs.argmax(-1)
                for index, span, tokens in choices:
                    score = probs[span].gather(1, tokens[:, None]).sum()
                    answers[index][multiplier] = (float(score), bool((greedy[span] == tokens).all()))

            self.model.score_exits(ids, self.multipliers, consume, positions=positions)
        return answers


class ExitFilter:
    """Expose each exit as an independent lm-eval metric filter."""
    def __init__(self, multiplier):
        self.multiplier = multiplier
        self.name = f"x{multiplier}"

    def apply(self, instances):
        for instance in instances:
            instance.filtered_resps[self.name] = instance.resps[0][self.multiplier]


class ExitTasks(TaskManager):
    def __init__(self, multipliers, tasks):
        # Avoid scanning thousands of unrelated YAML files on WSL-mounted drives.
        root = Path(lm_eval.tasks.__file__).parent
        folders = {"arc_easy": "arc", "mmlu": "mmlu/default"}
        paths = [root / folders.get(task, task) for task in tasks]
        super().__init__(include_defaults=False, include_path=paths)
        self.multipliers = multipliers

    def load(self, *args, **kwargs):
        loaded = super().load(*args, **kwargs)
        for task in loaded["tasks"].values():
            if task.get_config("output_type") != "multiple_choice":
                raise ValueError("Only multiple-choice likelihood tasks are supported")
            task._filters = [ExitFilter(m) for m in self.multipliers]
        return loaded


def split_results(results, multiplier):
    output = dict(results)
    suffix = f",x{multiplier}"

    def select(metrics):
        selected = {}
        for key, value in metrics.items():
            if key == "sample_count" and isinstance(value, dict):
                selected[key] = select(value)
            elif key.endswith(suffix):
                selected[key.removesuffix(suffix) + ",none"] = value
            elif "," not in key:
                selected[key] = value
        return selected

    for section in ("results", "groups"):
        if section in results:
            output[section] = {name: select(metrics) for name, metrics in results[section].items()}
    output["config"] = dict(results["config"], loop_multiplier=multiplier)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["neo_fsr2", "neo_fsr4", "neo_fsr6"])
    parser.add_argument("multipliers", nargs="+", type=int)
    parser.add_argument("--checkpoint", help="Local model and tokenizer directory (default: runs/<model>)")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    targets = sorted(set(args.multipliers))
    if min(targets) < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Multipliers, batch size and limit must be positive")
    checkpoint = args.checkpoint or f"runs/{args.model}"
    if not (Path(checkpoint) / "config.json").is_file():
        parser.error(f"Missing {checkpoint}/config.json. Specify --checkpoint <directory>.")
    lm = RepeatLM(checkpoint, targets, device=args.device, batch_size=args.batch_size, dtype="float32")
    if lm.config.recur_pattern[0][1] != int(args.model.removeprefix("neo_fsr")):
        parser.error(f"Checkpoint loop count does not match {args.model}")
    results = simple_evaluate(
        model=lm, tasks=args.tasks, task_manager=ExitTasks(targets, args.tasks), num_fewshot=5,
        model_args=dict(pretrained=checkpoint, multipliers=targets, dtype="float32"),
        device=args.device, batch_size=args.batch_size, limit=args.limit, log_samples=False,
        random_seed=0, numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0,
    )
    root = Path(f"runs/lm-eval/{args.model}-repeat/5shot-seed0")
    if args.limit:
        root /= f"limit-{args.limit}"
    stamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S.%f")
    for m in targets:
        output = split_results(results, m)
        path = root / f"x{m}" / f"results_{stamp}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, default=handle_non_serializable, indent=2))
        summary = {name: output["results"][name]["acc,none"] for name in args.tasks}
        path.with_suffix(".log").write_text(json.dumps(summary, indent=2))
        print(path, summary)


if __name__ == "__main__":
    main()
