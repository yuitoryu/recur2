"""Measure layer and loop output changes on the pretraining validation set."""

import argparse
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
from llamafactory.extras.misc import has_tokenized_data
from llamafactory.hparams import DataArguments, ModelArguments
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, DataCollatorWithPadding, HfArgumentParser, Seq2SeqTrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_INDEX_NAME, WEIGHTS_NAME

from .configuration_recur import RecurConfig
from .modeling_recur import RecurForCausalLM


BLOCK_VARIANTS = ("block_attnres", "scaled_block_attnres")


def validate_evaluation_config(config):
    if config.variant in ("plain", "scaled_plain"):
        return
    if config.variant not in BLOCK_VARIANTS:
        raise ValueError(f"Unsupported variant for output evaluation: {config.variant}")
    if len(config.recur_pattern) != 1:
        raise ValueError(f"Expected one group [[layers, repeats]] looping over all layers, got {config.recur_pattern}")
    if config.block_size % 2:
        raise ValueError(f"Block AttnRes evaluation requires an even block_size, got {config.block_size}")
    layers, _ = config.recur_pattern[0]
    layers_per_block = config.block_size // 2
    if layers % layers_per_block:
        raise ValueError(f"{layers} layers per loop must be divisible by block_size / 2 ({layers_per_block})")


def evaluation_checkpoint(run_dir):
    latest = get_last_checkpoint(str(run_dir))
    if latest is not None:
        checkpoint = Path(latest)
        return checkpoint, checkpoint.name.removeprefix("checkpoint-")
    weight_names = (SAFE_WEIGHTS_NAME, SAFE_WEIGHTS_INDEX_NAME, WEIGHTS_NAME, WEIGHTS_INDEX_NAME)
    if not (run_dir / "config.json").is_file() or not any((run_dir / name).is_file() for name in weight_names):
        raise ValueError(f"No checkpoint-<step> or final model found in {run_dir}")
    state = run_dir / "trainer_state.json"
    if state.is_file():
        step = json.loads(state.read_text(encoding="utf-8")).get("global_step")
        if type(step) is int and step >= 0:
            return run_dir, str(step)
    return run_dir, "final"


def compile_layers(model, *, measure_even_ffn=False):
    if model.config.variant in BLOCK_VARIANTS or measure_even_ffn:
        # Compile shared functions so each physical layer can reuse the same graphs.
        attention_forward = torch.compile(torch.nn.MultiheadAttention.forward)
        linear_forward = torch.compile(torch.nn.Linear.forward)
        for group in model.layers:
            for layer in (group if model.config.variant in BLOCK_VARIANTS else group.layers):
                layer.self_attn.forward = partial(attention_forward, layer.self_attn)
                for linear in (layer.linear1, layer.linear2):
                    linear.forward = partial(linear_forward, linear)
        return
    for group in model.layers:
        for layer in group.layers:
            layer.forward = torch.compile(layer.forward)


def validation_data(settings, checkpoint, tokenizer, packing):
    settings = dict(settings, model_name_or_path=str(checkpoint))
    training_packing = settings.get("packing")
    # Factory applies its implicit PT packing default after DataArguments initialization.
    # Explicit packing in the training YAML also affects the effective cutoff length.
    if not packing:
        settings["packing"] = False
    model_args, data_args = HfArgumentParser((ModelArguments, DataArguments)).parse_dict(settings, allow_extra_keys=True)
    data_args.packing = packing
    if data_args.eval_dataset:
        data_args.dataset = None
    if data_args.tokenized_path and (not has_tokenized_data(data_args.tokenized_path)
                                     or packing != (training_packing is not False)):
        data_args.tokenized_path = None
    seed = settings.get("seed", 42)
    set_seed(seed)
    training_args = Seq2SeqTrainingArguments(output_dir=str(checkpoint), seed=seed, report_to="none",
                                            dataloader_num_workers=max(1, settings.get("dataloader_num_workers", 0)))
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    datasets = get_dataset(template, model_args, data_args, training_args, "pt", tokenizer)
    if "eval_dataset" not in datasets:
        raise ValueError("Training YAML must specify a validation dataset (eval_dataset or val_size).")
    validation = datasets["eval_dataset"]
    return validation if isinstance(validation, dict) else {"validation": validation}


def output_metrics(earlier, later, mask, *, cosine_only=False):
    """Return one row per selected metric, with the whole-sample value last."""
    earlier = earlier.float()
    later = later.float()
    base = earlier.norm(dim=-1).masked_fill(~mask, 0)
    base_whole = base.norm(dim=-1, keepdim=True)

    dot = (earlier * later).sum(dim=-1).masked_fill(~mask, 0)
    later_norm = later.norm(dim=-1).masked_fill(~mask, 0)
    numerator = torch.cat((dot, dot.sum(dim=-1, keepdim=True)), dim=-1)
    denominator = torch.cat((base * later_norm, base_whole * later_norm.norm(dim=-1, keepdim=True)), dim=-1)
    cosine = torch.where(denominator == 0, 0.0, numerator / denominator)
    if cosine_only:
        return cosine.unsqueeze(1)

    delta = (later - earlier).norm(dim=-1).masked_fill(~mask, 0)
    whole = delta.norm(dim=-1, keepdim=True) / (base_whole + 1e-8)
    distance = torch.cat((delta / (base + 1e-8), whole), dim=-1)
    return torch.stack((distance, cosine), dim=1)


@torch.inference_mode()
def collect_batch(model, batch, *, measure_layers=True, measure_loops=True, measure_even_ffn=False, cosine_only=False):
    mask = batch["attention_mask"].bool()
    compare = partial(output_metrics, mask=mask, cosine_only=cosine_only)
    positions = iter(
        (group, repeat, layer, depth)
        for group, (depth, repeats) in enumerate(model.config.recur_pattern, 1)
        for repeat in range(1, repeats + 1)
        for layer in range(1, depth + 1)
        if measure_layers or layer == depth
    )
    comparisons = []
    loop_input_comparisons = []
    previous_layer = first_loop = previous_loop = None
    input_group = first_loop_input = None
    block = model.config.variant in BLOCK_VARIANTS
    pending_loop = None
    even_positions = iter(
        (group, repeat, layer)
        for group, (depth, repeats) in enumerate(model.config.recur_pattern, 1)
        for repeat in range(1, repeats + 1)
        for layer in range(2, depth + 1, 2)
    )
    previous_even = None

    def record_even_ffn(_module, _inputs, output, *, scale):
        nonlocal previous_even
        group, repeat, layer = next(even_positions)
        if scale != 1.0:
            output = scale * output
        if layer > 2:
            position = dict(kind="even_ffn", group=group, loop=repeat, from_layer=layer - 2, to_layer=layer)
            comparisons.append((position, compare(previous_even, output)))
        previous_even = output

    def record_loop(group, repeat, output):
        nonlocal first_loop_input, first_loop, previous_loop
        if repeat == 1:
            position = dict(kind="first_loop_input", group=group, from_loop=0, to_loop=1)
            cosine = output_metrics(first_loop_input, output, mask, cosine_only=True)
            loop_input_comparisons.append((position, cosine))
            first_loop_input = None
            first_loop = output
        else:
            adjacent = compare(previous_loop, output)
            position = dict(kind="adjacent_loops", group=group, from_loop=repeat - 1, to_loop=repeat)
            comparisons.append((position, adjacent))
            from_first = adjacent if repeat == 2 else compare(first_loop, output)
            comparisons.append((dict(kind="from_first_loop", group=group, from_loop=1, to_loop=repeat), from_first))
        previous_loop = output

    def capture_boundary(_module, inputs, *, group=None):
        nonlocal pending_loop, input_group, first_loop_input
        if pending_loop is not None:
            record_loop(*pending_loop, inputs[0])
            pending_loop = None
        if group is not None and input_group != group:
            input_group, first_loop_input = group, inputs[0]

    def record_layer(_module, _inputs, output, *, scale=1.0):
        nonlocal previous_layer, pending_loop
        group, repeat, layer, depth = next(positions)
        if measure_layers:
            if scale != 1.0:
                output = scale * output
            if layer > 1:
                position = dict(kind="adjacent_layers", group=group, loop=repeat, from_layer=layer - 1, to_layer=layer)
                comparisons.append((position, compare(previous_layer, output)))
            previous_layer = output
        if measure_loops and layer == depth:
            if block:
                pending_loop = (group, repeat)
            else:
                record_loop(group, repeat, output)

    with ExitStack() as hooks:
        for group_number, group in enumerate(model.layers, 1):
            group_layers = group if block else group.layers
            if measure_even_ffn:
                for index in range(1, len(group_layers), 2):
                    layer = group_layers[index]
                    hook = partial(record_even_ffn, scale=getattr(layer, "residual_scale", 1.0))
                    hooks.enter_context(layer.dropout2.register_forward_hook(hook))
            if not (measure_layers or measure_loops):
                continue
            if measure_loops:
                entry = group_layers[0].norm1 if block else group_layers[0]
                hook = partial(capture_boundary, group=group_number)
                hooks.enter_context(entry.register_forward_pre_hook(hook))
            capture_layers = group_layers if measure_layers else (group_layers[-1],)
            for layer in capture_layers:
                if block:
                    hook = partial(record_layer, scale=layer.residual_scale)
                    hooks.enter_context(layer.dropout2.register_forward_hook(hook))
                else:
                    hooks.enter_context(layer.register_forward_hook(record_layer))
        if block and measure_loops:
            hooks.enter_context(model.final_norm.register_forward_pre_hook(capture_boundary))
        model(**batch, use_cache=False)

    visible = mask.cpu()
    rows = [dict(valid_length=int(m.sum()), comparisons=[]) for m in visible]
    cosine_fields = (("tokenwise_cosine", "whole_cosine"),)
    fields = cosine_fields if cosine_only else (("tokenwise", "whole"),) + cosine_fields
    for records, record_fields in ((comparisons, fields), (loop_input_comparisons, cosine_fields)):
        if not records:
            continue
        locations, measurements = zip(*records)
        for position, values in zip(locations, torch.stack(measurements).cpu()):
            for row, m, sample in zip(rows, visible, values):
                comparison = dict(position)
                for (tokenwise_key, whole_key), metric in zip(record_fields, sample):
                    comparison[tokenwise_key] = metric[:-1][m].tolist()
                    comparison[whole_key] = metric[-1].item()
                row["comparisons"].append(comparison)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config_dir", type=Path, help="Training configuration directory containing train.yaml")
    parser.add_argument("run_dir", type=Path, help="LLaMA-Factory run directory containing checkpoints or the final model")
    parser.add_argument("--train-yaml", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--compile", action="store_true", help="Compile layer computations outside the capture hooks")
    parser.add_argument("--no-packing", action="store_true")
    parser.add_argument("--layers", action="store_true", help="Compare adjacent layers")
    parser.add_argument("--even-ffn", action="store_true", help="Compare FFN outputs of successive even layers within each loop")
    parser.add_argument("--loops", action="store_true",
                        help="Compare loop outputs with the previous and first loops, and measure first-loop input/output cosine")
    parser.add_argument("--cosine-only", action="store_true", help="Measure only cosine similarities")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not (args.layers or args.loops or args.even_ffn):
        parser.error("Enable at least one of --layers, --loops and --even-ffn")
    try:
        checkpoint, step = evaluation_checkpoint(args.run_dir)
        config = RecurConfig.from_pretrained(checkpoint)
        validate_evaluation_config(config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    settings = OmegaConf.to_container(OmegaConf.load(args.train_yaml or args.config_dir / "train.yaml"), resolve=True)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=settings.get("use_fast_tokenizer", True))
    datasets = validation_data(settings, checkpoint, tokenizer, not args.no_packing)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RecurForCausalLM.from_pretrained(checkpoint, config=config, dtype="auto").to(device).eval()
    if args.compile:
        compile_layers(model, measure_even_ffn=args.even_ffn)

    output_dir = args.output_dir or args.run_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if args.layers != args.loops:
        suffix = "-layers" if args.layers else "-loops"
    if args.even_ffn:
        suffix += "-layers-loops-even-ffn" if args.layers and args.loops else "-even-ffn"
    if args.cosine_only:
        suffix += "-cosine"
    destination = output_dir / f"output_differences-{step}{suffix}.jsonl"
    collate = DataCollatorWithPadding(tokenizer)
    count = 0
    print(f"Evaluating {checkpoint} on {device}", flush=True)
    with TemporaryDirectory(dir=output_dir) as temp:
        partial = Path(temp) / destination.name
        with partial.open("w", encoding="utf-8") as stream:
            for name, dataset in datasets.items():
                loader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collate)
                for batch in tqdm(loader, desc=f"Evaluating {name}", unit="batch", miniters=1):
                    inputs = {key: batch[key].to(device) for key in ("input_ids", "attention_mask")}
                    for row in collect_batch(model, inputs, measure_layers=args.layers, measure_loops=args.loops,
                                             measure_even_ffn=args.even_ffn, cosine_only=args.cosine_only):
                        stream.write(json.dumps(dict(sample_id=count, dataset=name, **row), separators=(",", ":")) + "\n")
                        count += 1
        partial.replace(destination)
    print(f"Wrote {count} samples to {destination}")


if __name__ == "__main__":
    main()
