"""Evaluate a fixed loop count with LLaMA-Factory's pretraining validation pipeline."""

import argparse
import math
from pathlib import Path

import torch
from llamafactory.hparams import FinetuningArguments, TrainingArguments
from llamafactory.train.pt.trainer import CustomTrainer
from omegaconf import OmegaConf
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

from .configuration_recur import RecurConfig
from .evaluate_outputs import validation_data
from .modeling_recur_early_exit import RecurEarlyExitForCausalLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_yaml", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--exit-after-loop", type=int,
        help="Use 0 to skip the Transformer layers. Defaults to the checkpoint's full loop count.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, help="Evaluate the first N validation examples per dataset")
    args = parser.parse_args()
    config = RecurConfig.from_pretrained(args.checkpoint)
    repeats = config.recur_pattern[0][1]
    loops = repeats if args.exit_after_loop is None else args.exit_after_loop
    if not 0 <= loops <= repeats:
        parser.error(f"--exit-after-loop must be between 0 and {repeats}")
    if args.batch_size < 1 or (args.max_samples is not None and args.max_samples < 1):
        parser.error("batch size and sample limit must be positive")

    settings = OmegaConf.to_container(OmegaConf.load(args.train_yaml), resolve=True)
    config.validate_cutoff(settings["cutoff_len"])
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=settings.get("use_fast_tokenizer", True))
    datasets = validation_data(settings, args.checkpoint, tokenizer, settings.get("packing") is not False)
    if args.max_samples is not None:
        datasets = {name: data.select(range(min(len(data), args.max_samples))) for name, data in datasets.items()}

    use_bf16 = bool(settings.get("bf16") and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool(settings.get("fp16") and torch.cuda.is_available() and not use_bf16)
    use_fa2 = loops > 0 and settings.get("flash_attn") == "fa2" and (use_bf16 or use_fp16)
    dtype = torch.float32
    if use_bf16:
        dtype = torch.bfloat16
    elif use_fp16:
        dtype = torch.float16
    model = RecurEarlyExitForCausalLM.from_pretrained(
        args.checkpoint, config=config, dtype=dtype, attn_implementation="flash_attention_2" if use_fa2 else "eager",
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    def collate(features):
        batch = collator(features)
        batch["exit_after_loop"] = loops
        return batch

    trainer = CustomTrainer(
        model=model,
        tokenizer=tokenizer,
        processor=None,
        finetuning_args=FinetuningArguments(finetuning_type="full"),
        args=TrainingArguments(
            output_dir=str(args.output_dir), per_device_eval_batch_size=args.batch_size,
            bf16=use_bf16, fp16=use_fp16, prediction_loss_only=True, report_to="none",
        ),
        data_collator=collate,
    )
    metrics = {"exit_after_loop": loops}
    for name, data in datasets.items():
        prefix = "eval" if len(datasets) == 1 else f"eval_{name}"
        result = trainer.evaluate(eval_dataset=data, metric_key_prefix=prefix)
        loss = result[f"{prefix}_loss"]
        metrics.update(result)
        try:
            metrics[f"{prefix}_perplexity"] = math.exp(loss)
        except OverflowError:
            metrics[f"{prefix}_perplexity"] = math.inf
        metrics[f"{prefix}_samples"] = len(data)
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("eval", metrics)


if __name__ == "__main__":
    main()
