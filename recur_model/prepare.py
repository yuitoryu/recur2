import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import AutoTokenizer

from .configuration_recur import RecurConfig, SCALED_BLOCK_ATTNRES_LIGER, SCALED_REPEAT


REZERO_PARENTS = {
    "RecurrentTransformerReZero": "RecurrentTransformer",
    "RecurrentTransformerScaledReZero": "RecurrentTransformerScaled",
    "RecurrentTransformerScaledBlockAttnResReZero": "RecurrentTransformerScaledBlockAttnRes",
}


def prepare_model(source, destination, *, tokenizer_source, cutoff_len=None):
    source = Path(source)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Model directory already exists: {destination}")

    model_spec = json.loads(source.read_text(encoding="utf-8-sig"))
    model_name = model_spec.get("use_model")
    config = RecurConfig.from_legacy({**model_spec, "use_model": REZERO_PARENTS.get(model_name, model_name)})
    if cutoff_len is not None:
        config.validate_cutoff(cutoff_len)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if len(tokenizer) != config.vocab_size or tokenizer.eos_token_id is None:
        raise ValueError(
            f"Expected a tokenizer with {config.vocab_size} tokens and an EOS token; got {len(tokenizer)} tokens"
        )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.model_max_length = config.max_position_embeddings
    config.pad_token_id = tokenizer.pad_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.bos_token_id = tokenizer.bos_token_id
    model_class = "RecurForCausalLM"
    model_module = "modeling_recur"
    if model_name in REZERO_PARENTS:
        model_class = model_name
        model_module = "modeling_rezero"
    elif model_name == SCALED_REPEAT:
        model_class = model_name
        model_module = "modeling_scaled_repeat"
    elif model_name == SCALED_BLOCK_ATTNRES_LIGER:
        model_class = SCALED_BLOCK_ATTNRES_LIGER
    elif config.variant == "vanilla":
        model_class = "vanilla"
    config.architectures = [model_class]
    config.auto_map = {
        "AutoConfig": "configuration_recur.RecurConfig",
        "AutoModelForCausalLM": f"{model_module}.{model_class}",
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        bundle = Path(directory) / "model"
        config.save_pretrained(bundle)
        tokenizer.save_pretrained(bundle)
        for filename in ("configuration_recur.py", "modeling_recur.py"):
            shutil.copyfile(Path(__file__).with_name(filename), bundle / filename)
        if model_module != "modeling_recur":
            filename = f"{model_module}.py"
            shutil.copyfile(Path(__file__).with_name(filename), bundle / filename)
        bundle.rename(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description="Prepare a local Hugging Face directory from model.json.")
    parser.add_argument("model_json", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--tokenizer", default="openai-community/gpt2", help="GPT-2 Hub ID or local tokenizer directory")
    parser.add_argument("--cutoff-len", type=int)
    args = parser.parse_args()
    print(prepare_model(args.model_json, args.output_dir, tokenizer_source=args.tokenizer, cutoff_len=args.cutoff_len))


if __name__ == "__main__":
    main()
