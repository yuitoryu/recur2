"""Run the lm-eval CLI with a likelihood backend for recurrent checkpoints."""

import torch
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.huggingface import HFLM

from .configuration_recur import RecurConfig
from .modeling_recur_early_exit import RecurEarlyExitForCausalLM


@register_model("recur-early-exit")
class RecurEarlyExitLM(HFLM):
    AUTO_MODEL_CLASS = RecurEarlyExitForCausalLM

    def __init__(self, pretrained, exit_after_loop=None, backend="causal", **kwargs):
        if backend != "causal":
            raise ValueError("recur-early-exit requires backend=causal")
        super().__init__(pretrained=pretrained, backend=backend, **kwargs)
        repeats = self.config.recur_pattern[0][1]
        if exit_after_loop is None:
            exit_after_loop = repeats
        if type(exit_after_loop) is not int or not 0 <= exit_after_loop <= repeats:
            raise ValueError(f"exit_after_loop must be an integer from 0 to {repeats}")
        self.exit_after_loop = exit_after_loop

    def _get_config(self, pretrained, **kwargs):
        self._config = RecurConfig.from_pretrained(pretrained, **kwargs)

    @torch.no_grad()
    def _model_call(self, inps, attn_mask=None, labels=None):
        with torch.autocast(
            device_type=self.device.type, dtype=self.mixed_precision_dtype,
            enabled=self.mixed_precision_dtype is not None,
        ):
            return self.model(inps, attention_mask=attn_mask, exit_after_loop=self.exit_after_loop).logits

    def generate_until(self, requests, **kwargs):
        raise NotImplementedError("recur-early-exit supports likelihood scoring; generation requires cache-free decoding.")


if __name__ == "__main__":
    cli_evaluate()
