"""Scaled recurrent transformer with a construction-time loop multiplier."""

from copy import copy

from .configuration_recur import RecurConfig, validate_loop_multiplier
from .modeling_recur import RecurForCausalLM


class RecurrentTransformerScaledRepeat(RecurForCausalLM):
    config_class = RecurConfig

    def __init__(self, config, loop_multiplier=None):
        if config.variant != "scaled_plain":
            raise ValueError("RecurrentTransformerScaledRepeat requires variant='scaled_plain'")
        if loop_multiplier is None:
            loop_multiplier = getattr(config, "loop_multiplier", 1)
        validate_loop_multiplier(loop_multiplier)
        config = copy(config)
        config.loop_multiplier = loop_multiplier
        super().__init__(config)
        # Layers use the original repeat counts for residual scaling.
        self._execution_pattern = tuple(
            (count, repeats * loop_multiplier if repeats > 1 else 1)
            for count, repeats in config.recur_pattern
        )

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        labels=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        return_dict=None,
    ):
        return self._forward_with_pattern(
            self._execution_pattern, input_ids, attention_mask, position_ids,
            labels, inputs_embeds, use_cache, return_dict,
        )
