"""Repeat a trained Neo-FSR cycle without resetting its block history."""
from copy import copy

import torch

from .configuration_recur import validate_loop_multiplier
from .modeling_recur import RecurForCausalLM


class RecurrentTransformerScaledBlockAttnResRepeat(RecurForCausalLM):
    def __init__(self, config, loop_multiplier=None):
        if config.variant != "scaled_block_attnres" or len(config.recur_pattern) != 1:
            raise ValueError("Expected a single-group Neo-FSR checkpoint")
        config = copy(config)
        if loop_multiplier is None:
            loop_multiplier = getattr(config, "loop_multiplier", 1)
        validate_loop_multiplier(loop_multiplier)
        config.loop_multiplier = loop_multiplier
        super().__init__(config)

    def _pattern(self, multiplier):
        depth, repeats = self.config.recur_pattern[0]
        return [(depth, repeats * multiplier)]

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, labels=None,
        inputs_embeds=None, use_cache=None, cache_position=None, return_dict=None,
    ):
        return self._forward_with_pattern(
            self._pattern(self.config.loop_multiplier), input_ids, attention_mask,
            position_ids, labels, inputs_embeds, use_cache, return_dict,
        )

    @torch.inference_mode()
    def score_exits(self, input_ids, multipliers, consume, *, positions=None, attention_mask=None):
        """Stream (multiplier, logits) to consume. Positions optionally select scoring tokens."""
        if self.training:
            raise ValueError("Call eval() before scoring exits")
        multipliers = tuple(multipliers)
        if not multipliers:
            raise ValueError("Specify at least one multiplier")
        for value in multipliers:
            validate_loop_multiplier(value)
        targets = set(multipliers)

        def readout(multiplier, history):
            if multiplier in targets:
                hidden = self.output_attn_res(history.sources())
                if positions is not None:
                    hidden = hidden[positions]
                consume(multiplier, self.lm_head(self.final_norm(hidden)))

        self._forward_with_pattern(
            self._pattern(max(targets)), input_ids, attention_mask, None,
            None, None, False, True, depth_readout=readout,
        )
