from .modeling_recur import RecurForCausalLM


class RecurEarlyExitForCausalLM(RecurForCausalLM):
    """Read out an rx or neo_fsrx checkpoint after a chosen number of full loops."""

    def __init__(self, config):
        if len(config.recur_pattern) != 1 or config.variant not in (
            "plain", "scaled_plain", "scaled_block_attnres",
        ):
            raise ValueError("Early exit requires a single-group rx or neo_fsrx model")
        super().__init__(config)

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
        *,
        exit_after_loop=None,
    ):
        pattern = self.config.recur_pattern
        if exit_after_loop is not None:
            depth, repeats = pattern[0]
            if type(exit_after_loop) is not int or not 1 <= exit_after_loop <= repeats:
                raise ValueError(f"exit_after_loop must be an integer from 1 to {repeats}")
            pattern = [(depth, exit_after_loop)]

        return self._forward_with_pattern(
            pattern, input_ids, attention_mask, position_ids,
            labels, inputs_embeds, use_cache, return_dict,
        )
