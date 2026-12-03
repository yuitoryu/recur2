"""Recurrent causal language models with zero-initialized residual gates."""

import torch
from torch import nn
from transformers import PreTrainedModel

from .configuration_recur import RecurConfig
from .modeling_recur import (
    AttentionResidual, RecurForCausalLM, ScaledDepthResidualLayer,
    ScaledEncoderLayer, make_encoder, temporal_attention,
)


class ReZeroEncoderLayer(ScaledEncoderLayer):
    def __init__(self, config):
        super().__init__(config, repeats=1, group_depth=1)
        self.residual_scale = nn.Parameter(torch.zeros(()))


class ReZeroScaledEncoderLayer(ScaledEncoderLayer):
    def __init__(self, config, repeats, group_depth):
        super().__init__(config, repeats, group_depth)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False, *, flash_attention=None):
        scale = self.alpha * self.residual_scale
        normalized = self.norm1(src)
        if flash_attention is None:
            branch = self._sa_block(normalized, src_mask, src_key_padding_mask, is_causal=is_causal)
        else:
            branch = self.dropout1(flash_attention(self.self_attn, normalized))
        x = src + scale * branch
        return x + scale * self._ff_block(self.norm2(x))


class ReZeroBlockLayer(ScaledDepthResidualLayer):
    def __init__(self, config, repeats, group_depth):
        super().__init__(config, repeats, group_depth)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, history, mask, repeat_index, flash_attention):
        scale = self.alpha * self.residual_scale
        x = self.norm1(self.attn_res[repeat_index](history.sources()))
        attention = temporal_attention(self.self_attn, x, mask, flash_attention)
        history.append(scale * self.dropout1(attention))
        x = self.norm2(self.ffn_res[repeat_index](history.sources()))
        history.append(scale * self._ff_block(x))


class _ReZeroForCausalLM(RecurForCausalLM):
    config_class = RecurConfig

    def __init__(self, config):
        if config.variant != self.parent_variant:
            raise ValueError(f"{type(self).__name__} requires variant={self.parent_variant!r}")
        PreTrainedModel.__init__(self, config)
        self.layers = nn.ModuleList(self.make_group(config, count, repeats)
                                    for count, repeats in config.recur_pattern)
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        if self.parent_variant == "scaled_block_attnres":
            self.output_attn_res = AttentionResidual(config.hidden_size)
        self.final_norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ReZeroEncoderLayer):
            nn.init.zeros_(module.residual_scale)
        elif isinstance(module, (ReZeroScaledEncoderLayer, ReZeroBlockLayer)):
            nn.init.zeros_(module.alpha)


class RecurrentTransformerReZero(_ReZeroForCausalLM):
    parent_variant = "plain"

    @staticmethod
    def make_group(config, count, repeats):
        return make_encoder(ReZeroEncoderLayer(config), count)


class RecurrentTransformerScaledReZero(_ReZeroForCausalLM):
    parent_variant = "scaled_plain"

    @staticmethod
    def make_group(config, count, repeats):
        return make_encoder(ReZeroScaledEncoderLayer(config, repeats, count), count)


class RecurrentTransformerScaledBlockAttnResReZero(_ReZeroForCausalLM):
    parent_variant = "scaled_block_attnres"

    @staticmethod
    def make_group(config, count, repeats):
        return nn.ModuleList(ReZeroBlockLayer(config, repeats, count) for _ in range(count))
