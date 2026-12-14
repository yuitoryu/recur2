import unittest
from types import SimpleNamespace

import torch

from recur_model.configuration_recur import RecurConfig
from recur_model.modeling_recur import RecurForCausalLM
from recur_model.modeling_neo_repeat import RecurrentTransformerScaledBlockAttnResRepeat as Repeat


class RepeatTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = RecurConfig(
            variant="scaled_block_attnres", recur_pattern=[[2, 2]], block_size=4,
            hidden_size=8, intermediate_size=16, num_attention_heads=2,
            vocab_size=16, max_position_embeddings=8,
        )

    @torch.no_grad()
    def test_shared_exits(self):
        tokens = torch.tensor([[1, 2, 3], [0, 1, 5]])
        mask = tokens.ne(0)
        base = RecurForCausalLM(self.config).eval()
        for name, param in base.named_parameters():
            if name.endswith("query"):
                param.normal_()
        model = Repeat(self.config).eval()
        model.load_state_dict(base.state_dict(), strict=True)
        calls, outputs = [], {}
        model.layers[0][0].register_forward_pre_hook(
            lambda module, args: calls.append((args[2], len(args[0].completed))))
        model.score_exits(tokens, range(1, 7), outputs.__setitem__, attention_mask=mask)
        self.assertEqual(calls, [(i % 2, i + 1) for i in range(12)])
        self.assertEqual(list(outputs), list(range(1, 7)))
        for m in outputs:
            single = base if m == 1 else Repeat(self.config, m).eval()
            single.load_state_dict(base.state_dict())
            self.assertEqual(single.layers[0][0].residual_scale, base.layers[0][0].residual_scale)
            torch.testing.assert_close(outputs[m], single(tokens, attention_mask=mask).logits,
                                       rtol=0, atol=0)
        for invalid in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                model.score_exits(tokens, [invalid], outputs.__setitem__)

    @torch.no_grad()
    def test_likelihood(self):
        from recur_model.lm_eval_repeat import RepeatLM
        lm = SimpleNamespace(model=Repeat(self.config).eval(), device="cpu", batch_size=2,
                             multipliers=[1, 3], softmax_dtype=None, max_length=8)
        requests = [(None, [1, 2], [3, 4]), (None, [1, 2, 3], [5]),
                    (None, [1], [2]), (None, [2] * 10, [4, 3])]
        calls = []
        lm.model.token_embedding.register_forward_hook(lambda *args: calls.append(1))
        scores = RepeatLM._loglikelihood_tokens(lm, requests, disable_tqdm=True)
        self.assertEqual(len(calls), 2)
        for m in lm.multipliers:
            single = Repeat(self.config, m).eval()
            single.load_state_dict(lm.model.state_dict())
            for (_, ctx, cont), result in zip(requests, scores):
                ids = torch.tensor([(ctx + cont)[-9:-1]])
                probs = single(ids).logits[0, -len(cont):].log_softmax(-1)
                self.assertAlmostEqual(result[m][0], probs[range(len(cont)), cont].sum().item(), places=5)
                self.assertEqual(result[m][1], probs.argmax(-1).tolist() == cont)
