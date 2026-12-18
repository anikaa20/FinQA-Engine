# Tests for generator input isolation, program alignment and memory gradients.
import json
from pathlib import Path
import unittest

from src.reproduction.generator_inputs import convert, parse, render, SPECIAL


class Inputs(unittest.TestCase):
    def test_inference(self):
        cfg = dict(facts=3, word_budget=290)
        record = dict(id="X", pre_text=["unseen 99", "sales 125"], table=[["", "2010"], ["sales", "100"]],
                      post_text=["extra"], qa=dict(question="change from 100?"))
        for split in ["dev", "test"]:
            record["qa"] = dict(question="change from 100?")
            ranked = ["table_1", "text_1"]
            a = convert(record, split, ranked, cfg)
            record["qa"].update(answer="secret", program="secret", gold_inds={"text_0": "secret"})
            self.assertEqual(a, convert(record, split, ranked, cfg))
            self.assertEqual([k for k, _ in a["facts"]], ["text_1", "table_1"])
            self.assertNotIn("99", a["text"])
            self.assertNotIn("program", a)
        self.assertIn("secret", convert(record, "train", ranked, cfg)["text"])

    def test_roundtrip(self):
        p = "subtract(125, 100), divide(#0, 100)"
        self.assertEqual(render(parse(p)), p)
        for split in ["train", "dev"]:
            for x in json.loads(Path("data/official", split+".json").read_bytes()):
                tokens = parse(x["qa"]["program"])
                self.assertEqual(parse(render(tokens)), tokens)

    def test_decoder(self):
        import torch
        from torch import nn
        from types import SimpleNamespace
        from src.reproduction.generator import Generator, batch

        class Encoder(nn.Module):
            config = SimpleNamespace(hidden_size=12)
            embed = nn.Embedding(10, 12)
            def forward(self, input_ids, attention_mask):
                return SimpleNamespace(last_hidden_state=self.embed(input_ids))

        torch.manual_seed(42)
        model = Generator(Encoder(), dict(steps=3, dropout=0.0))
        n = len(SPECIAL)
        src = n + 3
        row = dict(id="X", ids=[1, 2, 3, 4], values=[("125", 1, "number"), ("100", 2, "number"),
                                                   ("sales", 3, "row")],
                   target=[SPECIAL.index("subtract"), src, src+1, 2,
                           SPECIAL.index("divide"), n, src+1, 2, 0])
        args = batch([row], "cpu", True)
        kind = args[2]
        op = torch.tensor([SPECIAL.index("divide")])
        self.assertFalse(model.legal(1, op, kind)[0, n])
        self.assertTrue(model.legal(5, op, kind)[0, n])
        self.assertFalse(model.legal(5, op, kind)[0, n+1])
        table = torch.tensor([SPECIAL.index("table_sum")])
        self.assertEqual(model.legal(1, table, kind)[0].nonzero().flatten().tolist(), [src+2])
        self.assertEqual(model.legal(2, table, kind)[0].nonzero().flatten().tolist(), [3])
        model(*args).backward()
        self.assertGreater(model.update.weight.grad.abs().sum().item(), 0)
        parse(next(model.predict([row], "cpu"))["program"])
