"""Optional PyTorch backend for Phase 4."""

import json
from math import isfinite
import os
import random
import re


BRACKET_TOKEN = re.compile(r"^\[[^ ]*\]$")


def rank_scores(candidates, scores):
    pairs = list(zip(candidates, scores, strict=True))
    if any(not isfinite(score) for _, score in pairs):
        raise ValueError("model produced a nonfinite candidate score")
    return sorted(pairs, key=lambda item: (-item[1], item[0].position))


def encode_pair(tokenizer, vocab, question, candidate, max_length):
    def tokenize(text):
        tokens = []
        for part in text.split(" "):
            if BRACKET_TOKEN.fullmatch(part):
                tokens.append(part if part in vocab else tokenizer.unk_token)
            else:
                tokens.extend(tokenizer.tokenize(part))
        return tokens

    tokens = [tokenizer.cls_token, *tokenize(question), tokenizer.sep_token, *tokenize(candidate)]
    return tokenizer.convert_tokens_to_ids([*tokens[:max_length - 1], tokenizer.sep_token])


def require_backend(device):
    # Set before the first CUDA operation for deterministic CUDA matmuls.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import numpy as np
        import torch
        from transformers import BertConfig, BertModel, BertTokenizer
    except ImportError as error:
        raise RuntimeError(f"BERT dependencies unavailable ({error}). See environments/phase4-model.txt") from error
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but torch.cuda.is_available() is false")
    torch.use_deterministic_algorithms(True)
    return np, torch, BertConfig, BertModel, BertTokenizer


def make_classifier(torch, encoder, dropout):
    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bert = encoder
            hidden = encoder.config.hidden_size
            self.projection = torch.nn.Linear(hidden, hidden)
            self.dropout = torch.nn.Dropout(dropout)
            self.classifier = torch.nn.Linear(hidden, 2)

        def forward(self, **inputs):
            first = self.bert(**inputs).last_hidden_state[:, 0, :]
            return self.classifier(self.dropout(self.projection(first)))

    return Classifier()


class BertRanker:
    def __init__(self, torch, model, tokenizer, config, device):
        self.torch = torch
        self.device = device
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.vocab = tokenizer.get_vocab()
        self.config = config

    @classmethod
    def pretrained(cls, config, device, weights=None, offline=False):
        np, torch, _, BertModel, BertTokenizer = require_backend(device)
        seed = config["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        source = str(weights) if weights is not None else config["model"]
        if weights is not None and not (weights / "model.safetensors").is_file():
            raise ValueError(f"{weights}: expected local model.safetensors")
        options = {"local_files_only": offline or weights is not None}
        if weights is None:
            options["revision"] = config["revision"]
        tokenizer = BertTokenizer.from_pretrained(source, **options)
        encoder = BertModel.from_pretrained(source, add_pooling_layer=False,
                                            use_safetensors=True, **options)
        model = make_classifier(torch, encoder, config["dropout"])
        return cls(torch, model, tokenizer, config, device)

    @classmethod
    def from_checkpoint(cls, checkpoint, device):
        _, torch, BertConfig, BertModel, BertTokenizer = require_backend(device)
        from safetensors.torch import load_model

        config = json.loads((checkpoint / "retriever.json").read_bytes())
        encoder_config = BertConfig.from_pretrained(checkpoint, local_files_only=True)
        encoder = BertModel(encoder_config, add_pooling_layer=False)
        model = make_classifier(torch, encoder, config["dropout"])
        load_model(model, str(checkpoint / "model.safetensors"))
        tokenizer = BertTokenizer.from_pretrained(checkpoint, local_files_only=True)
        return cls(torch, model, tokenizer, config, device)

    def save(self, checkpoint):
        from safetensors.torch import save_model

        checkpoint.mkdir()
        save_model(self.model, str(checkpoint / "model.safetensors"))
        self.model.bert.config.save_pretrained(checkpoint)
        self.tokenizer.save_pretrained(checkpoint)
        (checkpoint / "retriever.json").write_text(
            json.dumps(self.config, indent=2) + "\n", encoding="utf-8"
        )

    def runtime(self):
        info = {"device": self.device, "torch": self.torch.__version__, "cuda": self.torch.version.cuda}
        if self.device == "cuda":
            properties = self.torch.cuda.get_device_properties(0)
            info.update(gpu=properties.name, vram_bytes=properties.total_memory)
        return info

    def batch(self, questions, candidates):
        ids = [
            encode_pair(self.tokenizer, self.vocab, question, candidate.text, self.config["max_length"])
            for question, candidate in zip(questions, candidates, strict=True)
        ]
        width = max(map(len, ids))
        masks = [[1] * len(row) + [0] * (width - len(row)) for row in ids]
        padded = [row + [self.tokenizer.pad_token_id] * (width - len(row)) for row in ids]
        input_ids = self.torch.tensor(padded, device=self.device)
        return {
            "input_ids": input_ids, "token_type_ids": self.torch.zeros_like(input_ids),
            "attention_mask": self.torch.tensor(masks, device=self.device),
        }

    def train_epoch(self, pairs, optimizer):
        self.model.train()
        size = self.config["batch_size"]
        loss_total = 0.0
        for start in range(0, len(pairs), size):
            rows = pairs[start:start + size]
            inputs = self.batch([row.question for row in rows], [row.candidate for row in rows])
            labels = self.torch.tensor([row.label for row in rows], device=self.device)
            optimizer.zero_grad(set_to_none=True)
            loss = self.torch.nn.functional.cross_entropy(self.model(**inputs), labels, reduction="sum")
            loss.backward()
            optimizer.step()
            loss_total += loss.detach().item()
        return loss_total / len(pairs)

    def rank(self, question, candidates):
        self.model.eval()
        size = self.config["eval_batch_size"]
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(candidates), size):
                rows = candidates[start:start + size]
                inputs = self.batch([question] * len(rows), rows)
                scores.extend(self.model(**inputs)[:, 1].tolist())
        return rank_scores(candidates, scores)
