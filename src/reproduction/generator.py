"""FinQANet equations 3–6, with a dynamic input vocabulary and greedy decoding."""
import torch
from torch import nn
from .generator_inputs import SPECIAL, OPS, CONST, render

N = len(SPECIAL)
TABLE = SPECIAL.index("table_sum")
END_OP = SPECIAL.index(CONST[0])


def batch(rows, device, training):
    def pad(seqs, fill=0):
        size = max(map(len, seqs))
        return torch.tensor([s + [fill] * (size-len(s)) for s in seqs], device=device, dtype=torch.long)
    ids = pad([r["ids"] for r in rows])
    pos = pad([[p for _, p, _ in r["values"]] for r in rows])
    kind = pad([[1 if k == "number" else 2 for _, _, k in r["values"]] for r in rows])
    targets = pad([r["target"] for r in rows], -100) if training else None
    return ids, pos, kind, targets


class Generator(nn.Module):
    def __init__(self, encoder, cfg):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.steps = cfg["steps"]
        self.symbols = nn.Embedding(N+self.steps, h)
        self.decoder = nn.LSTMCell(h, h)
        self.queries = nn.ModuleList(nn.Linear(h, h) for _ in range(3))
        self.context = nn.Sequential(nn.Linear(3*h, h), nn.Dropout(cfg["dropout"]), nn.LayerNorm(h))
        self.update = nn.Linear(3*h, h)
        self.options = nn.Linear(2*h, h)

    def legal(self, t, op, kind):
        step, slot = divmod(t, 4)
        b = kind.size(0)
        valid = kind.new_zeros((b, N+self.steps+kind.size(1)), dtype=torch.bool)
        if slot == 0:
            valid[:, 0] = step > 0
            if step < self.steps:
                valid[:, 4:TABLE] = True
                valid[:, TABLE:END_OP] = (kind == 2).any(1, keepdim=True)
        elif slot == 3:
            valid[:, 2] = True
        else:
            table = (op >= TABLE) & (op < END_OP)
            valid[:, END_OP:N+step] = ~table[:, None]
            valid[:, 3] = table & (slot == 2)
            valid[:, N+self.steps:] = torch.where(table[:, None], (kind == 2) & (slot == 1), kind == 1)
        return valid

    def forward(self, ids, pos, kind, targets=None):
        mask = ids.ne(0)
        enc = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        b = ids.size(0)
        ix = torch.arange(b, device=ids.device)
        source = enc[ix[:, None], pos]
        vocab = torch.cat([self.symbols.weight.expand(b, -1, -1), source], dim=1)
        h = vocab[:, 1]
        cell = torch.zeros_like(h)
        history = [h]
        result = []
        op = None
        for t in range(targets.size(1) if targets is not None else self.steps*4+1):
            def attend(keys, layer, padding=None):
                weights = (keys @ self.queries[layer](h).unsqueeze(-1)).squeeze(-1)
                if padding is not None:
                    weights = weights.masked_fill(~padding, -1e9)
                return weights.softmax(-1).unsqueeze(1) @ keys

            joint = torch.cat([attend(enc, 0, mask), attend(torch.stack(history, 1), 1),
                               h[:, None]], dim=2)
            options = self.options(torch.cat([vocab, vocab * attend(enc, 2, mask)], dim=2))
            logits = (options @ self.context(joint).transpose(1, 2)).squeeze(-1)
            valid = self.legal(t, op, kind)
            logits = logits.masked_fill(~valid, -1e9)
            token = targets[:, t].clamp_min(0) if targets is not None else logits.argmax(1)
            if t % 4 == 0:
                op = token
            if t % 4 == 3:
                slot = N + t//4
                vocab = torch.cat([vocab[:, :slot], self.update(joint), vocab[:, slot+1:]], dim=1)
            selected = options[ix, token]
            h, cell = self.decoder(selected, (h, cell))
            history.append(selected)
            result.append(logits if targets is not None else token)
        out = torch.stack(result, dim=1)
        if targets is None:
            return out
        loss = nn.functional.cross_entropy(out.flatten(0, 1), targets.flatten())
        if not torch.isfinite(loss) or loss.detach().item() > 1e6:
            raise ValueError("invalid training target or nonfinite loss")
        return loss

    @torch.no_grad()
    def predict(self, rows, device):
        self.eval()
        outputs = self(*batch(rows, device, False)).tolist()
        for row, seq in zip(rows, outputs, strict=True):
            names = SPECIAL + [f"#{i}" for i in range(self.steps)] + [x[0] for x in row["values"]]
            yield dict(id=row["id"], program=render([names[j] for j in seq[:seq.index(0)+1]]))
