"""FinQA sequential DSL and evidence-only generator inputs."""
import re
from decimal import Decimal
from .retrieval import prepare_candidates

OPS = "add subtract multiply divide exp greater table_sum table_average table_min table_max".split()
CONST = ["const_" + str(x) for x in [*range(1, 11), 100, 1000, 10000, 100000, 1000000, 1000000000, "m1"]]
SPECIAL = ["EOF", "GO", ")", "none", *OPS, *CONST]
NUMBER = re.compile(r"(?<!\w)[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)%?(?!\w)")
STEP = re.compile(r"(\w+)\((.*?),\s*([^()]*)\)(?:,\s*|$)")


def parse(program):
    tokens, start = [], 0
    for match in STEP.finditer(program.strip()):
        op, a, b = match.groups()
        if match.start() != start or op not in OPS:
            raise ValueError("invalid operation")
        tokens.extend([op, a.strip(), b.strip(), ")"])
        start = match.end()
    if not tokens or start != len(program.strip()):
        raise ValueError("invalid program")
    return tokens + ["EOF"]


def render(tokens):
    if tokens[-1:] != ["EOF"] or len(tokens) % 4 != 1:
        raise ValueError("unfinished program")
    return ", ".join(f"{op}({a}, {b})" for op, a, b, _ in zip(*[iter(tokens[:-1])] * 4, strict=True))


def page(record, split):
    return prepare_candidates(record["id"], split, record["pre_text"], record["table"], record["post_text"])


def convert(record, split, ranked, cfg):
    candidates = page(record, split)
    by_id = {c.candidate_id: c for c in candidates}
    qa = record["qa"]
    chosen = {}
    if split == "train":
        chosen.update(qa["gold_inds"])
        if chosen.keys() - by_id.keys():
            raise ValueError("unmapped training fact")
    size = sum(len(t.split()) for t in chosen.values())
    for key in ranked:
        if len(chosen) >= cfg["facts"]:
            break
        if key in chosen:
            continue
        text = by_id[key].text
        if size + len(text.split()) < cfg["word_budget"]:
            chosen[key] = text
            size += len(text.split())
    facts = [(c.candidate_id, chosen[c.candidate_id]) for c in candidates if c.candidate_id in chosen]
    text = qa["question"] + " [SEP] " + " ".join(t for _, t in facts)
    values = [(m.group(), m.start(), "number") for m in NUMBER.finditer(text)]
    for row in record["table"]:
        label = row[0].strip()
        if label:
            match = re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text, re.I)
            if match:
                values.append((label, match.start(), "row"))
    example = dict(id=record["id"], question=qa["question"], facts=facts, text=text, values=values)
    if split == "train":
        example["program"] = qa["program"]
    return example


def numeric(x):
    return Decimal(x.rstrip("%").replace(",", "")) / (100 if x.endswith("%") else 1)


def encode(example, tokenizer, cfg):
    enc = tokenizer(example["text"], truncation=True, max_length=cfg["max_length"],
                    return_offsets_mapping=True)
    ends = {end for _, end in enc["offset_mapping"]}
    values = []
    for value, start, kind in example["values"]:
        pos = enc.char_to_token(start)
        if pos is not None and start + len(value) in ends:
            values.append((value, pos, kind))
    row = dict(id=example["id"], ids=enc["input_ids"], values=values)
    if "program" in example:
        tokens = parse(example["program"])
        if len(tokens) > cfg["steps"] * 4 + 1:
            raise ValueError("too many steps")
        target = []
        for i, tok in enumerate(tokens):
            op = tokens[i - i % 4]
            if i % 4 == 2 and op.startswith("table_") and tok != "none":
                raise ValueError("invalid table operand")
            if tok in SPECIAL:
                idx = SPECIAL.index(tok)
            elif re.fullmatch(r"#\d+", tok) and int(tok[1:]) < i // 4:
                idx = len(SPECIAL) + int(tok[1:])
            else:
                kind = "row" if op.startswith("table_") else "number"
                options = [(j, v) for j, (v, _, k) in enumerate(values) if k == kind]
                hits = [j for j, v in options if v.lower() == tok.lower()]
                if not hits and kind == "number" and NUMBER.fullmatch(tok):
                    hits = [j for j, v in options if numeric(v) == numeric(tok)]
                if not hits:
                    raise ValueError("unavailable operand")
                idx = len(SPECIAL) + cfg["steps"] + hits[0]
            target.append(idx)
        row["target"] = target
    return row
