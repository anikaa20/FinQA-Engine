"""Sequential FinQA execution. Only the returned answer is rounded."""
import math
import operator
import re

from .generator_inputs import NUMBER

BINARY = dict(add=operator.add, subtract=operator.sub, multiply=operator.mul,
              divide=operator.truediv, exp=operator.pow,
              greater=lambda a, b: "yes" if a > b else "no")
TABLE = dict(table_min=min, table_max=max, table_sum=sum,
             table_average=lambda xs: sum(xs) / len(xs))


def steps(program):
    if not isinstance(program, str) or not program.strip():
        raise ValueError("syntax")
    for part in re.split(r"(?<=\))\s*,\s*(?=\w+\s*\()", program.strip()):
        match = re.fullmatch(r"(\w+)\s*\((.*)\)", part)
        if not match:
            raise ValueError("syntax")
        op, body = match.groups()
        if op not in BINARY and op not in TABLE:
            raise ValueError("unsupported_operation")
        # Generated operands can contain grouped digits or punctuation in row labels.
        fields = re.split(r",\s+", body)
        if op in TABLE:
            fields = body.rsplit(",", 1)
        elif len(fields) == 1:
            fields = body.split(",")
        if len(fields) != 2 or not all(s.strip() for s in fields):
            raise ValueError("syntax")
        a, b = (s.strip() for s in fields)
        if op in BINARY and any(c in body for c in "()"):
            raise ValueError("syntax")
        yield op, a, b


def number(token, memory):
    if token.startswith("#"):
        if token not in memory:
            raise ValueError("invalid_reference")
        value = memory[token]
        if isinstance(value, str):
            raise ValueError("non_numeric")
        return value
    if token.startswith("const_"):
        token = "-1" if token == "const_m1" else token[6:]
    if not NUMBER.fullmatch(token):
        raise ValueError("non_numeric")
    value = float(token.rstrip("%").replace(",", ""))
    if not math.isfinite(value):
        raise ValueError("non_finite")
    return value / 100 if token.endswith("%") else value


def execute(program, table=()):
    memory, trace = {}, []
    rows = {r[0]: r[1:] for r in table if r}
    try:
        for op, a, b in steps(program):
            if op in TABLE:
                if b != "none":
                    raise ValueError("invalid_table_operand")
                if not rows.get(a):
                    raise ValueError("missing_row")
                values = [number(x.replace("$", "").split("(")[0].strip(), {}) for x in rows[a]]
                value = TABLE[op](values)
            else:
                values = [number(x, memory) for x in (a, b)]
                value = BINARY[op](*values)
            if isinstance(value, complex) or (not isinstance(value, str) and not math.isfinite(value)):
                raise ValueError("non_finite")
            ref = f"#{len(trace)}"
            memory[ref] = value
            trace.append(dict(ref=ref, operation=op, arguments=[a, b], resolved=values, result=value))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        code = "division_by_zero" if isinstance(exc, ZeroDivisionError) else (
            "non_finite" if isinstance(exc, OverflowError) else str(exc))
        return dict(answer=None, trace=trace, error=dict(step=len(trace), code=code))
    return dict(answer=value if isinstance(value, str) else round(value, 5), trace=trace, error=None)
