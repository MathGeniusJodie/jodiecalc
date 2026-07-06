"""Runs LLM-generated code in a fresh subprocess: `python -I -m jodiecalc._sandbox_runner`.

Code arrives on stdin and is exec'd with a restricted set of builtins plus sympy,
math, and our own `plot` module. This is deliberately a *vague* sandbox, not a
hard security boundary: process isolation, a minimal environment, and resource
limits (set by the parent in llm.py before spawning this) bound the damage a bad
generation can do, but a determined malicious payload could still find a way out
of a plain restricted-builtins exec. Don't point this at untrusted input beyond
"an LLM might hallucinate or write inefficient code."
"""
from __future__ import annotations

import builtins
import math
import sys

import sympy

from . import plot

_SAFE_BUILTIN_NAMES = (
    "True", "False", "None", "abs", "round", "min", "max", "sum", "len",
    "range", "print", "float", "int", "str", "list", "tuple", "dict", "set",
    "bool", "enumerate", "zip", "map", "filter", "sorted", "reversed", "pow",
)


def _globals():
    g = {
        "__builtins__": {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES},
        "math": math,
        "sympy": sympy,
    }
    for name in dir(sympy):
        if not name.startswith("_"):
            g[name] = getattr(sympy, name)
    # sympy itself exports a top-level `plot` (its matplotlib plotting function);
    # ours must win since that's the name documented to the LLM.
    g["plot"] = plot
    return g


def main():
    code = sys.stdin.read()
    exec(compile(code, "<llm-fallback>", "exec"), _globals())


if __name__ == "__main__":
    main()
