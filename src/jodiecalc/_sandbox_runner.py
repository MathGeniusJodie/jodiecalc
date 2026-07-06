"""Runs LLM-generated code in a fresh subprocess: `python -I -m jodiecalc._sandbox_runner`.

Code arrives on stdin and is exec'd with a restricted set of builtins plus sympy,
math, and our own `plot` module. This is deliberately a *vague* sandbox, not a
hard security boundary: process isolation, a minimal environment, and resource
limits (set by the parent in llm.py before spawning this) bound the damage a bad
generation can do, but a determined malicious payload could still find a way out
of a plain restricted-builtins exec. Don't point this at untrusted input beyond
"an LLM might hallucinate or write inefficient code."

Removing builtins like `__import__`/`open`/`getattr` does NOT stop attribute
introspection: `().__class__.__bases__[0].__subclasses__()` reaches live classes
such as `subprocess.Popen` or `importlib.machinery.FileLoader` without importing
anything or calling any removed builtin. Every such gadget goes through a dunder
name (`__class__`, `__subclasses__`, `__bases__`, `__globals__`, `__mro__`, ...),
so `_check_code` below blocks any dunder access in the source as a blunt but
effective net against this whole class of escape. It's still not a hard
boundary -- see the module docstring above.
"""
from __future__ import annotations

import builtins
import math
import re
import sys

import sympy

from . import plot

_SAFE_BUILTIN_NAMES = (
    "True", "False", "None", "abs", "round", "min", "max", "sum", "len",
    "range", "print", "float", "int", "str", "list", "tuple", "dict", "set",
    "bool", "enumerate", "zip", "map", "filter", "sorted", "reversed", "pow",
)

_DUNDER_RE = re.compile(r"__\w+__")

# sympy/math/plot are already present in the exec globals below, so these imports are
# always no-ops; the model (told this in the system prompt) sometimes writes them out of
# habit anyway. Strip them rather than let them crash with "ImportError: __import__ not
# found", since __builtins__ here deliberately has no import capability.
_HARMLESS_IMPORT_RE = re.compile(
    r"^[ \t]*(?:import\s+(?:sympy|math)|from\s+(?:sympy|math)\s+import\s+\*)[ \t]*$",
    re.MULTILINE,
)


class SandboxViolation(Exception):
    pass


def _check_code(code):
    m = _DUNDER_RE.search(code)
    if m:
        raise SandboxViolation(
            f"generated code contains a forbidden dunder name ({m.group()!r}); "
            "dunder attribute access is blocked to prevent sandbox escapes via "
            "object introspection (e.g. ().__class__.__bases__[0].__subclasses__())"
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
    code = _HARMLESS_IMPORT_RE.sub("", sys.stdin.read())
    try:
        _check_code(code)
    except SandboxViolation as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
    exec(compile(code, "<llm-fallback>", "exec"), _globals())


if __name__ == "__main__":
    main()
