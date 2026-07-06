"""OpenRouter LLM fallback for when sympy can't handle a request.

The model is asked to write a short sympy-based Python snippet that prints just the
answer; we show that code to the user, then (with confirmation) execute it in a
restricted namespace and capture stdout.
"""
from __future__ import annotations

import builtins
import contextlib
import io
import json
import math
import os
import re
import signal
import sys
import urllib.error
import urllib.request

import sympy

__all__ = ["LLMError", "fallback"]

_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_MODEL = "@preset/cheap"
_REQUEST_TIMEOUT = 30
_EXEC_TIMEOUT = 10


class LLMError(Exception):
    pass


_MODE_INSTRUCTIONS = {
    "eval": "Compute the value of the expression. Print just the final result "
            "(a number, or an exact symbolic value if it isn't a plain number).",
    "diff": "Compute the requested derivative. Print just the resulting expression, "
            "using standard sympy syntax.",
    "integrate": "Compute the requested indefinite integral (omit the constant of "
                 "integration). Print just the resulting expression, using standard sympy syntax.",
    "simplify": "Simplify the expression as much as possible. Print just the simplified "
                "expression, using standard sympy syntax.",
    "solve": "Solve the equation for the requested variable. Print just the solution(s), "
             "one per line if there is more than one.",
    "plot": "Rewrite the requested function as a single-variable real-valued expression in "
            "terms of x, using standard sympy syntax (e.g. sin(x), x**2, exp(-x**2)). Print "
            "just that expression on one line, with no equals sign and no extra text.",
}

_SYSTEM_PROMPT = (
    "You are a backend for a calculator CLI. You will be given a math request. "
    "Respond with a single Python 3 code block that uses the sympy library to compute the "
    "answer. The code must print exactly one thing: the final answer, via print(...). Do not "
    "print any explanation, working, or extra text, and do not use input(). sympy is already "
    "imported as `sympy` and all of its public names (Symbol, diff, integrate, solve, sin, cos, "
    "pi, ...) are already available directly in the global namespace, so plain "
    "`from sympy import *` style code will work with no import statement needed."
)


def _build_messages(mode, query):
    instructions = _MODE_INSTRUCTIONS.get(mode, _MODE_INSTRUCTIONS["eval"])
    user_prompt = f"Request type: {mode}\nInstructions: {instructions}\nUser request: {query}"
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _extract_code(content):
    m = re.search(r"```(?:python)?\s*(.*?)```", content, re.S)
    return (m.group(1) if m else content).strip()


def _request_code(mode, query):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise LLMError(
            "OPENROUTER_API_KEY is not set; export it to enable the LLM fallback "
            "(see https://openrouter.ai/keys)."
        )
    body = json.dumps({"model": _MODEL, "messages": _build_messages(mode, query)}).encode("utf-8")
    req = urllib.request.Request(
        _OPENROUTER_URL,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=_REQUEST_TIMEOUT) as resp:
            payload = json.load(resp)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise LLMError(f"OpenRouter request failed ({e.code}): {detail}") from e
    except urllib.error.URLError as e:
        raise LLMError(f"could not reach OpenRouter: {e.reason}") from e
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as e:
        raise LLMError(f"unexpected OpenRouter response: {payload}") from e
    return _extract_code(content)


_SAFE_BUILTIN_NAMES = (
    "True", "False", "None", "abs", "round", "min", "max", "sum", "len",
    "range", "print", "float", "int", "str", "list", "tuple", "dict", "set",
    "bool", "enumerate", "zip", "map", "filter", "sorted", "reversed", "pow",
)
_SAFE_BUILTINS = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}


def _build_exec_globals():
    g = {"__builtins__": _SAFE_BUILTINS, "math": math, "sympy": sympy}
    for name in dir(sympy):
        if not name.startswith("_"):
            g[name] = getattr(sympy, name)
    return g


class _Timeout(Exception):
    pass


@contextlib.contextmanager
def _time_limit(seconds):
    def handler(signum, frame):
        raise _Timeout("generated code timed out")

    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _run_code(code, timeout=_EXEC_TIMEOUT):
    out = io.StringIO()
    g = _build_exec_globals()
    try:
        with _time_limit(timeout), contextlib.redirect_stdout(out):
            exec(compile(code, "<llm-fallback>", "exec"), g)
    except _Timeout as e:
        raise LLMError(str(e)) from e
    except Exception as e:
        raise LLMError(f"generated code raised {type(e).__name__}: {e}") from e
    result = out.getvalue().strip()
    if not result:
        raise LLMError("generated code produced no output")
    return result


def fallback(mode, query, auto_confirm=False):
    """Ask the LLM for sympy code, optionally confirm, execute it, return captured stdout."""
    code = _request_code(mode, query)
    print("--- LLM fallback (openrouter, @preset/cheap) generated: ---", file=sys.stderr)
    print(code, file=sys.stderr)
    print("-------------------------------------------------------------", file=sys.stderr)
    if not auto_confirm:
        if not sys.stdin.isatty():
            raise LLMError(
                "refusing to execute LLM-generated code in non-interactive mode; "
                "re-run with --yes to allow it"
            )
        reply = input("Execute this code? [y/N] ").strip().lower()
        if reply not in ("y", "yes"):
            raise LLMError("execution declined")
    return _run_code(code)
