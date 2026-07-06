"""OpenRouter LLM fallback for when sympy can't handle a request.

The model is asked to write a short sympy-based Python snippet that prints just the
answer; we print that code for transparency, then run it in a subprocess sandbox
(see _sandbox_runner.py) and capture stdout.
"""
from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import urllib.error
import urllib.request

__all__ = ["LLMError", "fallback"]

_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_MODEL = "@preset/cheap"
_REQUEST_TIMEOUT = 30
_EXEC_TIMEOUT = 10  # seconds, both wall-clock (subprocess) and CPU (rlimit)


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
    "limit": "Compute the requested limit. Print just the resulting value (a number, "
             "'oo', '-oo', or 'zoo' for complex/undefined infinity), using standard sympy syntax.",
    "convert": "Convert the given quantity to the requested unit. Print just the resulting "
               "numeric value followed by the unit name, e.g. '3.2 kilometer'.",
    "plot": "If the request is a single real-valued function of one variable, print ONLY "
            "that expression rewritten in standard sympy syntax, in terms of x (no equals "
            "sign, no code, nothing else). If it genuinely isn't expressible that way (e.g. "
            "more than one function, or a relation that isn't of the form y = f(x)), instead "
            "call plot.render_plot(...) yourself and print its returned string.",
}

_SYSTEM_PROMPT = (
    "You are a backend for a calculator CLI. You will be given a math request. "
    "Respond with a single Python 3 code block that uses the sympy library to compute the "
    "answer. The code must print exactly one thing: the final answer, via print(...). Do not "
    "print any explanation, working, or extra text, and do not use input(). Do not write ANY "
    "import statements -- the sandbox this code runs in has no import capability at all, so "
    "`import sympy`, `from sympy import *`, etc. will make your code fail outright. sympy is "
    "already imported as `sympy` and all of its public names (Symbol, diff, integrate, solve, "
    "sin, cos, pi, ...) are already available directly in the global namespace with no import "
    "needed. A `plot` "
    "module is also available, exposing `plot.render_plot(functions, xmin, xmax, ymin=None, "
    "ymax=None, width=None, height=None)`, which renders a braille-dot terminal plot and "
    "returns it as a string; `functions` is a list of `(label: str, sympy_expr, sympy_symbol)` "
    "tuples. Use it (and print its return value) if producing a plot is the best way to answer "
    "the request."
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


def _limit_resources():
    # Best-effort: some environments (containers, restricted uids) won't allow
    # lowering these further, which is fine -- this is a vague sandbox, not a hard
    # boundary, so we just skip a limit that can't be set rather than failing closed.
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (_EXEC_TIMEOUT, _EXEC_TIMEOUT))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except (ValueError, OSError):
        pass


def _sandbox_env():
    # Deliberately minimal so the generated code has nothing to leak: no
    # OPENROUTER_API_KEY or other ambient secrets, just enough to start Python.
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    home = os.environ.get("HOME")
    if home:
        env["HOME"] = home
    return env


def _run_code(code):
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-m", "jodiecalc._sandbox_runner"],
            input=code,
            capture_output=True,
            text=True,
            timeout=_EXEC_TIMEOUT,
            env=_sandbox_env(),
            preexec_fn=_limit_resources,
        )
    except subprocess.TimeoutExpired as e:
        raise LLMError("generated code timed out") from e
    if proc.returncode != 0:
        stderr = proc.stderr.strip()
        if stderr:
            # Full traceback goes to stderr for anyone debugging (same channel the
            # generated code is echoed to); the exception itself stays short so it
            # doesn't dump internal file paths and frozen-runpy frames at the user.
            print(stderr, file=sys.stderr)
            detail = stderr.splitlines()[-1]
        else:
            detail = f"exit code {proc.returncode}"
        raise LLMError(f"generated code failed: {detail}")
    result = proc.stdout.strip()
    if not result:
        raise LLMError("generated code produced no output")
    return result


def fallback(mode, query):
    """Ask the LLM for sympy code, run it in a sandboxed subprocess, return captured stdout."""
    code = _request_code(mode, query)
    print("--- LLM fallback (openrouter, @preset/cheap) generated: ---", file=sys.stderr)
    print(code, file=sys.stderr)
    print("-------------------------------------------------------------", file=sys.stderr)
    return _run_code(code)
