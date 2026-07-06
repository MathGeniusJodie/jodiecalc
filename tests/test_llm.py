import pytest

from jodiecalc import llm


def test_run_code_basic():
    assert llm._run_code("print(1 + 1)") == "2"


def test_run_code_has_sympy_names():
    out = llm._run_code("x = Symbol('x'); print(diff(x**2, x))")
    assert out == "2*x"


def test_run_code_plot_module_not_shadowed_by_sympy_plot():
    # sympy itself exports a top-level `plot` (matplotlib plotting); our own
    # plot module must win so plot.render_plot is reachable, not sympy's plot().
    out = llm._run_code(
        "x = Symbol('x')\n"
        "print(plot.render_plot([('sin(x)', sin(x), x)], -6, 6, width=10, height=4))"
    )
    assert "sin(x)" in out


def test_run_code_blocks_import():
    with pytest.raises(llm.LLMError):
        llm._run_code("import os; print(os.getcwd())")


def test_run_code_blocks_subclasses_introspection_escape():
    # Removing __import__/open/getattr from builtins doesn't stop attribute
    # introspection: this reaches subprocess.Popen/importlib.FileLoader/etc.
    # without needing any of them. Every such gadget goes through a dunder
    # name, which is what _sandbox_runner._check_code blocks.
    with pytest.raises(llm.LLMError):
        llm._run_code("print(().__class__.__bases__[0].__subclasses__())")


def test_run_code_no_output_raises():
    with pytest.raises(llm.LLMError):
        llm._run_code("x = 1")


def test_run_code_does_not_leak_env_secrets(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-should-not-leak")
    with pytest.raises(llm.LLMError):
        llm._run_code("import os; print(os.environ.get('OPENROUTER_API_KEY'))")
