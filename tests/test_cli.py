import sympy

from jodiecalc import algebra, cli


def _force_algebra_error(monkeypatch, name):
    def raiser(*args, **kwargs):
        raise algebra.AlgebraError("forced failure for test")

    monkeypatch.setattr(algebra, name, raiser)


def test_run_diff_fallback_preserves_var_and_order(monkeypatch, capsys):
    _force_algebra_error(monkeypatch, "do_diff")
    seen = {}

    def fake_fallback(mode, query):
        seen["mode"] = mode
        seen["query"] = query
        return "fallback result"

    monkeypatch.setattr(cli.llm, "fallback", fake_fallback)
    cli.run_diff("x**5", "x", 3)

    assert seen["mode"] == "diff"
    assert "with respect to x" in seen["query"]
    assert "order 3" in seen["query"]
    assert capsys.readouterr().out.strip() == "fallback result"


def test_run_integrate_fallback_preserves_var(monkeypatch, capsys):
    _force_algebra_error(monkeypatch, "do_integrate")
    seen = {}

    def fake_fallback(mode, query):
        seen["query"] = query
        return "fallback result"

    monkeypatch.setattr(cli.llm, "fallback", fake_fallback)
    cli.run_integrate("x**2 + y", "y")

    assert "with respect to y" in seen["query"]


def test_run_diff_no_fallback_query_noise_at_default_order(monkeypatch, capsys):
    _force_algebra_error(monkeypatch, "do_diff")
    seen = {}
    monkeypatch.setattr(cli.llm, "fallback", lambda mode, query: seen.setdefault("query", query))
    cli.run_diff("x**2", None, 1)

    assert seen["query"] == "x**2"


def test_run_limit_fallback_includes_point_and_var(monkeypatch, capsys):
    _force_algebra_error(monkeypatch, "do_limit")
    seen = {}
    monkeypatch.setattr(cli.llm, "fallback", lambda mode, query: seen.setdefault("query", query))
    cli.run_limit("1/x", None, "0+")

    assert "as x -> 0+" in seen["query"]


def test_run_query_repl_assignment_and_ans(monkeypatch, capsys):
    lines = iter(["x = 5", "x + 3", "ans * 2", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    monkeypatch.setattr(cli, "_setup_history", lambda: None)

    cli.run_repl(cli.build_parser())
    out = capsys.readouterr().out.strip().splitlines()

    # banner lines, then one result per input line before "exit"
    assert out[-3:] == ["5", "8", "16"]


def test_run_convert_basic(capsys):
    cli.run_convert("5 km", "miles")
    assert "3.106855961 miles" in capsys.readouterr().out


def test_run_convert_incompatible_falls_back(monkeypatch, capsys):
    monkeypatch.setattr(cli.llm, "fallback", lambda mode, query: "handled by llm")
    cli.run_convert("5 km", "kg")
    assert capsys.readouterr().out.strip() == "handled by llm"


def test_run_query_solve_system_via_solve_prefix(capsys):
    cli.run_query("solve x+y=3, x-y=1", cli.build_parser().parse_args(["query"]))
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["x = 2", "y = 1"]


def test_run_query_solve_system_no_prefix(capsys):
    cli.run_query("x+y=3, x-y=1", cli.build_parser().parse_args(["query"]))
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["x = 2", "y = 1"]


def test_run_query_solve_system_with_for_clause(capsys):
    cli.run_query("solve x+y=3 and x-y=1 for x and y", cli.build_parser().parse_args(["query"]))
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["x = 2", "y = 1"]


def test_run_solve_system_does_not_use_llm_fallback(monkeypatch):
    def fail_fallback(mode, query):
        raise AssertionError("should not reach the LLM fallback")

    monkeypatch.setattr(cli.llm, "fallback", fail_fallback)
    cli.run_solve("x+y=3, x-y=1", None)


def test_run_solve_single_equation_unaffected(capsys):
    cli.run_solve("x^2 - 4 = 0", None)
    out = capsys.readouterr().out.strip().splitlines()
    assert out == ["x = -2", "x = 2"]


def test_run_query_definite_integral_from_to(capsys):
    cli.run_query("integrate x^2 from 0 to 1", cli.build_parser().parse_args(["query"]))
    assert capsys.readouterr().out.strip().splitlines()[0] == "1/3"


def test_run_query_definite_integral_with_var_clause(capsys):
    # "for x" picks the integration variable; "y" is left as a free symbol in the result.
    args = cli.build_parser().parse_args(["query"])
    cli.run_query("integrate x*y for x from 0 to 1", args)
    out = capsys.readouterr().out.strip()
    assert out.splitlines() == ["y", "─", "2"]


def test_run_repl_define_and_call_function(monkeypatch, capsys):
    lines = iter(["f(x) = x^2 + 1", "f(3)", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    monkeypatch.setattr(cli, "_setup_history", lambda: None)

    cli.run_repl(cli.build_parser())
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1] == "10"


def test_run_repl_chained_definitions_with_comma(monkeypatch, capsys):
    lines = iter(["f(x) = x^2, g(x) = x + 1", "f(3)", "g(3)", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    monkeypatch.setattr(cli, "_setup_history", lambda: None)

    cli.run_repl(cli.build_parser())
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-2:] == ["9", "4"]


def test_run_repl_chained_assignments_with_and(monkeypatch, capsys):
    lines = iter(["x = 5 and y = 3", "x + y", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    monkeypatch.setattr(cli, "_setup_history", lambda: None)

    cli.run_repl(cli.build_parser())
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-3:] == ["5", "3", "8"]


def test_run_repl_multi_function_plot_not_split_by_chain_detection(monkeypatch, capsys):
    # "plot sin(x), cos(x)" must stay a single statement -- it's not a chain of
    # definitions/assignments, it's one plot call with two functions.
    lines = iter(["plot sin(x), cos(x)", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    monkeypatch.setattr(cli, "_setup_history", lambda: None)

    cli.run_repl(cli.build_parser())
    out = capsys.readouterr().out
    assert "sin(x)" in out and "cos(x)" in out


def test_print_result_pretty_output(capsys):
    cli.print_result(sympy.sqrt(2))
    assert capsys.readouterr().out.strip().splitlines()[0] == "√2"
