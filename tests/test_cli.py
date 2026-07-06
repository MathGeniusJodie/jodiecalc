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
