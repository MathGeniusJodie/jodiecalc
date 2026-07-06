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
