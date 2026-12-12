"""Exception types for every layer, kept free of heavy imports so the CLI can name
them in ``except`` clauses without loading sympy or urllib."""
from __future__ import annotations

__all__ = ["CalcError", "AlgebraError", "FastMathError", "DomainError", "InputError",
           "LLMError", "LLMNotConfigured", "PlotError", "UnitError"]


class CalcError(Exception):
    """Base for every error the CLI reports to the user rather than crashing on."""


class AlgebraError(CalcError):
    pass


class FastMathError(CalcError):
    """Raised whenever the expression can't be (or wasn't) evaluated by the fast path."""


class DomainError(FastMathError):
    """The expression is undefined at these particular values, e.g. division by zero."""


class InputError(CalcError):
    """We understood the request but it has no answer, so the LLM fallback wouldn't help."""


class LLMError(CalcError):
    pass


class LLMNotConfigured(LLMError):
    """There is no API key, so the fallback was never an option."""


class PlotError(CalcError):
    pass


class UnitError(CalcError):
    pass
