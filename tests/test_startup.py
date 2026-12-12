import subprocess
import sys

import pytest

# Lazy modules are in sys.modules before they execute, so look for submodules that only
# appear once the real import has run.
_HEAVY = {"sympy.core", "pint.facets", "urllib.request"}


def _loaded_after(query):
    code = (
        "import sys; from jodiecalc.cli import main; main([sys.argv[1]]); "
        "print(*sys.modules, sep='\\n')"
    )
    proc = subprocess.run([sys.executable, "-c", code, query], capture_output=True, text=True, check=True)
    return _HEAVY & set(proc.stdout.splitlines())


@pytest.mark.parametrize(
    "query, expected",
    [("2+2", set()), ("plot x^2", set()), ("plot 1/x, sin(x)", set()),
     ("plot sin x", {"sympy.core"}), ("5 km to miles", {"pint.facets"}),
     ("5 miles", {"pint.facets"})],
)
def test_only_needed_heavy_modules_load(query, expected):
    assert _loaded_after(query) == expected
