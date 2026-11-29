"""``import alkahest.fex`` without NumPy fails with an actionable message.

NumPy is an optional extra (``pip install "alkahest[fex]"``): the core
``alkahest`` package must keep importing without it, and ``alkahest.fex``
must say what to install instead of surfacing a bare ``No module named
'numpy'``. NumPy is hidden in a subprocess by a meta-path finder, so the test
runs whether or not NumPy is installed.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

_SCRIPT = textwrap.dedent(
    """
    import sys

    class _BlockNumpy:
        def find_spec(self, name, path=None, target=None):
            if name == "numpy" or name.startswith("numpy."):
                raise ModuleNotFoundError("No module named 'numpy' (blocked by test)")
            return None

    for mod in [m for m in sys.modules if m == "numpy" or m.startswith("numpy.")]:
        del sys.modules[mod]
    sys.meta_path.insert(0, _BlockNumpy())

    import alkahest  # the core package must not need NumPy

    try:
        import alkahest.fex  # noqa: F401
    except ImportError as exc:
        print("MSG:" + str(exc))
        cause = exc.__cause__
        print("CAUSE_IS_IMPORT_ERROR:" + str(isinstance(cause, ImportError)))
    else:
        print("IMPORTED")
    """
)


def test_fex_import_without_numpy_raises_clear_error():
    out = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert "MSG:alkahest.fex requires NumPy: pip install 'alkahest[fex]'" in lines, (
        out.stdout + out.stderr
    )
    assert "CAUSE_IS_IMPORT_ERROR:True" in lines, out.stdout
