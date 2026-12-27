"""The CI header check must inspect the source file's own leading comments."""

import shutil
import subprocess
import sys
from pathlib import Path


def test_kernel_check_distinguishes_file_headers_from_embedded_shader_text(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    original = Path(__file__).resolve().parents[1] / "scripts" / "check_headers.py"
    script = Path(shutil.copy(original, scripts))
    directory = tmp_path / "mbi" / "kernels"
    directory.mkdir(parents=True)
    (directory / "valid.metal").write_text(
        "/* SPDX-License-Identifier: MIT\n * Provenance: local work\n */\nkernel void f();\n"
    )
    python = directory / "wrapped.py"
    python.write_text(
        'source = """\n// SPDX-License-Identifier: MIT\n// Provenance: embedded shader\n"""\n'
    )
    command = [sys.executable, str(script)]
    invalid = subprocess.run(command, capture_output=True, text=True)
    assert invalid.returncode == 1
    assert invalid.stderr.splitlines() == [
        "wrapped.py: missing SPDX-License-Identifier header",
        "wrapped.py: missing Provenance header",
    ]
    python.write_text(
        "# SPDX-License-Identifier: MIT\n# Provenance: project wrapper\n" + python.read_text()
    )
    subprocess.run(command, check=True)
