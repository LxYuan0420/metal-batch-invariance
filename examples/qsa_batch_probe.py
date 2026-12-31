"""Run the Qwen sparse attention regression check from a checkout."""

import sys

from mbi.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["qsa", *sys.argv[1:]]))
