"""Flag batch-dependent loop bounds and atomic reductions in Metal kernels."""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Iterator
from pathlib import Path

_KERNEL_DIR = Path(__file__).resolve().parents[1] / "mbi" / "kernels"
_COMMENTS = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\]|\\.)*"', re.DOTALL)
_ALLOW = re.compile(r"//\s*mbi-lint:\s*allow\s+\S")
_DIMENSION = re.compile(
    r"\b(?:M|rows|num_rows|row_count|batch_size|threads_per_grid|threadgroups_per_grid)\b"
    r"|\b\w+_shape\s*\[\s*0\s*\]"
)
_GRID_ARGUMENT = re.compile(r"\b(\w+)\s*\[\[\s*(?:threads|threadgroups)_per_grid\s*\]\]")
_ASSIGNMENT = re.compile(r"\b(\w+)\s*(?:<<|>>|[+\-*/%&|^])?=(?!=)")
_INITIALIZER = re.compile(r"\s*(?:\w+\s+)*(\w+)\s*=(?!=)")
_LOOP = re.compile(r"\b(?:for|while)\s*\(")
_ATOMIC = re.compile(r"\batomic_(?:fetch_\w+|exchange\w*|compare_exchange\w*)\s*\(")


def _python_sources(text: str) -> Iterator[tuple[int, str | None]]:
    """Read literal MLX source and header arguments without importing the module."""
    tree = ast.parse(text)
    constants: dict[str, ast.expr] = {}
    for node in tree.body:
        match node:
            case ast.Assign(targets=targets, value=value):
                for target in targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = value
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
                constants[name] = value
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        match call.func:
            case ast.Attribute(attr="metal_kernel") | ast.Name(id="metal_kernel"):
                pass
            case _:
                continue
        # MLX accepts source and header after name, input_names and output_names.
        if any(k.arg is None for k in call.keywords) or any(
            isinstance(a, ast.Starred) for a in call.args
        ):
            yield call.lineno, None
            continue
        args = dict(zip(("source", "header"), call.args[3:5], strict=False))
        args.update({k.arg: k.value for k in call.keywords if k.arg in {"source", "header"}})
        for key, arg in args.items():
            node = constants.get(arg.id, arg) if isinstance(arg, ast.Name) else arg
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # MLX supplies the enclosing function for source, but not for headers.
                code = "{" + node.value + "}" if key == "source" else node.value
                yield node.lineno, code
            else:
                yield arg.lineno, None


def _expression(code: str, start: int, stops: str) -> str:
    """Stop at a top-level delimiter, ignoring nested casts and calls."""
    depth = 0
    for i in range(start, len(code)):
        if depth == 0 and code[i] in stops:
            return code[start:i]
        if code[i] == "(":
            depth += 1
        elif code[i] == ")":
            depth -= 1
    return code[start:]


def _depends_on_rows(expr: str, aliases: set[str]) -> bool:
    return bool(_DIMENSION.search(expr) or aliases.intersection(re.findall(r"\w+", expr)))


def _loop_depends_on_rows(header: str, aliases: set[str]) -> bool:
    """Check for-loop initializers in order, masking shadowed names only in this header."""
    init, separator, rest = header.partition(";")
    while separator and (binding := _INITIALIZER.match(init)):
        value = _expression(init, binding.end(), ",")
        if _depends_on_rows(value, aliases):
            return True
        aliases = aliases - {binding[1]}
        init = init[binding.end() + len(value) + 1 :]
    return _depends_on_rows(init, aliases) or _depends_on_rows(rest, aliases)


def _violations(source: str) -> Iterator[tuple[int, str]]:
    """Check loop headers and simple local aliases, preserving the original lines."""
    allowed = set()

    def blank(match: re.Match[str]) -> str:
        if _ALLOW.match(match[0]):
            allowed.add(source.count("\n", 0, match.start()))
        return re.sub(r"[^\n]", " ", match[0])

    code = _COMMENTS.sub(blank, source)
    aliases: set[str] = set()

    # Keep the original offsets while following assignments in source order.
    depth = 0
    events = re.compile(rf"{_GRID_ARGUMENT.pattern}|{_ASSIGNMENT.pattern}|{_LOOP.pattern}|[{{}}]")
    for event in events.finditer(code):
        grid, name = event.groups()
        if event[0] == "{":
            depth += 1
        elif event[0] == "}":
            depth -= 1
            if depth == 0:
                aliases.clear()
        elif grid:
            aliases.add(grid)
        elif name:
            # A later write may be conditional. Keep possible dependencies until
            # the kernel ends, even if a branch assigns a constant.
            if _depends_on_rows(_expression(code, event.end(), ",;)"), aliases):
                aliases.add(name)
        else:
            header = _expression(code, event.end(), ")")
            line = code.count("\n", 0, event.start())
            if line not in allowed and _loop_depends_on_rows(header, aliases):
                yield line, "loop depends on a row count or grid dimension"
    for atomic in _ATOMIC.finditer(code):
        line = code.count("\n", 0, atomic.start())
        if line not in allowed:
            yield line, "atomic update can change reduction order"


def lint_kernels(directory: Path) -> list[str]:
    """Return file and line diagnostics for each distinct kernel source."""
    errors = []
    for path in sorted(directory.rglob("*")):
        if path.suffix not in {".py", ".metal", ".h", ".hpp"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        sources = _python_sources(text) if path.suffix == ".py" else [(1, text)]
        name = path.relative_to(directory)
        for first, source in dict.fromkeys(sources):
            if source is None:
                errors.append(f"{name}:{first}: expected a literal Metal source or module constant")
                continue
            for offset, reason in sorted(_violations(source)):
                errors.append(f"{name}:{first + offset}: {reason}")
    return errors


if __name__ == "__main__":
    errors = lint_kernels(_KERNEL_DIR)
    for error in errors:
        print(error, file=sys.stderr)
    sys.exit(bool(errors))
