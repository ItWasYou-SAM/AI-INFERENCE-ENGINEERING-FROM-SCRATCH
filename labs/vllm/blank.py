"""Text edits on Python source: blank out a function's body, or change one line inside one function.

`ast` only tells us which lines a function covers. The edits are made on the text, so comments and formatting
everywhere else stay exactly as they were.
"""
import ast
import textwrap


def _find(source: str, name: str) -> ast.FunctionDef:
    node = ast.parse(source)
    for part in name.split("."):
        node = next((n for n in node.body
                     if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == part), None)
        if node is None:
            raise ValueError(f"{name} is not in this file")
    return node


def _first_line(node) -> int:
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])


def function_source(source: str, name: str) -> str:
    fn = _find(source, name)
    return "".join(source.splitlines(keepends=True)[_first_line(fn) - 1:fn.end_lineno])


def blank(source: str, names: list[str], stage: str) -> str:
    """Replace each function's body with an error that says what to write. Signature and docstring stay."""
    lines = source.splitlines(keepends=True)
    # from the bottom of the file up, so earlier line numbers stay right
    for name, fn in sorted(((n, _find(source, n)) for n in names), key=lambda x: -x[1].lineno):
        body = fn.body[1:] if ast.get_docstring(fn, clean=False) is not None else fn.body
        first = _first_line(body[0]) if body else fn.end_lineno + 1
        if first == fn.lineno:
            raise ValueError(f"{name} is written on one line, so there is nothing to blank")
        indent = " " * fn.body[0].col_offset
        lines[first - 1:fn.end_lineno] = [f'{indent}raise NotImplementedError("Stage {stage}: write {name}")\n']
    return "".join(lines)


def replace_in(source: str, name: str, old: str, new: str) -> str:
    """Change `old` to `new` inside one function, where it must appear exactly once."""
    fn = _find(source, name)
    lines = source.splitlines(keepends=True)
    text = "".join(lines[fn.lineno - 1:fn.end_lineno])
    if text.count(old) != 1:
        raise ValueError(f"expected one {old!r} in {name}, found {text.count(old)}")
    lines[fn.lineno - 1:fn.end_lineno] = [text.replace(old, new)]
    return "".join(lines)


def put(source: str, name: str, new: str) -> str:
    """Swap one whole function for another version of it. `new` must have the same indentation."""
    fn = _find(source, name)
    lines = source.splitlines(keepends=True)
    lines[_first_line(fn) - 1:fn.end_lineno] = [new]
    return "".join(lines)


# ---- blocks: a few lines in the middle of a long function ----
# A block is {"within": function, "name": ..., "task": what to do, "first": first line(s), "last": last line(s)}.
def _block_lines(source: str, block: dict) -> tuple[list[str], int, int]:
    """All lines, and where the block starts and ends. `first` and `last` must match exactly once in the function."""
    fn, lines = _find(source, block["within"]), source.splitlines(keepends=True)

    def where(text: str, start: int) -> int:
        want = text.splitlines()
        hits = [i for i in range(start, fn.end_lineno) if [ln.rstrip("\n") for ln in lines[i:i + len(want)]] == want]
        if not hits or (start == fn.lineno - 1 and len(hits) > 1):
            raise ValueError(f"the block '{block['name']}' is not where it should be in {block['within']}")
        return hits[0]

    start = where(block["first"], fn.lineno - 1)
    return lines, start, where(block["last"], start) + len(block["last"].splitlines())


def _markers(block: dict, stage: str) -> tuple[str, str]:
    return f"# >>> stage {stage}, {block['name']}: start of your code", f"# <<< stage {stage}, {block['name']}: end of your code"


def block_source(source: str, block: dict) -> str:
    lines, start, end = _block_lines(source, block)
    return textwrap.dedent("".join(lines[start:end]))


def put_block(source: str, block: dict, new: str) -> str:
    lines, start, end = _block_lines(source, block)
    indent = lines[start][:len(lines[start]) - len(lines[start].lstrip())]
    lines[start:end] = [textwrap.indent(new, indent)]
    return "".join(lines)


def blank_block(source: str, block: dict, stage: str) -> str:
    start, end = _markers(block, stage)
    task = "".join(f"# {ln}\n" for ln in textwrap.wrap(block["task"], 76))
    return put_block(source, block, f"{start}\n{task}raise NotImplementedError(\"Stage {stage}: write '{block['name']}'\")\n{end}\n")


def marked(source: str, block: dict, stage: str) -> str:
    """What the learner wrote between the two comment lines."""
    lines = source.splitlines(keepends=True)
    try:
        start, end = ([ln.strip() for ln in lines].index(m) for m in _markers(block, stage))
    except ValueError:
        raise ValueError(f"the comment lines around '{block['name']}' are gone") from None
    return textwrap.dedent("".join(lines[start + 1:end]))
