"""The chance baseline printed by notebooks/embed.ipynb (issue #12)."""

import ast
import json
from collections import Counter
from pathlib import Path

NOTEBOOK = Path(__file__).parent.parent / "notebooks" / "embed.ipynb"


def _chance():
    notebook = json.loads(NOTEBOOK.read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.lstrip().startswith("%"):  # IPython magic, not plain Python
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef) and node.name == "chance":
                namespace = {"Counter": Counter}
                exec(ast.get_source_segment(source, node), namespace)
                return namespace["chance"]
    raise AssertionError("no chance() function in embed.ipynb")


def test_chance_is_uniform_over_rows_not_categories():
    chance = _chance()
    # Counts 3 and 1: (3*2 + 1*0) / (4*3) = 0.5, not the 0.5 of two categories
    # by coincidence -- use counts 2, 1, 1: (2*1) / (4*3) = 1/6, while uniform
    # over the three categories would give 1/3.
    assert chance(["a", "a", "b", "c"]) == 1 / 6
    assert chance(["a", "a", "a", "b"]) == 0.5
    assert chance(["a", "b", "c", "d"]) == 0.0
    assert chance(["unknown"] * 10) == 1.0
