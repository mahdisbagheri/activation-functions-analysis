import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_softmax_jacobian_matches_finite_difference():
    import numpy as np
    ns = load_definitions("activation_functions.ipynb", {"softmax_np", "softmax_jacobian_np"}, {"np": np})
    x = np.array([1., 0., -1.])
    eye = np.eye(3)
    eps = 1e-6
    p = ns["softmax_np"]
    actual = ns["softmax_jacobian_np"](x)
    expected = np.column_stack([(p(x + eps * e) - p(x - eps * e)) / (2 * eps) for e in eye])
    np.testing.assert_allclose(actual, expected, atol=1e-8)
    np.testing.assert_allclose(p(x).sum(), 1.)
