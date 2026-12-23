"""`to_onnx` against ONNX Runtime: the file must compute what NSL computes.

Gated like ``test_m62_onnx_op.py``: ``NSL_TEST_ONNX_RT=1``, with ``onnx`` and
``onnxruntime`` installed and ``NSL_BIN`` naming the nsl binary.
"""

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("NSL_TEST_ONNX_RT") != "1", reason="NSL_TEST_ONNX_RT is not 1"
)

# One of each op that can be exported, on weights that are not symmetric.
SOURCE = """\
from nsl.nn.layers import Linear

model Net:
    l1: Linear = Linear(4, 8)
    l2: Linear = Linear(8, 8)
    out: Linear = Linear(16, 3)
    w: Tensor = randn([8, 8])

    fn forward(self, x: Tensor) -> Tensor:
        let scaled = x * 0.5 - 1.0
        let a = relu(self.l1.forward(scaled))
        let b = tanh(self.l2.forward(a) + a) / 3.0
        let c = sigmoid(-(b @ self.w.transpose(0, 1)))
        let d = exp(c * b + 0.25) - ones([2, 8])
        let e = sqrt(d * d + 1.0) + log(c)
        let wide = a.unsqueeze(1).expand([2, 3, 8]).reshape([6, 8])
        let both = tensor_cat([e @ wide.transpose(0, 1) @ wide, a.reshape([2, 8]) / c], 1)
        return softmax(self.out.forward(both), 1)

let net = Net()
let x = arange(0.0, 8.0, 1.0).reshape([2, 4])
to_onnx(net, x, "net.onnx")
print(net.forward(x))
print(net.forward(x * 0.125))
"""


def test_the_file_computes_what_nsl_computes(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")

    (tmp_path / "net.nsl").write_text(SOURCE)
    root = Path(__file__).resolve().parents[2]
    run = subprocess.run(
        [os.environ.get("NSL_BIN", "nsl"), "run", "net.nsl"],
        cwd=tmp_path,
        env={**os.environ, "NSL_STDLIB_PATH": str(root / "stdlib")},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr
    printed = [line for line in run.stdout.splitlines() if line.startswith("tensor(")]
    expected = [ast.literal_eval(line[len("tensor(") : -1]) for line in printed]
    assert len(expected) == 2, run.stdout

    path = str(tmp_path / "net.onnx")
    onnx.checker.check_model(onnx.load(path), full_check=True)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = np.arange(8, dtype=np.float32).reshape(2, 4)
    # The second input is not the one the export ran on.
    for value, want in zip((x, x * 0.125), expected):
        (got,) = session.run(None, {session.get_inputs()[0].name: value})
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
