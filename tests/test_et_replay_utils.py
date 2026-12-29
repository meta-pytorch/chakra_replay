# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from types import SimpleNamespace

import torch

from et_replay.et_replay_utils import build_torchscript_func


def make_node(op_schema: str, input_types: list[str]) -> SimpleNamespace:
    """Stand-in for an execution trace node whose op returns one bool."""
    return SimpleNamespace(
        id=1,
        name=op_schema.split("(")[0],
        op_schema=op_schema,
        input_types=input_types,
        output_types=["Bool"],
    )


class BuildTorchscriptFuncTest(unittest.TestCase):
    def test_op_with_inputs(self) -> None:
        node = make_node(
            "aten::equal(Tensor self, Tensor other) -> bool",
            ["Tensor(float)", "Tensor(float)"],
        )
        func, output_count = build_torchscript_func(node)
        self.assertIsNotNone(func)
        self.assertEqual(output_count, 1)
        self.assertIs(func(torch.ones(3), torch.ones(3)), True)
        self.assertIs(func(torch.ones(3), torch.zeros(3)), False)

    def test_op_without_inputs(self) -> None:
        node = make_node("aten::is_grad_enabled() -> bool", [])
        func, output_count = build_torchscript_func(node)
        self.assertIsNotNone(func)
        self.assertEqual(output_count, 1)
        self.assertIs(func(), True)
        with torch.no_grad():
            self.assertIs(func(), False)

    @unittest.skipUnless(
        torch.backends.mkldnn.is_available(), "requires PyTorch built with oneDNN"
    )
    def test_op_with_named_return(self) -> None:
        # Schemas inferred from C++ functions name their returns, e.g. "bool _0".
        node = make_node("mkldnn::_is_mkldnn_acl_supported() -> bool _0", [])
        func, output_count = build_torchscript_func(node)
        self.assertIsNotNone(func)
        self.assertEqual(output_count, 1)
        self.assertIs(func(), torch.ops.mkldnn._is_mkldnn_acl_supported())


if __name__ == "__main__":
    unittest.main()
