"""Copy an mmproj file and damage one weight, to see what mmproj-diff says.

python examples/break_weight.py good.gguf broken.gguf v.blk.8.ffn_up.weight
"""
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party/llama.cpp/gguf-py"))
import gguf  # noqa: E402

good, broken, name = sys.argv[1:]
shutil.copy(good, broken)
reader = gguf.GGUFReader(broken, "r+")
tensor = next(t for t in reader.tensors if t.name == name)
w = np.array(gguf.quants.dequantize(tensor.data, tensor.tensor_type))
w += np.random.default_rng(1).normal(0, 0.03 * w.std(), w.shape).astype(np.float32)
tensor.data[...] = gguf.quants.quantize(w, tensor.tensor_type).reshape(tensor.data.shape)
reader.data.flush()
print(f"added 3% noise to {name}")
