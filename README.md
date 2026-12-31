# mmproj-diff

**Your vision model gives worse answers in llama.cpp than in Transformers. Which step broke?**

mmproj-diff runs one image through both, compares every step of the vision encoder, and names the first one that is wrong.

![One damaged weight among 114 steps, found and named](docs/demo.png)

It works with SmolVLM and Qwen3-VL, and with F32, F16 and Q8_0 mmproj files, on CPU.

## Try it

You need Python 3.10, CMake and a C++ compiler.

```
git clone https://github.com/SaurabhCodes-16/mmproj-diff
cd mmproj-diff
git submodule update --init --depth 1
pip install -r requirements.txt
cmake -B build
cmake --build build --config Release --target recorder -j 4
```

Do not clone with `--recurse-submodules`: it downloads every llama.cpp branch.

Break tiny random models in dozens of ways and check that the right step is named each time (no model download):

```
python tests/test_faults.py
python tests/test_faults.py --family qwen3vl
```

Check a real model:

```
hf download HuggingFaceTB/SmolVLM-256M-Instruct --local-dir models/SmolVLM-256M-Instruct
python third_party/llama.cpp/convert_hf_to_gguf.py models/SmolVLM-256M-Instruct --mmproj --outtype q8_0 --outfile models/smolvlm-q8_0.gguf
python mmproj_diff.py models/SmolVLM-256M-Instruct models/smolvlm-q8_0.gguf photo.png
```

`--all` prints every step. The exit code is 1 if a step or a weight is wrong, so it can run in CI.

## How it works

Comparing two full runs does not work well. Tiny rounding differences grow from layer to layer, and an 8-bit file is different everywhere, so healthy steps look broken.

Instead, each step is checked alone. The Transformers version of a step gets the exact input that llama.cpp had, the weights from your file, and llama.cpp's 8-bit rounding. Whatever still differs comes from that step.

- **mismatch**: how wrong this step is by itself. Above 0.002 it is reported.
- **compression**: what the step loses because the file is quantized. This is normal.
- **total drift**: how far llama.cpp is from the original model up to this point.

Weights that are further from the original than their format allows are listed by name.

## How well it works

| Model | Faults planted | Broken runs | Right step named |
|---|---|---|---|
| SmolVLM, tiny random models | 49 | 441 | 441 |
| Qwen3-VL, tiny random models | 45 | 540 | 540 |
| SmolVLM-256M-Instruct | 7 | 14 | 14 |

Each fault was tried with several images, random models or file types. Healthy files raised no false alarms in these tests. I picked the 0.002 limit while looking at some of these faults; the others were written afterwards to test it.

## What it showed on real code

- **Transformers 4.57.6 puts SmolVLM image patches in the wrong positions.** This was already reported and fixed ([transformers#41190](https://github.com/huggingface/transformers/issues/41190)). The tool corrects for it; `--as-installed` shows it.
- **llama.cpp does not use Qwen3-VL's own minimum image size.** The model's settings ask for at least 65,536 pixels, so Transformers enlarges a 64x64 image to 256x256, while llama.cpp makes it 96x96. `--image-min-tokens 64` in llama.cpp closes the gap. It did not hurt reading in a small test with Qwen3-VL-2B: on 60 small, clear images both sizes gave 60 right answers, and on 40 with very tiny text the default got 33 and the model's own size 31 (`tests/small_images.py`).

llama.cpp also shrinks images above about 2.2 megapixels for Qwen3-VL by default. That looks deliberate, and `--image-max-tokens` changes it. Every other step I compared matched.

## Limits

- It covers the vision part only, not the language model.
- SmolVLM was checked with the real 256M model. Qwen3-VL was checked only with tiny random models of the same design.
- It runs on CPU, so it cannot see bugs that exist only on a GPU.
- It uses llama.cpp's internal code, so it is tied to the version in `third_party`. To test another version, check it out there and rebuild.
- Tested with Transformers 4.57.6.

MIT license.
