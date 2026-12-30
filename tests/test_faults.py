"""Break one step on purpose, many ways, and check that mmproj_diff names exactly that step."""
import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "third_party/llama.cpp/gguf-py")]
import gguf  # noqa: E402
import tiny_model  # noqa: E402
import mmproj_diff as vd  # noqa: E402

ALL = 99  # tiles
RUN, LLAMA, RECORDER = ROOT / "run", ROOT / "third_party/llama.cpp", vd.RECORDER


def tensor(name, change):
    def edit(reader):
        t = next(t for t in reader.tensors if t.name == name)
        w = change(np.array(gguf.quants.dequantize(t.data, t.tensor_type)))
        t.data[...] = gguf.quants.quantize(w, t.tensor_type).reshape(t.data.shape)
    return edit


def field(name, value):
    def edit(reader):
        f = reader.fields[name]
        for i, part in enumerate(f.data):
            f.parts[part][...] = value[i] if isinstance(value, list) else value
    return edit


def noise(amount):
    return lambda w: w + np.random.default_rng(1).normal(0, amount * w.std(), w.shape).astype(np.float32)


def faults(n):
    """(what was broken, step that must be blamed, GGUF edit or None, recorder flag or None)"""
    yield "colour mean wrong", "image preparation", field("clip.vision.image_mean", [0.4, 0.5, 0.5]), None
    yield "image size limit wrong", "image preparation", field("clip.vision.preproc_image_size", 192), None
    yield "bilinear instead of lanczos", "image preparation", None, "resize"
    yield "red and blue swapped", "patch embedding", tensor("v.patch_embd.weight", lambda w: w[:, ::-1].copy()), None
    yield "positions shifted by one", "position embedding", tensor("v.position_embd.weight", lambda w: np.roll(w, 1, 0)), None
    yield "norm epsilon wrong", "block 0: norm before attention", None, "norm-eps"
    yield "wrong activation", "block 0: MLP activation", None, "activation"
    for i in range(n):
        b = f"v.blk.{i}."
        yield f"block {i} norm 1 bias lost", f"block {i}: norm before attention", tensor(b + "ln1.bias", np.zeros_like), None
        yield f"block {i} query transposed", f"block {i}: attention", tensor(b + "attn_q.weight", lambda w: w.T.copy()), None
        yield f"block {i} keys 10% noise", f"block {i}: attention", tensor(b + "attn_k.weight", noise(0.1)), None
        yield f"block {i} norm 2 bias lost", f"block {i}: norm before MLP", tensor(b + "ln2.bias", np.zeros_like), None
        yield f"block {i} MLP rows shifted", f"block {i}: MLP out", tensor(b + "ffn_down.weight", lambda w: np.roll(w, 1, 0)), None
    yield "final norm scale lost", "final norm", tensor("v.post_ln.weight", np.ones_like), None
    yield "projector columns reversed", "projector", tensor("mm.model.fc.weight", lambda w: w[:, ::-1].copy()), None


def new_faults(n):
    """Written after the limit was chosen, so they test it fairly."""
    def swap_axes(w):
        side = int(len(w) ** 0.5)
        return w.reshape(side, side, -1).swapaxes(0, 1).reshape(w.shape).copy()

    def drop_head(w):
        w[:len(w) // 4] = 0
        return w

    yield "patch bias lost", "patch embedding", tensor("v.patch_embd.bias", np.zeros_like), None
    yield "rows and columns swapped", "position embedding", tensor("v.position_embd.weight", swap_axes), None
    for i in range(n):
        b = f"v.blk.{i}."
        yield f"block {i} one head lost", f"block {i}: attention", tensor(b + "attn_v.weight", drop_head), None
        yield f"block {i} values 3% noise", f"block {i}: attention", tensor(b + "attn_v.weight", noise(0.03)), None
        yield f"block {i} MLP bias lost", f"block {i}: MLP in", tensor(b + "ffn_up.bias", np.zeros_like), None
        yield f"block {i} MLP 3% noise", f"block {i}: MLP in", tensor(b + "ffn_up.weight", noise(0.03)), None
    yield "final norm bias lost", "final norm", tensor("v.post_ln.bias", np.zeros_like), None
    yield "projector 3% noise", "projector", tensor("mm.model.fc.weight", noise(0.03)), None


def qwen_faults(n):
    def swap_axes(w):
        side = int(len(w) ** 0.5)
        return w.reshape(side, side, -1).swapaxes(0, 1).reshape(w.shape).copy()

    yield "colour mean wrong", "image preparation", field("clip.vision.image_mean", [0.4, 0.5, 0.5]), None
    yield "bilinear instead of bicubic", "image preparation", None, "resize"
    yield "second frame weights lost", "patch embedding", tensor("v.patch_embd.weight.1", np.zeros_like), None
    yield "patch bias lost", "patch embedding", tensor("v.patch_embd.bias", np.zeros_like), None
    yield "positions shifted by one", "position embedding", tensor("v.position_embd.weight", lambda w: np.roll(w, 1, 0)), None
    yield "rows and columns swapped", "position embedding", tensor("v.position_embd.weight", swap_axes), None
    yield "norm epsilon wrong", "block 0: norm before attention", None, "norm-eps"
    yield "wrong activation", "block 0: MLP activation", None, "activation"
    for i in range(n):
        b = f"v.blk.{i}."
        yield f"block {i} norm 1 bias lost", f"block {i}: norm before attention", tensor(b + "ln1.bias", np.zeros_like), None
        yield f"block {i} QKV rows shifted", f"block {i}: attention", tensor(b + "attn_qkv.weight", lambda w: np.roll(w, 1, 0)), None
        yield f"block {i} QKV 3% noise", f"block {i}: attention", tensor(b + "attn_qkv.weight", noise(0.03)), None
        yield f"block {i} output bias lost", f"block {i}: attention output", tensor(b + "attn_out.bias", np.zeros_like), None
        yield f"block {i} norm 2 bias lost", f"block {i}: norm before MLP", tensor(b + "ln2.bias", np.zeros_like), None
        yield f"block {i} MLP 3% noise", f"block {i}: MLP in", tensor(b + "ffn_up.weight", noise(0.03)), None
        yield f"block {i} MLP rows shifted", f"block {i}: MLP out", tensor(b + "ffn_down.weight", lambda w: np.roll(w, 1, 0)), None
    for i in (1, 2):
        d = f"v.deepstack.{i}."
        yield f"deepstack {i} norm bias lost", f"deepstack {i}: norm", tensor(d + "norm.bias", np.zeros_like), None
        yield f"deepstack {i} 3% noise", f"deepstack {i}: in", tensor(d + "fc1.weight", noise(0.03)), None
        yield f"deepstack {i} bias lost", f"deepstack {i}: out", tensor(d + "fc2.bias", np.zeros_like), None
    yield "final norm bias lost", "final norm", tensor("v.post_ln.bias", np.zeros_like), None
    yield "projector 3% noise", "projector in", tensor("mm.0.weight", noise(0.03)), None
    yield "projector bias lost", "projector out", tensor("mm.2.bias", np.zeros_like), None


def prepare(seed, kind, family):
    name = {"smolvlm": "model", "qwen3vl": "qwen"}[family]
    model, good = RUN / f"{name}-{seed}", RUN / f"{name}-{seed}-{kind}.gguf"
    if not model.exists():
        tiny_model.make(model, seed, family)
    if not good.exists():
        subprocess.run([sys.executable, str(LLAMA / "convert_hf_to_gguf.py"), str(model), "--mmproj", "--outtype", kind,
                        "--outfile", str(good)], check=True, capture_output=True,
                       env={**os.environ, "PYTHONPATH": str(LLAMA / "gguf-py")})
    return model, good


def images(family):
    from PIL import Image
    if family == "qwen3vl":  # large enough that llama.cpp and Transformers pick the same size
        photo = Image.open(LLAMA / "tools/mtmd/test-1.jpeg").convert("RGB")
        yield "photo", np.asarray(photo.resize((400, 300)))
        yield "tall", np.asarray(photo.resize((210, 500)))
        yield "noise", np.random.default_rng(0).integers(0, 256, (300, 310, 3), np.uint8)
        return
    y, x = np.mgrid[0:220, 0:130]
    yield "photo", np.asarray(Image.open(LLAMA / "tools/mtmd/test-1.jpeg").convert("RGB").resize((200, 150)))
    yield "noise", np.random.default_rng(0).integers(0, 256, (97, 97, 3), np.uint8)
    yield "stripes", np.stack([(x * 9) % 256, (y * 5) % 256, ((x + y) * 3) % 256], -1).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0, help="which random model to test")
    p.add_argument("--type", default="f32", choices=["f32", "f16", "q8_0"], help="how the weights are stored")
    p.add_argument("--family", default="smolvlm", choices=["smolvlm", "qwen3vl"])
    p.add_argument("--flash", action="store_true", help="use flash attention")
    a = p.parse_args()
    seed = f"{a.family}-{a.seed}-{a.type}"
    MODEL, GOOD = prepare(a.seed, a.type, a.family)
    flags = ("--flash",) if a.flash else ()
    LIMIT = vd.LIMIT
    ref, pictures, n = vd.open_reference(MODEL), dict(images(a.family)), 4
    old = list(qwen_faults(n) if a.family == "qwen3vl" else faults(n))
    n_old = len(old)
    cases = old + (list(new_faults(n)) if a.family == "smolvlm" else [])
    tmp = RUN / f"faults-{seed}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    def files():
        for k, (_, _, edit, _) in enumerate(cases):
            if edit:
                shutil.copy(GOOD, tmp / f"{k}.gguf")
                reader = gguf.GGUFReader(tmp / f"{k}.gguf", "r+")
                edit(reader)
                reader.data.flush()
    files()

    def check(job):
        k, name = job
        img = pictures[name]
        path, flag = GOOD, ()
        if k >= 0:
            path = tmp / f"{k}.gguf" if cases[k][2] else GOOD
            flag = ("--break", cases[k][3]) if cases[k][3] else ()
        work = tmp / f"w{k}-{name}"
        rows = vd.compare(ref, ref.like_file(path), img, vd.record_llama(RECORDER, path, img, work, (*flags, *flag), ALL))
        shutil.rmtree(work)  # about 17 MB each
        return k, name, rows, vd.first_bad(rows, LIMIT)

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(check, [(k, name) for k in range(-1, len(cases)) for name in pictures]))

    extra = 0  # broken runs where a step other than the broken one was flagged too
    wrong, worst_ok, weakest = 0, 0.0, float("inf")
    for k, name, rows, bad in results:
        got = bad.step if bad else None
        want = cases[k][1] if k >= 0 else None
        if k < 0:
            worst_ok = max(worst_ok, max(r.error for r in rows))
            loss = max(r.loss for r in rows)
        elif got == want:
            weakest = min(weakest, max(r.error for r in rows if r.step == want))
        extra += k >= 0 and len({r.step for r in rows if r.error > LIMIT}) > 1
        if got != want:
            wrong += 1
            print(f"WRONG  {name}: {cases[k][0] if k >= 0 else 'healthy'}: expected {want}, got {got}")
    broken = sum(k >= 0 for k, *_ in results)
    new = [bad.step == cases[k][1] if bad else False for k, _, _, bad in results if k >= n_old]
    if new:
        print(f"model {seed}: new faults named correctly: {sum(new)} of {len(new)}")
    print(f"model {seed}{' with flash attention' if a.flash else ''}: {len(results) - broken} healthy runs, {broken} broken runs ({len(cases)} faults), {wrong} wrong answers")
    print(f"broken runs that also flagged another step: {extra}")
    print(f"largest compression loss at one step of a healthy run: {loss:.1e}")
    print(f"largest error in a healthy run {worst_ok:.1e}, smallest error at a correctly named step {weakest:.1e}, limit {LIMIT}")

    # A Transformers bug this tool ran into (transformers#41190): some Transformers versions shift image positions.
    img = pictures["photo"]
    got = vd.record_llama(RECORDER, GOOD, img, tmp / "real", tiles=ALL)
    installed = vd.open_reference(MODEL, as_installed=True)
    bad = vd.first_bad(vd.compare(installed, installed.like_file(GOOD), img, got), LIMIT)

    # Our step-by-step run must be the same thing as the model's own forward pass.
    import torch
    from PIL import Image
    px = installed.prepare(img)
    with torch.no_grad():
        if a.family == "qwen3vl":
            size = installed.settings["size"]
            data = installed.processor(Image.fromarray(img), return_tensors="pt",
                                       min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
            main_out, deep = installed.model.visual(data["pixel_values"], data["image_grid_thw"])
            ours = installed.run(px[0])
            gap = max(vd.difference(w.numpy(), ours[k]) for k, w in
                      {"output": main_out, "deepstack-1": deep[0], "deepstack-2": deep[1]}.items())
        else:
            want = installed.model.get_image_features(torch.from_numpy(np.stack(px))[None]).numpy()
            gap = max(vd.difference(w, installed.run(p)["output"]) for w, p in zip(want, px))
    print(f"step-by-step run against Transformers' own forward pass: {gap:.1e}")
    wrong += gap > 1e-5
    print("installed Transformers, uncorrected:", bad.step if bad else "agrees (bug not present in this version)")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
