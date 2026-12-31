"""Find the first vision step where llama.cpp stops agreeing with Hugging Face Transformers."""
import argparse
import copy
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RECORDER = ROOT / "build" / ("recorder.exe" if sys.platform == "win32" else "recorder")
sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))

# Healthy runs of the test models stay under 0.0007. Larger or quantized models may need a higher limit.
LIMIT = 0.002

# llama.cpp's tensor name (per block) -> the step's readable name, in the order they run.
BLOCK_STEPS = {
    "layer_inp_normed": "norm before attention",
    "kqv_out": "attention",
    "attn_out": "attention output",
    "ffn_inp": "add attention result",
    "ffn_inp_normed": "norm before MLP",
    "ffn_up_b": "MLP in",
    "ffn_act": "MLP activation",
    "ffn_out": "MLP out",
    "layer_out": "add MLP result",
}


# llama.cpp's weight name (per block) -> where Transformers keeps it.
BLOCK_WEIGHTS = {
    "ln1": "layer_norm1", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_out": "self_attn.out_proj", "ln2": "layer_norm2", "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2",
}


def round_q8(x):
    """Round like llama.cpp's Q8_0 format: every 32 numbers share one scale, stored as a 16-bit float."""
    import torch
    blocks = x.reshape(-1, 32)
    scale = blocks.abs().amax(1, keepdim=True) / 127
    ints = torch.where(scale > 0, blocks / scale, 0).round()
    return (ints * scale.half().float()).reshape(x.shape)


def allowed_error(weight: np.ndarray, kind: str) -> np.ndarray:
    """How far a stored weight may be from the original in this format, element by element."""
    if kind == "F32":
        return np.abs(weight) * 1e-6
    if kind == "F16":
        return np.abs(weight) * 1e-3 + 1e-7
    if kind == "Q8_0":  # half a rounding step, plus a little for the 16-bit scale
        largest = np.abs(weight.reshape(-1, 32)).max(1, keepdims=True)
        return np.broadcast_to(0.6 * largest / 127 + 1e-7, (largest.size, 32)).reshape(weight.shape)
    raise RuntimeError(f"weights stored as {kind} are not supported yet (only F32, F16 and Q8_0)")


class Reference:
    """The Transformers model, cut into the same steps llama.cpp reports. Each model family fills in the details."""

    def __init__(self, model_dir: Path, as_installed=False):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageTextToText

        self.torch = torch
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="eager").model.eval()
        self.wrong_weights: list[str] = []
        self.processor = AutoImageProcessor.from_pretrained(model_dir, use_fast=False)
        self.settings = json.loads((Path(model_dir) / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.as_installed = as_installed
        self.parts = self.find_parts()

    def find_parts(self):
        """The vision modules. like_file() makes its own copy of these."""
        raise NotImplementedError

    def steps(self) -> list[tuple[str, str]]:
        """(name in the recording, readable name), in the order they run."""
        raise NotImplementedError

    def weights(self):
        """(name in the GGUF file, module, tensor) for every weight."""
        raise NotImplementedError

    def prepare(self, image: np.ndarray) -> list[np.ndarray]:
        """The tiles the model sees, each as (colour, height, width), in llama.cpp's order."""
        raise NotImplementedError

    def forward(self, pixels, done) -> None:
        """Run every step on one tile, passing each result through done(name, value)."""
        raise NotImplementedError

    def split(self, got: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Adjust one recorded tile to the names in steps()."""
        return got

    def like_file(self, mmproj: Path) -> "Reference":
        """The same model with the file's own weights and rounding, so normal compression loss is not a difference.

        A weight that is further from the original than its format allows is wrong, not compressed. It keeps its
        original value here, so the step that uses it still shows up, and it is listed in wrong_weights.
        """
        import gguf
        torch, new = self.torch, copy.copy(self)
        new.parts = copy.deepcopy(self.parts)
        new.wrong_weights = []
        stored = {t.name: t for t in gguf.GGUFReader(mmproj).tensors}
        for name, module, original in new.weights():
            if name not in stored:
                raise RuntimeError(f"the file has no weight {name!r}; this model layout is not supported")
            t = stored[name]
            want, kind = original.numpy(), t.tensor_type.name
            got = np.array(gguf.quants.dequantize(t.data, t.tensor_type), np.float32)
            if got.shape != want.shape or not (np.abs(got - want) <= allowed_error(want, kind)).all():
                new.wrong_weights.append(name)
            else:
                original.copy_(torch.from_numpy(got))
            if kind == "Q8_0":  # llama.cpp's CPU code then rounds the layer's input too
                module.register_forward_pre_hook(lambda _m, i: (round_q8(i[0]),))
        return new

    def run(self, pixels: np.ndarray, given: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        """Run every step on one tile.

        Normally each step continues from the previous one. With `given`, each step starts from the matching result
        in `given` instead, so its output shows what that step alone should have produced.
        """
        out: dict[str, np.ndarray] = {}

        def done(name, value):
            out[name] = value.numpy()
            return self.torch.from_numpy(given[name].copy()).reshape(value.shape) if given else value

        with self.torch.no_grad():
            self.forward(self.torch.from_numpy(pixels.copy()), done)
        return out


def module_weights(names: dict):
    for name, module in names.items():
        for part, p in module.named_parameters():
            yield f"{name}.{part}", module, p.data


class SmolVLM(Reference):
    """SmolVLM and Idefics3."""

    noted = False

    def find_parts(self):
        return {"vision": self.model.vision_model, "connector": self.model.connector}

    def steps(self):
        out = [("pixels", "image preparation"), ("patch_bias", "patch embedding"), ("pos_embed", "position embedding")]
        for i in range(len(self.parts["vision"].encoder.layers)):
            out += [(f"{k}-{i}", f"block {i}: {v}") for k, v in BLOCK_STEPS.items()]
        return out + [("norm_b", "final norm"), ("pixel_shuffle", "pixel shuffle"), ("output", "projector")]

    def weights(self):
        vision = self.parts["vision"]
        names = {"v.patch_embd": vision.embeddings.patch_embedding, "v.post_ln": vision.post_layernorm,
                 "v.position_embd": vision.embeddings.position_embedding,
                 "mm.model.fc": self.parts["connector"].modality_projection.proj}
        for i, block in enumerate(vision.encoder.layers):
            names |= {f"v.blk.{i}.{k}": block.get_submodule(v) for k, v in BLOCK_WEIGHTS.items()}
        return module_weights(names)

    def prepare(self, image):
        from PIL import Image
        tiles = self.processor(Image.fromarray(image), return_tensors="pt")["pixel_values"][0].numpy()
        return [tiles[-1], *tiles[:-1]]  # Transformers puts the overview last, llama.cpp first

    def positions(self, pixels):
        """What gets added to each patch.

        Some Transformers versions shift these (huggingface/transformers#41190). Unless as_installed is set they
        are corrected, so that a broken reference does not hide faults in llama.cpp.
        """
        torch, emb = self.torch, self.parts["vision"].embeddings
        right = emb.position_embedding.weight
        side = pixels.shape[-1] // emb.patch_size
        if side * side != emb.num_positions or pixels.shape[-1] != pixels.shape[-2]:
            raise RuntimeError("only full-size tiles are supported")
        ids = []
        hook = emb.position_embedding.register_forward_pre_hook(lambda _m, i: ids.append(i[0]))
        emb(pixel_values=pixels, patch_attention_mask=torch.ones(1, side, side, dtype=torch.bool))
        hook.remove()
        installed = right[ids[0][0]]
        if self.as_installed:
            return installed
        if not torch.equal(installed, right) and not SmolVLM.noted:
            SmolVLM.noted = True
            print("note: this Transformers version misplaces image patches (transformers#41190); "
                  "comparing against corrected positions", file=sys.stderr)
        return right

    def forward(self, pixels, done):
        torch, vision, connector = self.torch, self.parts["vision"], self.parts["connector"]
        px = pixels[None]
        x = done("patch_bias", vision.embeddings.patch_embedding(px).flatten(2).transpose(1, 2))
        x = done("pos_embed", x + self.positions(px))
        for i, block in enumerate(vision.encoder.layers):
            h = done(f"layer_inp_normed-{i}", block.layer_norm1(x))
            attn, mlp = block.self_attn, block.mlp
            q, k, v = (p(h).unflatten(-1, (attn.num_heads, -1)).transpose(1, 2)
                       for p in (attn.q_proj, attn.k_proj, attn.v_proj))
            weights = torch.softmax(q @ k.transpose(2, 3) * attn.scale, -1)
            h = done(f"kqv_out-{i}", (weights @ v).transpose(1, 2).flatten(2))
            h = done(f"attn_out-{i}", attn.out_proj(h))
            x = done(f"ffn_inp-{i}", x + h)
            h = done(f"ffn_inp_normed-{i}", block.layer_norm2(x))
            h = done(f"ffn_up_b-{i}", mlp.fc1(h))
            h = done(f"ffn_act-{i}", mlp.activation_fn(h))
            h = done(f"ffn_out-{i}", mlp.fc2(h))
            x = done(f"layer_out-{i}", x + h)
        x = done("norm_b", vision.post_layernorm(x))
        x = done("pixel_shuffle", connector.pixel_shuffle(x, connector.scale_factor))
        done("output", connector.modality_projection(x))


class Qwen3VL(Reference):
    """Qwen3-VL. "Deepstack" steps feed a few middle blocks straight to the language model."""

    def find_parts(self):
        return {"vision": self.model.visual}

    def steps(self):
        vision = self.parts["vision"]
        out = [("pixels", "image preparation"), ("patch_bias", "patch embedding"), ("pos_embed", "position embedding")]
        for i in range(len(vision.blocks)):
            out += [(f"{k}-{i}", f"block {i}: {v}") for k, v in BLOCK_STEPS.items()]
            if i in vision.deepstack_visual_indexes:
                out += [(f"norm_b-{i}", f"deepstack {i}: norm"), (f"2nd_ffn_up_b-{i}", f"deepstack {i}: in"),
                        (f"2nd_ffn_act-{i}", f"deepstack {i}: activation"), (f"deepstack-{i}", f"deepstack {i}: out")]
        return out + [(f"norm_b-{len(vision.blocks)}", "final norm"), ("ffn_up_b", "projector in"),
                      ("ffn_act", "projector activation"), ("output", "projector out")]

    def weights(self):
        vision = self.parts["vision"]
        proj = vision.patch_embed.proj  # one 3D convolution here, two 2D ones in the file
        yield "v.patch_embd.weight", proj, proj.weight.data[:, :, 0]
        yield "v.patch_embd.weight.1", proj, proj.weight.data[:, :, 1]
        yield "v.patch_embd.bias", proj, proj.bias.data
        names = {"v.position_embd": vision.pos_embed, "v.post_ln": vision.merger.norm,
                 "mm.0": vision.merger.linear_fc1, "mm.2": vision.merger.linear_fc2}
        for i, block in enumerate(vision.blocks):
            names |= {f"v.blk.{i}.{k}": block.get_submodule(v) for k, v in {
                "ln1": "norm1", "attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ln2": "norm2",
                "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2"}.items()}
        for i, merger in zip(vision.deepstack_visual_indexes, vision.deepstack_merger_list):
            names |= {f"v.deepstack.{i}.norm": merger.norm, f"v.deepstack.{i}.fc1": merger.linear_fc1,
                      f"v.deepstack.{i}.fc2": merger.linear_fc2}
        yield from module_weights(names)

    def prepare(self, image):
        from PIL import Image
        size = self.settings["size"]  # passed by hand, since some Transformers versions ignore it in this processor
        data = self.processor(Image.fromarray(image), return_tensors="pt",
                              min_pixels=size["shortest_edge"], max_pixels=size["longest_edge"])
        (_, rows, cols), p = data["image_grid_thw"][0].tolist(), self.parts["vision"].patch_size
        # Undo the patch order: 2x2 groups of patches, each stored as colour, frame, height, width.
        x = data["pixel_values"].reshape(rows // 2, cols // 2, 2, 2, 3, 2, p, p)
        assert self.torch.equal(x[:, :, :, :, :, 0], x[:, :, :, :, :, 1])  # a still image is the same frame twice
        x = x[:, :, :, :, :, 0].permute(4, 0, 2, 5, 1, 3, 6)
        return [x.reshape(3, rows * p, cols * p).numpy()]

    def split(self, got):
        # llama.cpp appends the deepstack results to the right of the main one
        if "output" not in got:
            return got
        vision, out = self.parts["vision"], got["output"]
        names = ["output"] + [f"deepstack-{i}" for i in vision.deepstack_visual_indexes]
        return got | dict(zip(names, np.split(out, len(names), -1)))

    def forward(self, pixels, done):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
        torch, vision = self.torch, self.parts["vision"]
        p = vision.patch_size
        rows, cols = pixels.shape[1] // p, pixels.shape[2] // p
        grid = torch.tensor([[1, rows, cols]])
        x = pixels.reshape(3, rows // 2, 2, p, cols // 2, 2, p).permute(1, 4, 2, 5, 0, 3, 6).reshape(-1, 3, 1, p, p)
        x = done("patch_bias", vision.patch_embed(x.expand(-1, 3, 2, p, p).reshape(len(x), -1)))
        x = done("pos_embed", x + vision.fast_pos_embed_interpolate(grid))
        angles = vision.rot_pos_emb(grid)
        angles = torch.cat((angles, angles), -1)

        def merge(merger, x, norm, up, act, out):
            size = merger.hidden_size
            x = done(norm, merger.norm(x.reshape(-1, size) if merger.use_postshuffle_norm else x))
            x = done(up, merger.linear_fc1(x.reshape(-1, size)))
            done(out, merger.linear_fc2(done(act, merger.act_fn(x))))

        for i, block in enumerate(vision.blocks):
            attn, mlp = block.attn, block.mlp
            h = done(f"layer_inp_normed-{i}", block.norm1(x))
            q, k, v = attn.qkv(h).reshape(len(h), 3, attn.num_heads, -1).unbind(1)
            q, k = apply_rotary_pos_emb_vision(q, k, angles.cos(), angles.sin())
            q, k, v = (t.transpose(0, 1) for t in (q, k, v))
            weights = torch.softmax(q @ k.transpose(1, 2) * attn.scaling, -1)
            h = done(f"kqv_out-{i}", (weights @ v).transpose(0, 1).flatten(1))
            h = done(f"attn_out-{i}", attn.proj(h))
            x = done(f"ffn_inp-{i}", x + h)
            h = done(f"ffn_inp_normed-{i}", block.norm2(x))
            h = done(f"ffn_up_b-{i}", mlp.linear_fc1(h))
            h = done(f"ffn_act-{i}", mlp.act_fn(h))
            h = done(f"ffn_out-{i}", mlp.linear_fc2(h))
            x = done(f"layer_out-{i}", x + h)
            if i in vision.deepstack_visual_indexes:
                merge(vision.deepstack_merger_list[vision.deepstack_visual_indexes.index(i)], x,
                      f"norm_b-{i}", f"2nd_ffn_up_b-{i}", f"2nd_ffn_act-{i}", f"deepstack-{i}")
        merge(vision.merger, x, f"norm_b-{len(vision.blocks)}", "ffn_up_b", "ffn_act", "output")


FAMILIES = {"idefics3": SmolVLM, "smolvlm": SmolVLM, "qwen3_vl": Qwen3VL}


def open_reference(model_dir: Path, as_installed=False) -> Reference:
    kind = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))["model_type"]
    if kind not in FAMILIES:
        raise RuntimeError(f"model type {kind!r} is not supported yet (only {', '.join(FAMILIES)})")
    return FAMILIES[kind](model_dir, as_installed)


def record_llama(recorder: Path, mmproj: Path, image: np.ndarray, work: Path, extra=(), tiles=2) -> list[dict[str, np.ndarray]]:
    """Run llama.cpp's own vision code through the recorder and load what it wrote."""
    work.mkdir(parents=True, exist_ok=True)
    raw = work / "image.rgb"
    raw.write_bytes(image.tobytes())
    h, w, _ = image.shape
    run = subprocess.run([str(recorder), str(mmproj), str(raw), str(w), str(h), str(work), str(tiles), *extra],
                         capture_output=True, text=True, timeout=600)
    if run.returncode != 0:
        raise RuntimeError(f"recorder failed ({run.returncode}):\n{run.stderr[-1500:]}")
    tiles: list[dict[str, np.ndarray]] = []
    data = np.fromfile(work / "data.f32", np.float32)
    for line in (work / "index.jsonl").read_text().splitlines():
        e = json.loads(line)
        while len(tiles) <= e["tile"]:
            tiles.append({})
        # ggml lists the fastest-moving dimension first, NumPy last.
        tiles[e["tile"]][e["name"]] = data[e["offset"]:e["offset"] + int(np.prod(e["shape"]))].reshape(e["shape"][::-1])
    return tiles


@dataclass
class Row:
    tile: int
    step: str
    error: float  # this step alone, given llama.cpp's own input, weights and rounding
    loss: float  # what this step loses because the file is compressed, which is not a bug
    drift: float  # everything up to here, compared with a full run of the original model
    note: str = ""


def difference(want: np.ndarray, got: np.ndarray) -> float:
    """Size of the difference divided by the size of the expected result."""
    x, y = want.ravel().astype(np.float64), got.ravel().astype(np.float64)
    err = float(np.linalg.norm(y - x) / max(np.linalg.norm(x), 1e-12))
    return err if np.isfinite(err) else float("inf")


def compare(ref: Reference, like: Reference, image: np.ndarray, got: list[dict[str, np.ndarray]]) -> list[Row]:
    """`ref` is the original model and `like` is ref.like_file(...) for the file llama.cpp ran."""
    tiles, inf = ref.prepare(image), float("inf")
    if len(tiles) != len(got):
        return [Row(0, "image preparation", inf, 0, inf, f"{len(tiles)} tiles expected, llama.cpp made {len(got)}")]
    named = ref.steps()
    rows = []
    for t, (px, g) in enumerate(zip(tiles, got)):
        g, seen, note = ref.split(g), g["pixels"], ""
        if px.shape != seen.shape:
            note = f"size {px.shape[2]}x{px.shape[1]} expected, got {seen.shape[2]}x{seen.shape[1]}"
        err = inf if note else difference(px, seen)
        rows.append(Row(t, named[0][1], err, 0, err, note))
        if len(g) == 1:
            continue  # encoder steps are recorded for the first few tiles only
        missing = [name for name, _ in named if name not in g]
        if missing:
            raise RuntimeError(f"llama.cpp did not report {missing[0]!r}; this model layout is not supported")
        # If the sizes differ there is no full run to compare with, but each step can still be checked alone.
        full, alone, exact = None if note else ref.run(px), like.run(seen, given=g), ref.run(seen, given=g)
        rows += [Row(t, step, difference(alone[name], g[name]), difference(exact[name], alone[name]),
                     difference(full[name], g[name]) if full else inf)
                 for name, step in named[1:]]
    order = {step: i for i, (_, step) in enumerate(named)}
    return sorted(rows, key=lambda r: order[r.step])


def first_bad(rows: list[Row], limit: float) -> Row | None:
    """Rows run step by step, so the first one over the limit is where things went wrong."""
    return next((r for r in rows if r.error > limit), None)


def report(rows: list[Row], limit: float, everything=False) -> None:
    """Print one line per step: all of them, or only the bad ones and the step before each."""
    steps = [max((r for r in rows if r.step == s), key=lambda r: r.error) for s in dict.fromkeys(r.step for r in rows)]
    bad = [i for i, r in enumerate(steps) if r.error > limit]
    show = range(len(steps)) if everything else sorted({j for i in bad for j in (i - 1, i) if j >= 0})
    if show:
        print("       mismatch  compression  total drift")
    last = -1

    def count(n):
        return f"{n} step" if n == 1 else f"{n} steps"

    for i in show:
        r = steps[i]
        if i > last + 1:
            print(f"       ... {count(i - last - 1)} ok")
        print(f"{'BAD' if i in bad else 'ok':>4}  {r.error:9.1e}  {r.loss:11.1e}  {r.drift:11.1e}  {r.step}  {r.note}".rstrip())
        last = i
    if show and last < len(steps) - 1:
        print(f"       ... {count(len(steps) - 1 - last)} ok")
    if not bad:
        print(f"All {len(steps)} steps agree. Largest mismatch: {max(r.error for r in steps):.1e} (limit {limit})")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="Transformers model folder")
    p.add_argument("mmproj", type=Path, help="llama.cpp mmproj GGUF file")
    p.add_argument("image", type=Path)
    p.add_argument("--recorder", type=Path, default=RECORDER)
    p.add_argument("--work", type=Path, default=ROOT / "run/last", help="where to keep the recording")
    p.add_argument("--limit", type=float, default=LIMIT, help=f"largest mismatch that is fine (default {LIMIT})")
    p.add_argument("--all", action="store_true", help="print every step")
    p.add_argument("--flash", action="store_true", help="use llama.cpp's flash attention")
    p.add_argument("--as-installed", action="store_true", help="do not correct known Transformers bugs")
    p.add_argument("--tiles", type=int, default=2, help="how many tiles to run through the encoder (default 2)")
    a = p.parse_args()
    if not a.recorder.exists():
        p.error(f"{a.recorder} not found, build it first (see README)")
    from PIL import Image
    image = np.asarray(Image.open(a.image).convert("RGB"))
    got = record_llama(a.recorder, a.mmproj, image, a.work, ("--flash",) if a.flash else (), a.tiles)
    ref = open_reference(a.model, a.as_installed)
    like = ref.like_file(a.mmproj)
    rows = compare(ref, like, image, got)
    if len(got) > a.tiles:
        print(f"The image became {len(got)} tiles. All were prepared, {a.tiles} went through the encoder (see --tiles).\n")
    report(rows, a.limit, a.all)
    if like.wrong_weights:
        print("\nWrong weights in the file:", ", ".join(like.wrong_weights))
    bad = first_bad(rows, a.limit)
    if bad:
        print(f"\nFirst bad step: {bad.step} (tile {bad.tile})")
    return 1 if bad or like.wrong_weights else 0


if __name__ == "__main__":
    sys.exit(main())
