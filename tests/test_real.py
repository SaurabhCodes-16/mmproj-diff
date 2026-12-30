"""The real SmolVLM-256M-Instruct: healthy files on four images, or (with "faults") faults planted in its weights.

Put the model in models/SmolVLM-256M-Instruct first (see README), then: python tests/test_real.py q8_0 [faults]
"""
import os
import shutil
import subprocess
import sys

import test_faults as tf
import mmproj_diff as vd
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODELS = tf.ROOT / "models"
FAULTS = {  # name: (expected step, tensor, change)
    "patch bias lost": ("patch embedding", "v.patch_embd.bias", np.zeros_like),
    "positions shifted": ("position embedding", "v.position_embd.weight", lambda w: np.roll(w, 1, 0)),
    "block 5 query transposed": ("block 5: attention", "v.blk.5.attn_q.weight", lambda w: w.T.copy()),
    "block 8 MLP 3% noise": ("block 8: MLP in", "v.blk.8.ffn_up.weight", tf.noise(0.03)),
    "block 11 norm 2 bias lost": ("block 11: norm before MLP", "v.blk.11.ln2.bias", np.zeros_like),
    "final norm bias lost": ("final norm", "v.post_ln.bias", np.zeros_like),
    "projector 3% noise": ("projector", "mm.model.fc.weight", tf.noise(0.03)),
}


def pictures():
    photo = Image.open(tf.LLAMA / "tools/mtmd/test-1.jpeg").convert("RGB")
    y, x = np.mgrid[0:480, 0:640]
    scene = Image.fromarray(np.stack([x * 255 // 639, y * 255 // 479, 255 - x * 255 // 639], -1).astype(np.uint8))
    ImageDraw.Draw(scene).ellipse((200, 120, 420, 340), "white", "black", 5)
    text = Image.new("RGB", (900, 300), "white")
    for i in range(5):
        ImageDraw.Draw(text).text((20, 15 + 55 * i), f"Line {i}: invoice {7919 * (i + 3)}, total {31.7 * (i + 1):.2f}",
                                  "black", ImageFont.load_default(32))
    images = {"photo": photo, "scene": scene, "odd size": photo.resize((333, 517)), "text": text}
    return {name: np.asarray(img) for name, img in images.items()}


def convert(kind):
    good = MODELS / f"smolvlm-{kind}.gguf"
    if not good.exists():
        subprocess.run([sys.executable, str(tf.LLAMA / "convert_hf_to_gguf.py"), str(MODELS / "SmolVLM-256M-Instruct"),
                        "--mmproj", "--outtype", kind, "--outfile", str(good)], check=True, capture_output=True,
                       env={**os.environ, "PYTHONPATH": str(tf.LLAMA / "gguf-py")})
    return good


def main(kind, faults=False):
    ref, wrong = vd.open_reference(MODELS / "SmolVLM-256M-Instruct"), 0
    good = convert(kind)
    work = tf.RUN / f"real-{kind}-{faults}"
    if faults:
        img, path = pictures()["scene"], MODELS / f"broken-{kind}.gguf"
        for name, (want, tensor, change) in FAULTS.items():
            shutil.copy(good, path)
            reader = tf.gguf.GGUFReader(path, "r+")
            tf.tensor(tensor, change)(reader)
            reader.data.flush()
            del reader
            like = ref.like_file(path)
            rows = vd.compare(ref, like, img, vd.record_llama(tf.RECORDER, path, img, work, tiles=1))
            bad = [r.step for r in rows if r.error > vd.LIMIT]
            right = bad == [want] and like.wrong_weights == [tensor]
            wrong += not right
            print(f"{'ok' if right else 'WRONG':5} {kind} {name}: {bad} {like.wrong_weights}", flush=True)
        path.unlink()
    else:
        like = ref.like_file(good)
        assert not like.wrong_weights, like.wrong_weights
        for name, img in pictures().items():
            got = vd.record_llama(tf.RECORDER, good, img, work, tiles=2)
            rows = vd.compare(ref, like, img, got)
            top = max(rows, key=lambda r: r.error)
            bad = vd.first_bad(rows, vd.LIMIT)
            end = max(r.drift for r in rows if r.step == "projector")
            wrong += bad is not None
            print(f"{kind} {name} {img.shape[1]}x{img.shape[0]}: {len(got)} tiles, first bad: {bad and (bad.step, bad.tile, bad.note, f'{bad.error:.1e}')}, "
                  f"worst step {top.error:.1e} ({top.step}), compression up to {max(r.loss for r in rows):.1e}, "
                  f"final drift {end:.1e}, "
                  f"pixels {max(r.error for r in rows if r.step == 'image preparation'):.1e}", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], "faults" in sys.argv))
