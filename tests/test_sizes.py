"""Look for real disagreements: unusual image sizes, with flash attention or 8-bit files."""
import shutil
import sys

import numpy as np
import test_faults as tf
import mmproj_diff as vd
from PIL import Image

SIZES = [(16, 16), (32, 32), (64, 64), (100, 40), (128, 128), (200, 150), (224, 224), (256, 256), (300, 200), (400, 60),
         (1000, 64), (64, 1000), (640, 480), (768, 400), (333, 777), (1280, 720), (1920, 1080), (2560, 1440)]


def main(kind, *flags):
    model, good = tf.prepare(0, kind, "qwen3vl")
    if "--file" in flags:  # another conversion of the same tiny model
        i = flags.index("--file")
        good, flags = tf.Path(flags[i + 1]), flags[:i] + flags[i + 2:]
    ref = vd.open_reference(model)
    like = ref.like_file(good)
    photo = Image.open(tf.LLAMA / "tools/mtmd/test-1.jpeg").convert("RGB")
    work = tf.RUN / f"hunt-{kind}{''.join(flags)}"
    tag = " ".join((good.stem, *flags))
    worst = vd.Row(0, "", 0, 0, 0)
    for w, h in SIZES:
        img = np.asarray(photo.resize((w, h)))
        rows = vd.compare(ref, like, img, vd.record_llama(tf.RECORDER, good, img, work, flags))
        prep, rest = rows[0], max(rows[1:], key=lambda r: r.error)
        worst = max(worst, rest, key=lambda r: r.error)
        print(f"{tag}: {w}x{h}: preparation {'same' if prep.error == 0 else prep.note or f'{prep.error:.1e}'}", flush=True)
    print(f"{tag}: worst encoder step over all sizes: {worst.error:.1e} ({worst.step})")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
