"""Run mmproj_diff.py as a user would and check its exit code, also for damage too small to move any step over the limit."""
import shutil
import subprocess
import sys

import test_faults as tf
from PIL import Image

NAME = "v.blk.2.ffn_up.weight"


def main():
    model, good = tf.prepare(0, "f32", "smolvlm")
    work = tf.RUN / "exit-code"
    work.mkdir(exist_ok=True)
    photo, broken = work / "photo.png", work / "broken.gguf"
    Image.fromarray(dict(tf.images("smolvlm"))["photo"]).save(photo)
    shutil.copy(good, broken)
    reader = tf.gguf.GGUFReader(broken, "r+")
    tf.tensor(NAME, tf.noise(0.0005))(reader)
    reader.data.flush()
    del reader

    wrong = 0
    for file, code, listed in ((good, 0, False), (broken, 1, True)):
        run = subprocess.run([sys.executable, str(tf.ROOT / "mmproj_diff.py"), str(model), str(file), str(photo),
                              "--work", str(work / "last")], capture_output=True, text=True)
        # Both files must pass every step, so only the weight check can tell them apart.
        right = run.returncode == code and (NAME in run.stdout) == listed and "steps agree" in run.stdout
        wrong += not right
        print(f"{'ok' if right else 'WRONG'}  {file.name}: exit code {run.returncode}, expected {code}")
        if not right:
            print(run.stdout, run.stderr)
    shutil.rmtree(work)
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
