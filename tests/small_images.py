"""Does Qwen3-VL answer small images better at the size its own settings ask for?

Plan, fixed before the first run:
- 60 small images (all under 65,536 pixels) with random text: 20 number strips, 20 word buttons, 20 mini receipts.
- 12 larger images as a control. There both settings give the same size, so the answers must be identical.
- Two arms, same files and prompts, temperature 0: llama.cpp's default, and --image-min-tokens 64, which is the
  65,536 pixels in the model's own settings.
- Needs Windows (for the Arial font) and both files from ggml-org/Qwen3-VL-2B-Instruct-GGUF in models/Qwen3-VL-2B.
- Usage: python tests/small_images.py path/to/llama-mtmd-cli.exe [--hard]
- Score: exact match, ignoring case, spaces and punctuation. Compared image by image with a two-sided sign test.

Result of the first run: every answer was right in both arms, so it could not show a difference. --hard is one
follow-up with much smaller text, also fixed before running it: 20 number strips and 20 mini receipts.
"""
import json
import math
import random
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MODEL, OUT = ROOT / "models/Qwen3-VL-2B", ROOT / "run/small-images"
CLI = str(Path(sys.argv[1]).resolve()) if len(sys.argv) > 1 else ""
ARMS = {"default": [], "own setting": ["--image-min-tokens", "64"]}
WORDS = ("Archive Balance Cancel Deliver Export Forward Gallery History Install Journal Keyboard Library Message "
         "Network Options Payment Quality Refresh Settings Transfer Upgrade Verify Warranty Update Search").split()


def draw(size, lines, font_size, bg="white", fg="black"):
    img = Image.new("RGB", size, bg)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", font_size)
    d = ImageDraw.Draw(img)
    step = size[1] / len(lines)
    for i, line in enumerate(lines):
        d.text((8, step * (i + 0.5)), line, fg, font, anchor="lm")
    return img


def hard_cases():
    r = random.Random(4052)
    number = lambda n: "".join(r.choice("0123456789") for _ in range(n))
    for i in range(20):
        t = number(7)
        yield f"tiny-strip-{i}", draw((60, 16), [t], 9), "What number is written in this image? Reply with the number only.", t
    for i in range(20):
        a, b, c = (f"{r.randint(10, 999)}.{number(2)}" for _ in range(3))
        yield (f"tiny-receipt-{i}", draw((110, 48), [f"Subtotal: {a}", f"Tax: {b}", f"Total due: {c}"], 9),
               "What is the total due? Reply with the amount only.", c)


def cases():
    r = random.Random(2026)
    number = lambda n: "".join(r.choice("0123456789") for _ in range(n))
    for i in range(20):
        t = number(7)
        yield f"strip-{i}", draw((120, 28), [t], 18), "What number is written in this image? Reply with the number only.", t
    for i in range(20):
        t = r.choice(WORDS) + " " + r.choice(WORDS)
        yield f"button-{i}", draw((160, 32), [t], 15, "#2563eb", "white"), "What text is written in this image? Reply with the text only.", t
    for i in range(20):
        a, b, c = (f"{r.randint(10, 999)}.{number(2)}" for _ in range(3))
        yield (f"receipt-{i}", draw((170, 84), [f"Subtotal: {a}", f"Tax: {b}", f"Total due: {c}"], 13),
               "What is the total due? Reply with the amount only.", c)
    for i in range(12):
        t = number(7)
        yield f"control-{i}", draw((480, 200), [t], 60), "What number is written in this image? Reply with the number only.", t


def ask(arm, image, prompt):
    run = subprocess.run([CLI, "-m", str(MODEL / "Qwen3-VL-2B-Instruct-Q8_0.gguf"),
                          "--mmproj", str(MODEL / "mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf"), "--image", str(image),
                          "-p", prompt, "--temp", "0", "-n", "32", "-c", "2048", "-t", "5", "--no-warmup", *ARMS[arm]],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if run.returncode != 0:
        raise RuntimeError(run.stderr[-800:])
    return run.stdout.strip(), run.stderr


def plain(s):
    return re.sub(r"[^a-z0-9.]", "", s.lower()).strip(".")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hard, todo = "--hard" in sys.argv, []
    for name, img, prompt, want in hard_cases() if hard else cases():
        img.save(OUT / f"{name}.png")
        todo.append((name, prompt, want))
    if "--draw" in sys.argv:
        return
    if "--try" in sys.argv:  # one control image, only to see that the command works
        t = time.time()
        text, log = ask("default", OUT / "control-0.png", todo[60][1])
        print(repr(text), "expected", todo[60][2], f"{time.time() - t:.1f} s")
        print("\n".join(l for l in log.splitlines() if re.search(r"token|image", l))[-1500:])
        return
    jobs = [(arm, *t) for t in todo for arm in ARMS]
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(lambda j: ask(j[0], OUT / f"{j[1]}.png", j[2])[0], jobs))
    results = {}
    for (arm, name, _, want), text in zip(jobs, got):
        results.setdefault(name, {"want": want})[arm] = text
    (OUT / ("results-hard.json" if hard else "results.json")).write_text(json.dumps(results, indent=1), encoding="utf-8")
    for kind in ("tiny-strip", "tiny-receipt") if hard else ("strip", "button", "receipt", "control"):
        group = [r for n, r in results.items() if n.startswith(kind)]
        print(kind, len(group), {arm: sum(plain(r[arm]) == plain(r["want"]) for r in group) for arm in ARMS})
    small = [r for n, r in results.items() if not n.startswith("control")]
    ok = [tuple(plain(r[arm]) == plain(r["want"]) for arm in ARMS) for r in small]
    better, worse = ok.count((False, True)), ok.count((True, False))
    n = better + worse
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(better, worse) + 1)) / 2 ** n) if n else 1.0
    print(f"small images fixed by the model's own setting: {better}, broken by it: {worse}, sign test p = {p:.2g}")
    if hard:
        return
    same = all(r["default"] == r["own setting"] for n, r in results.items() if n.startswith("control"))
    print("control answers identical in both arms:", same)


if __name__ == "__main__":
    main()
