"""Test group 4: edge-case images through the Python API (Scanner.run)."""
import io, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from common_d import DATA, SAMPLES, Writer, cer, norm, check_invariants, summary, load_scanner, run_timed

s = load_scanner()
out = Writer("agentD_edge.jsonl")
EDGE = os.path.join(DATA, "synth_edge")
os.makedirs(EDGE, exist_ok=True)
receipt = Image.open(os.path.join(SAMPLES, "printed_receipt.png")).convert("RGB")
RECEIPT_GT = "CITY CLINIC PHARMACY\nPARACETAMOL 500 MG\nTOTAL 12.50"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def text_img(lines, font=FONT, size=48, bg="white", fg="black", w=None, mode="RGB"):
    f = ImageFont.truetype(font, size)
    W = w or max(int(f.getlength(t)) for t in lines) + 120
    im = Image.new(mode, (W, 80 + int(size * 1.6) * len(lines)), bg)
    d = ImageDraw.Draw(im)
    for i, t in enumerate(lines):
        d.text((60, 40 + int(size * 1.6) * i), t, font=f, fill=fg)
    return im


cases = []
cases.append(("blank_white_1000x1400", Image.new("RGB", (1000, 1400), "white"), "", "no text, no crash"))
cases.append(("all_black_1000x1400", Image.new("RGB", (1000, 1400), "black"), "", "no text, no crash"))
cases.append(("1x1", Image.new("RGB", (1, 1), "white"), "", "no crash (empty result or clear error)"))
cases.append(("15x15", Image.new("RGB", (15, 15), "white"), "", "no crash"))
cases.append(("16x16_text_like", Image.fromarray((np.random.default_rng(0).random((16, 16, 3)) * 255).astype(np.uint8)), "", "no crash"))
strip = Image.new("RGB", (12000, 20), "white")
ImageDraw.Draw(strip).text((10, 2), "THIS IS A VERY WIDE STRIP " * 20, font=ImageFont.truetype(FONT, 14), fill="black")
cases.append(("wide_strip_12000x20", strip, None, "no crash"))
cases.append(("mode_L", receipt.convert("L"), RECEIPT_GT, "same as RGB"))
cases.append(("mode_LA", receipt.convert("LA"), RECEIPT_GT, "same as RGB"))
rgba = Image.new("RGBA", receipt.size, (0, 0, 0, 0))  # transparent background, black text
g = np.asarray(receipt.convert("L"))
a = np.zeros((*g.shape, 4), np.uint8)
a[..., 3] = 255 - g  # ink opaque, paper transparent (colour under transparency = black)
rgba = Image.fromarray(a, "RGBA")
cases.append(("RGBA_transparent_bg", rgba, RECEIPT_GT, "transparent -> white, same text"))
cases.append(("mode_P", receipt.convert("P", palette=Image.ADAPTIVE, colors=16), RECEIPT_GT, "same as RGB"))
cases.append(("mode_CMYK", receipt.convert("CMYK"), RECEIPT_GT, "same as RGB"))
i16 = Image.fromarray((np.asarray(receipt.convert("L")).astype(np.uint16) * 257), "I;16")
cases.append(("mode_I16", i16, RECEIPT_GT, "scaled to 8 bit, same text"))
cases.append(("mode_1_bilevel", receipt.convert("1"), RECEIPT_GT, "same text"))
cases.append(("mode_F_float", Image.fromarray(np.asarray(receipt.convert("L")).astype(np.float32) / 255.0, "F"), RECEIPT_GT, "scaled, same text"))


# EXIF orientation: store the receipt rotated so that the EXIF tag says how to show it
def exif_jpeg(tag):
    # orientation 6: the viewer rotates 90 CW to display; the stored pixels are the upright image rotated 90 CCW
    stored = receipt.rotate(90 if tag == 6 else -90, expand=True)
    ex = Image.Exif()
    ex[0x0112] = tag
    b = io.BytesIO()
    stored.save(b, "JPEG", quality=95, exif=ex.tobytes())
    with open(os.path.join(EDGE, f"receipt_exif{tag}.jpg"), "wb") as fh:
        fh.write(b.getvalue())
    return Image.open(io.BytesIO(b.getvalue()))


for tag in (6, 8):
    raw = exif_jpeg(tag)
    cases.append((f"exif{tag}_raw_no_transpose", raw.copy(), RECEIPT_GT, "README: caller applies EXIF; model may still turn it"))
    cases.append((f"exif{tag}_transposed", ImageOps.exif_transpose(raw), RECEIPT_GT, "same as upright"))

# animated GIF (2 frames: receipt then blank)
b = io.BytesIO()
receipt.convert("P").save(b, "GIF", save_all=True, append_images=[Image.new("P", receipt.size, 255)], duration=200, loop=0)
with open(os.path.join(EDGE, "animated.gif"), "wb") as fh:
    fh.write(b.getvalue())
gif = Image.open(io.BytesIO(b.getvalue()))
cases.append(("animated_gif_frame0", gif, RECEIPT_GT, "first frame read"))
cases.append(("numbers_only", text_img(["120/80", "3.14159  2.5  0.5", "07946 012345", "12/03/2026"]),
              "120/80\n3.14159 2.5 0.5\n07946 012345\n12/03/2026", "numbers read; has_numbers True; printed -> confirm False"))
cases.append(("hindi", text_img(["नमस्ते दुनिया", "दवा 500 मिलीग्राम"], font="/usr/share/fonts/truetype/freefont/FreeSans.ttf"), None, "English only: garbage but no crash"))
cases.append(("chinese", text_img(["你好世界", "每天两次 500 毫克"], font="/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"), None, "English only: no crash"))
cases.append(("arabic", text_img(["مرحبا بالعالم", "دواء 500 ملغ"], font="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), None, "English only: no crash"))
cases.append(("tiny_text_8px", text_img(["Metformin 500 mg twice daily", "Review in 2 weeks"], size=8), "Metformin 500 mg twice daily\nReview in 2 weeks", "may fail"))
cases.append(("huge_text_400px", text_img(["Dose 5 mg"], size=400), "Dose 5 mg", "read"))
cases.append(("colored_text_on_color", text_img(["Amlodipine 5 mg daily", "Review in 2 weeks"], bg=(30, 60, 140), fg=(250, 220, 60)),
              "Amlodipine 5 mg daily\nReview in 2 weeks", "read"))
cases.append(("photo_noise_only", Image.fromarray((np.random.default_rng(1).random((800, 800, 3)) * 255).astype(np.uint8)), "", "little or no text"))

for name, im, gt, expect in cases:
    try:
        im.save(os.path.join(EDGE, f"{name}.png")) if im.mode not in ("CMYK", "F", "I;16") else None
    except Exception:
        pass
    t = time.perf_counter()
    try:
        r = s.run(im)
        dt = time.perf_counter() - t
        rec = {"case": name, "mode": im.mode, "size": list(im.size), "expect": expect, "ok": True, "wall": dt,
               "cer_vs_gt": cer(norm(gt, False), norm(r["text"], False)) if gt is not None else None,
               "violations": check_invariants(r), **summary(r)}
        print(name, "OK", f"{dt:.2f}s", "cer", rec["cer_vs_gt"], repr(r["text"][:80]), r["preprocessing"].get("quarter_turns"), rec["violations"][:3], flush=True)
    except Exception as e:
        dt = time.perf_counter() - t
        rec = {"case": name, "mode": im.mode, "size": list(im.size), "expect": expect, "ok": False, "wall": dt,
               "exception": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        print(name, "EXC", f"{dt:.2f}s", type(e).__name__, e, flush=True)
    out.write(rec)

# scan() helper with an EXIF-tagged file (scan applies exif_transpose itself)
from ocr_scanner import scan
import ocr_scanner.scanner as _sc
_sc._DEFAULT = s  # reuse the loaded models
for tag in (6, 8):
    t = time.perf_counter()
    try:
        text, confs = scan(os.path.join(EDGE, f"receipt_exif{tag}.jpg"))
        out.write({"case": f"scan()_exif{tag}", "ok": True, "text": text, "confidences": confs, "cer_vs_gt": cer(norm(RECEIPT_GT, False), norm(text, False)), "wall": time.perf_counter() - t})
        print("scan exif", tag, repr(text), flush=True)
    except Exception as e:
        out.write({"case": f"scan()_exif{tag}", "ok": False, "exception": repr(e), "traceback": traceback.format_exc()})
print("DONE")
