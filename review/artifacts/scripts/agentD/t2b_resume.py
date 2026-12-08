"""Test groups 2 and 3: orientation (quarter turns, small angles +/- deskew) and photo/degradation robustness."""
import io, json, os, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from common_d import DATA, SAMPLES, Writer, cer, wer, norm, word_recall, check_invariants, summary, load_scanner, run_timed

rng = np.random.default_rng(1234)
s = load_scanner()
out = Writer("agentD_orient_robust_part2.jsonl")
only = set(sys.argv[1:])  # optional: "orient" / "robust"

# ---------- clean pages ----------
pages = []  # (name, PIL RGB image, gt_text or None (ordered), gt_words or None)
for i in (0, 15):
    m = [x for x in json.load(open(os.path.join(DATA, "funsd", "meta.json"))) if x["row_idx"] == i][0]
    pages.append((f"funsd_{i}", Image.open(os.path.join(DATA, "funsd", m["file"])).convert("RGB"), None, m["gt"]))
for m in [x for x in json.load(open(os.path.join(DATA, "sroie", "meta.json"))) if x["row_idx"] in (0, 120)]:
    words = [w for t in m["gt"] for w in t.split()]
    pages.append((f"sroie_{m['row_idx']}", Image.open(os.path.join(DATA, "sroie", m["file"])).convert("RGB"), "\n".join(m["gt"]), words))
pages.append(("sample_printed_receipt", Image.open(os.path.join(SAMPLES, "printed_receipt.png")).convert("RGB"),
              "CITY CLINIC PHARMACY\nPARACETAMOL 500 MG\nTOTAL 12.50", None))
pages.append(("sample_photo_page", Image.open(os.path.join(SAMPLES, "photo_page.jpg")).convert("RGB"),
              "DISCHARGE SUMMARY\nAMLODIPINE 5 MG DAILY\nREVIEW IN 2 WEEKS\nCITY HOSPITAL", None))
pages.append(("sample_turned_page_upright", Image.open(os.path.join(SAMPLES, "turned_page.png")).convert("RGB").rotate(-90, expand=True),
              "THE QUICK BROWN FOX\nJUMPS OVER THE LAZY DOG\nBLOOD PRESSURE 120/80", None))
# a synthetic clean A4 page at 150 dpi with exact ground truth
SYN = ["Patient Discharge Letter", "Date: 14 March 2026   Ward: 7B", "Dear Dr Example,",
       "Your patient was admitted on 2 March with a chest infection.", "Treatment: Amoxicillin 500 mg three times daily for 7 days.",
       "Blood pressure on discharge was 128/82 mmHg, pulse 76.", "Please continue Metformin 1000 mg twice daily.",
       "Stop Ibuprofen 400 mg; start Paracetamol 1 g as needed.", "Follow-up appointment in 6 weeks at the clinic.",
       "Allergies: penicillin (rash) - please note.", "Weight 82.5 kg, height 178 cm, BMI 26.0.",
       "Contact the ward on 020 7946 0123 with questions.", "Yours sincerely,", "The Medical Team"]
syn = Image.new("RGB", (1240, 1754), "white")
d = ImageDraw.Draw(syn)
f = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 34)
for k, t in enumerate(SYN):
    d.text((110, 150 + 85 * k), t, font=f, fill="black")
os.makedirs(os.path.join(DATA, "synth_pages"), exist_ok=True)
syn.save(os.path.join(DATA, "synth_pages", "discharge_letter.png"))
pages.append(("synthetic_letter", syn, "\n".join(SYN), None))


def score(name, gt_text, gt_words, clean_text, r):
    hyp = r["text"]
    sc = {"cer_vs_clean": cer(norm(clean_text, False), norm(hyp, False)) if clean_text is not None else None}
    if gt_text is not None:
        sc["cer_vs_gt"] = cer(norm(gt_text, False), norm(hyp, False))
        sc["wer_vs_gt"] = wer(norm(gt_text, False), norm(hyp, False))
    words = gt_words if gt_words is not None else (gt_text.split() if gt_text else None)
    if words:
        sc["word_recall_gt"] = word_recall(words, hyp)
    return sc


def run_case(group, name, case, im, gt_text, gt_words, clean_text, expect=None, deskew=False):
    s.do_deskew = deskew
    try:
        r, dt = run_timed(s, im)
    except Exception:
        out.write({"group": group, "page": name, "case": case, "deskew": deskew, "error": traceback.format_exc()})
        print("ERROR", group, name, case, flush=True)
        return None
    finally:
        s.do_deskew = False
    rec = {"group": group, "page": name, "case": case, "deskew": deskew, "input_size": list(im.size), "wall": dt,
           **score(name, gt_text, gt_words, clean_text, r), "expect": expect,
           "violations": check_invariants(r), **summary(r), "page": name, "page_dims": r["page"]}
    out.write(rec)
    print(group, name, case, "dsk" if deskew else "", "qt", r["preprocessing"]["quarter_turns"], "dd", r["preprocessing"]["deskew_degrees"],
          "cer_clean", None if rec["cer_vs_clean"] is None else round(rec["cer_vs_clean"], 3),
          "cer_gt", round(rec["cer_vs_gt"], 3) if "cer_vs_gt" in rec else "-", "wr", round(rec.get("word_recall_gt", float("nan")), 3),
          f"{dt:.1f}s", flush=True)
    return r


RESUME = {"sroie_120": {"inverted", "shadow"}, "sample_printed_receipt": None, "sample_photo_page": None, "sample_turned_page_upright": None, "synthetic_letter": None}
pages = [p for p in pages if p[0] in RESUME]
clean = {}
for name, im, gt, gw in pages:
    r = run_case("clean", name, "clean", im, gt, gw, None)
    clean[name] = r["text"] if r else ""


WHITE = (255, 255, 255)
if not only or "orient" in only:
    for name, im, gt, gw in pages:
        for deg, k in ((90, 1), (180, 2), (270, 3)):
            run_case("orient", name, f"rot{deg}", im.rotate(deg, expand=True), gt, gw, clean[name], expect={"quarter_turns": k})
        for a in (3, -3, 7, -7, 15, -15):
            rim = im.rotate(a, expand=True, resample=Image.BICUBIC, fillcolor=WHITE)
            for dsk in (False, True):
                run_case("skew", name, f"skew{a:+d}", rim, gt, gw, clean[name], expect={"deskew_degrees": -a if dsk else 0}, deskew=dsk)


# ---------- degradations ----------
def perspective_on_dark(im):
    w, h = im.size
    W, H = int(w * 1.5), int(h * 1.5)
    bg = rng.normal(70, 12, (H, W, 3)).clip(0, 255).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    ox, oy = (W - w) / 2, (H - h) / 2
    j = lambda: rng.uniform(-0.08, 0.08)
    dst = np.float32([[ox + w * (0.05 + j()), oy + h * (0.03 + j())], [ox + w * (0.97 + j()), oy + h * (0.0 + j())],
                      [ox + w * (1.02 + j()), oy + h * (1.0 + j())], [ox + w * (-0.03 + j()), oy + h * (0.95 + j())]])
    M = cv2.getPerspectiveTransform(src, dst)
    a = np.asarray(im)
    warped = cv2.warpPerspective(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))
    outp = np.where(mask[..., None] > 0, warped, bg)
    return Image.fromarray(outp)


def jpeg(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def salt_pepper(im, p=0.05):
    a = np.asarray(im).copy()
    m = rng.random(a.shape[:2])
    a[m < p / 2] = 0
    a[m > 1 - p / 2] = 255
    return Image.fromarray(a)


def scale(im, f):
    return im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.LANCZOS)


def to_long_side(im, n):
    f = n / max(im.size)
    return im.resize((int(im.width * f), int(im.height * f)), Image.BICUBIC)


def low_contrast(im):
    a = np.asarray(im).astype(np.float32)
    return Image.fromarray((150 + (a - 128) * 0.2).clip(0, 255).astype(np.uint8))


def shadow(im):
    a = np.asarray(im).astype(np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    g = 0.3 + 0.7 * np.clip((xx / w + yy / h) / 1.2, 0, 1)  # dark top-left corner, fading
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 15)
    return Image.fromarray((a * g[..., None]).clip(0, 255).astype(np.uint8))


DEG = [("perspective_dark_bg", perspective_on_dark), ("blur_r1.5", lambda im: im.filter(ImageFilter.GaussianBlur(1.5))),
       ("blur_r3", lambda im: im.filter(ImageFilter.GaussianBlur(3))), ("jpeg_q10", lambda im: jpeg(im, 10)),
       ("salt_pepper_5pct", salt_pepper), ("downscale_50pct", lambda im: scale(im, 0.5)),
       ("downscale_25pct", lambda im: scale(im, 0.25)), ("upscale_6000px", lambda im: to_long_side(im, 6000)),
       ("low_contrast", low_contrast), ("inverted", ImageOps.invert), ("shadow", shadow)]
if not only or "robust" in only:
    os.makedirs(os.path.join(DATA, "synth_degraded"), exist_ok=True)
    for name, im, gt, gw in pages:
        for dname, fn in DEG:
            dim = fn(im)
            if RESUME[name] is not None and dname not in RESUME[name]:
                continue
            if name in ("funsd_0", "synthetic_letter", "sample_printed_receipt"):
                dim.save(os.path.join(DATA, "synth_degraded", f"{name}__{dname}.jpg"), quality=92)
            r = run_case("degrade", name, dname, dim, gt, gw, clean[name])
print("DONE")
