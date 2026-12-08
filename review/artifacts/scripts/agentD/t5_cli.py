"""Test group 5: the ocr-scanner command line (subprocess)."""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_d import DATA, SAMPLES, Writer, cer, norm

CLI = "/home/user/venv/bin/ocr-scanner"
WD = "/home/user/testwork/results/agentD_cli_out"
os.makedirs(WD, exist_ok=True)
out = Writer("agentD_cli_part2.jsonl" if len(sys.argv) > 1 else "agentD_cli.jsonl")
env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("AGENTD_THREADS", "2"))
receipt = os.path.join(SAMPLES, "printed_receipt.png")
hw = os.path.join(SAMPLES, "handwriting_note.png")
photo = os.path.join(SAMPLES, "photo_page.jpg")
notimg = os.path.join(WD, "not_an_image.png")
open(notimg, "w").write("this is plain text, not an image\n")
trunc = os.path.join(WD, "truncated.jpg")
open(trunc, "wb").write(open(photo, "rb").read()[:5000])


ONLY = set(sys.argv[1:])


def run(name, args, expect_code, check=None, cmd=None):
    if ONLY and name not in ONLY:
        return None
    t = time.perf_counter()
    p = subprocess.run((cmd or [CLI]) + args, capture_output=True, text=True, env=env, timeout=900)
    dt = time.perf_counter() - t
    rec = {"case": name, "args": args, "code": p.returncode, "expect_code": expect_code, "wall": dt,
           "stdout": p.stdout[-3000:], "stderr": p.stderr[-3000:]}
    ok = p.returncode == expect_code
    notes = []
    if check and p.returncode == 0:
        try:
            ok2, notes = check(p)
            ok = ok and ok2
        except Exception as e:
            ok, notes = False, [f"check raised {e!r}"]
    rec["pass"], rec["notes"] = ok, notes
    out.write(rec)
    print(name, p.returncode, "PASS" if ok else "FAIL", f"{dt:.1f}s", notes, "| stderr:", p.stderr.strip().splitlines()[-3:] if p.stderr.strip() else "", flush=True)
    return p


def stderr_lines(p):
    return [l for l in p.stderr.splitlines() if not l.startswith("Loading checkpoint") and "it/s]" not in l]


run("missing_file", ["/nonexistent/page.jpg"], 2)
run("non_image_file", [notimg], 2)
run("truncated_jpeg", [trunc], 2)
run("directory_as_image", [WD], 2)
run("no_arguments", [], 2)


def chk_json(p):
    j = json.loads(p.stdout)
    n = []
    for k in ("text", "lines", "words", "page", "preprocessing", "scanner", "models", "seconds", "pipeline", "image"):
        if k not in j:
            n.append(f"missing {k}")
    n.append(f"pipeline={j.get('pipeline')} text={j.get('text')!r} cer={cer('CITY CLINIC PHARMACY PARACETAMOL 500 MG TOTAL 12.50', ' '.join(j['text'].split())):.3f}")
    n.append(f"stderr={stderr_lines(p)}")
    return not any(x.startswith("missing") for x in n), n


run("json_stdout_receipt", [receipt, "--json", "-"], 0, chk_json)


def chk_text_file(path, must_be_empty_stdout=True):
    def f(p):
        t = open(path).read()
        n = [f"file={t!r}", f"stdout={p.stdout!r}", f"stderr={stderr_lines(p)}"]
        return (not must_be_empty_stdout or p.stdout.strip() == "") and len(t.strip()) > 0, n
    return f


run("text_out_and_json_file", [hw, "--text", os.path.join(WD, "hw.txt"), "--json", os.path.join(WD, "hw.json")], 0,
    lambda p: (chk_text_file(os.path.join(WD, "hw.txt"))(p)[0] and bool(json.load(open(os.path.join(WD, "hw.json")))["lines"]),
               chk_text_file(os.path.join(WD, "hw.txt"))(p)[1] + [f"json scripts={[l['script'] for l in json.load(open(os.path.join(WD, 'hw.json')))['lines']]}"]))


def chk_flags(expect_hw_none=False, expect_pipeline="v2", expect_scanner_reason=None, expect_deskew=None):
    def f(p):
        j = json.loads(p.stdout)
        n = [f"text={j['text']!r}", f"pipeline={j['pipeline']}", f"scripts={[l['script'] for l in j['lines']]}",
             f"confirm={[l['confirm_numbers'] for l in j['lines']]}", f"scanner={j.get('scanner')}", f"pre={j.get('preprocessing')}",
             f"models={j.get('models')}", f"stderr={stderr_lines(p)}"]
        ok = j["pipeline"] == expect_pipeline
        if expect_hw_none:
            ok = ok and all(l["script"] == "printed" for l in j["lines"])
        if expect_scanner_reason:
            ok = ok and expect_scanner_reason in str(j["scanner"].get("reason"))
        return ok, n
    return f


run("no_scanner_photo", [photo, "--no-scanner", "--json", "-"], 0, chk_flags(expect_scanner_reason="disabled"))
run("no_handwriting_hw_note", [hw, "--no-handwriting", "--json", "-"], 0, chk_flags(expect_hw_none=True))
run("v1_receipt_with_deskew", [receipt, "--v1", "--deskew", "--json", "-"], 0, chk_flags(expect_pipeline="v1"))
skew = os.path.join(DATA, "synth_degraded", "skew7_letter.png")
from PIL import Image, ImageDraw, ImageFont
letter = Image.new("RGB", (1240, 1754), "white")
_d = ImageDraw.Draw(letter)
_f = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 34)
for _k, _t in enumerate(["Patient Discharge Letter", "Treatment: Amoxicillin 500 mg three times daily for 7 days.",
                         "Blood pressure on discharge was 128/82 mmHg, pulse 76.", "Follow-up appointment in 6 weeks at the clinic."]):
    _d.text((110, 150 + 85 * _k), _t, font=_f, fill="black")
letter.rotate(7, expand=True, fillcolor="white").save(skew)
run("deskew_skewed_letter", [skew, "--deskew", "--json", "-"], 0, chk_flags())


def chk_quiet(p):
    return p.stderr.strip() == "" or all(("Loading checkpoint" in l or "it/s" in l) for l in p.stderr.strip().splitlines()), [f"stdout={p.stdout!r}", f"stderr={p.stderr!r}"]


dose = os.path.join(DATA, "synth_doses", "page_Caveat.png")
run("quiet_hw_dose_page", [dose, "--quiet"], 0, chk_quiet)
run("plain_hw_dose_page_stderr_notes", [dose], 0, lambda p: (True, [f"stdout={p.stdout!r}", f"stderr={stderr_lines(p)}"]))
exif6 = os.path.join(DATA, "synth_edge", "receipt_exif6.jpg")
run("exif6_jpeg", [exif6, "--json", "-"], 0, chk_flags())
run("python_m_missing", ["/nonexistent.png"], 2, cmd=["/home/user/venv/bin/python", "-m", "ocr_scanner"])
run("serve_bad_port", ["serve", "--port", "70000"], 2)
print("DONE")
