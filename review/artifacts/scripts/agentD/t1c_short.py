"""Short dose lines: small canvas vs the same line on a larger white canvas; orientation on/off."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from common_d import DATA, Writer, load_scanner, run_timed, check_invariants
s = load_scanner(); orient = s.orient
out = Writer("agentD_short_lines.jsonl")
for fn in ["printed_DejaVuSans__0_5_mg.png", "printed_DejaVuSans__50_mcg.png", "printed_LiberationSerif__0_5_mg.png", "hand_Caveat__50_mcg.png", "hand_Kalam__0_5_mg.png", "printed_DejaVuSans__Metformin_500_mg.png"]:
    im = Image.open(os.path.join(DATA, "synth_doses", fn)).convert("RGB")
    big = Image.new("RGB", (1200, 900), "white"); big.paste(im, (100, 100))
    up = im.resize((im.width * 3, im.height * 3), Image.BICUBIC)
    for vname, v in (("small", im), ("on_1200x900_canvas", big), ("upscaled_3x", up)):
        for o in (True, False):
            s.orient = orient if o else None
            r, dt = run_timed(s, v)
            rec = {"file": fn, "variant": vname, "orientation": o, "size": list(v.size), "text": r["text"], "qt": r["preprocessing"]["quarter_turns"],
                   "n_words": len(r["words"]), "word_texts": [w["text"] for w in r["words"]], "scripts": [l["script"] for l in r["lines"]],
                   "confs": [l["confidence"] for l in r["lines"]], "confirm": [l["confirm_numbers"] for l in r["lines"]], "violations": check_invariants(r), "wall": dt}
            out.write(rec); print(fn, vname, o, v.size, rec["qt"], repr(r["text"]), rec["word_texts"], flush=True)
s.orient = orient
