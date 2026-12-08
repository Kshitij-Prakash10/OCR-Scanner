import glob, json, re, numpy as np, torch
from PIL import Image
torch.set_num_threads(2)
from ocr_scanner.pipeline import OcrPipeline
from ocr_scanner.handwriting import HandwritingReader
p = OcrPipeline.load(use_scanner=False)
R = '/home/user/testwork/results/agentC_raw/v2/'
found = rot_ok = 0; n_pages = 0; examples = []
for f in sorted(glob.glob(R + 'funsd_test_*.json')):
    r = json.load(open(f)); id_ = f.split('/')[-1][:-5]
    gt = json.load(open(f'/home/user/testwork/data/funsd/{id_}.gt.json'))
    gtt = " ".join(l if isinstance(l, str) else l['text'] for l in gt['gt_lines'])
    bates = [t for t in re.findall(r'\b\d{8,}\b', gtt)]
    img = np.asarray(Image.open(f'/home/user/testwork/data/funsd/{id_}.jpg').convert('RGB'))
    n_pages += 1
    tall = [w for w in r['words'] if (w['box'][3]-w['box'][1]) > 2.5*(w['box'][2]-w['box'][0]) and (w['box'][3]-w['box'][1]) > 50]
    for w in tall:
        x0, y0, x1, y1 = [int(round(v)) for v in w['box']]
        crop = img[y0:y1, x0:x1]
        as_is = p.rec([crop])[0]; cw = p.rec([np.ascontiguousarray(np.rot90(crop, -1))])[0]; ccw = p.rec([np.ascontiguousarray(np.rot90(crop, 1))])[0]
        best = max([as_is, cw, ccw], key=lambda t: t[1])
        hit = any(b in best[0] for b in bates)
        found += 1; rot_ok += hit
        if len(examples) < 6: examples.append((id_, w['text'], as_is, cw, ccw, bates))
print('FUNSD pages', n_pages, 'tall boxes (h>2.5w, h>50)', found, 'Bates number read exactly after best rotation', rot_ok)
for e in examples: print(' ', e)
# phantom "1": handwriting reader on near-empty crops
hw = HandwritingReader()
blank = [np.full((40, 40, 3), 255, np.uint8), np.full((30, 300, 3), 255, np.uint8), np.full((96, 600, 3), 230, np.uint8)]
speck = np.full((40, 40, 3), 255, np.uint8); speck[18:22, 18:22] = 0
dash = np.full((40, 200, 3), 255, np.uint8); dash[19:21, 20:180] = 0
print('TrOCR on blank/speck/dash crops:', hw.read(blank + [speck, dash]))
