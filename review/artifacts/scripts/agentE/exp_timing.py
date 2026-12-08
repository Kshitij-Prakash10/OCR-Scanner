import time, json, torch, numpy as np
from PIL import Image
from ocr_scanner.scanner import Scanner
print('torch default threads', torch.get_num_threads(), flush=True)
t = time.time(); s = Scanner(); print('load s', round(time.time()-t, 1), flush=True)
imgs = {'funsd_test_01': '/home/user/testwork/data/funsd/funsd_test_01.jpg',
        'sroie_test_000': '/home/user/testwork/data/sroie/sroie_test_000.jpg',
        'cord_test_000': '/home/user/testwork/data/cord/cord_test_000.jpg',
        'photo_page': '/home/user/OCR-Scanner/src/ocr_scanner/samples/photo_page.jpg'}
ims = {k: Image.open(v).convert('RGB') for k, v in imgs.items()}
s.run(ims['photo_page'])  # warm-up
out = []
for th in (4, 2, 1):
    torch.set_num_threads(th)
    for k, im in ims.items():
        for scanner_on in (True, False):
            s.ocr.use_scanner = scanner_on
            ts = []
            for _ in range(2):
                t = time.time(); r = s.run(im); ts.append(round(time.time()-t, 2))
            out.append({'threads': th, 'image': k, 'scanner': scanner_on, 'seconds': ts, 'reason': r['scanner']['reason'],
                        'hw_lines': sum('handwriting_text' in l for l in r['lines']), 'size': im.size})
            print(out[-1], flush=True)
json.dump(out, open('exp_timing.json', 'w'), indent=1)
