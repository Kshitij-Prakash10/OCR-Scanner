import hashlib, json, os
R="/home/user/OCR-Scanner/src/ocr_scanner/weights"
m=json.load(open(os.path.join(R,"MANIFEST.json")))
seen=set()
bad=0
for rel,info in m["files"].items():
    p=os.path.join(R,rel); seen.add(rel)
    if not os.path.exists(p): print("MISSING",rel); bad+=1; continue
    h=hashlib.sha256(open(p,'rb').read()).hexdigest(); sz=os.path.getsize(p)
    ok = h==info["sha256"] and sz==info["bytes"]
    if not ok: bad+=1
    print("OK " if ok else "BAD", rel, sz, info["bytes"], h[:12], info["sha256"][:12])
for d,_,ns in os.walk(R):
    for n in ns:
        rel=os.path.relpath(os.path.join(d,n),R)
        if rel!="MANIFEST.json" and rel not in seen: print("UNLISTED",rel)
print("total", sum(i["bytes"] for i in m["files"].values()), m["total_bytes"], "bad", bad)
