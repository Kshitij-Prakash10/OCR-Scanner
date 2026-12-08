# pipeline.run / infer.scan: size = (int(W*s), int(H*s)), with s = 2400/max(W,H); mapping back uses /s
bad=[]
for W in range(2401, 8001):
    for H in (W*3//4, W*9//16, W*2//3, W):
        s = min(1.0, 2400 / max(W, H))
        w2, h2 = max(1,int(W*s)), max(1,int(H*s))
        if w2 != 2400 and W>=H: bad.append((W,H,w2,h2))
print("long side truncated to 2399 for", len(bad), "of", (8001-2401)*4, "common sizes; examples", bad[:5])
for W,H in [(4032,3024),(4000,3000),(3264,2448),(6000,4000),(5472,3648),(4608,3456),(12000,9000)]:
    s = 2400/max(W,H); w2,h2=int(W*s),int(H*s)
    print(f"{W}x{H}: work {w2}x{h2}; true scale x {w2/W:.6f} y {h2/H:.6f} vs s {s:.6f}; bottom-right maps back to ({w2/s:.2f},{h2/s:.2f})")
