"""Read approximate values from Stop Regressing Fig. C.1 at iteration 40 (40M frames). Analysis only; runs anywhere.

Usage: python scripts/ars/paper_fig_c1.py <panel_dir>
<panel_dir> holds brk-26.png, qb-26.png, sea-26.png, ast-26.png: crops of the per-game panels of
https://arxiv.org/html/2403.03950v1 Fig. C.1 (atari-200m-per-game-new-colors.png, as rendered on PDF page 26).
Method: find the left spine and bottom spine, the light-gray gridline rows, and the pixels of each method's line colour
within iterations 37-43; convert the median row to a score with the gridline labels (typed below from the figure).
The result is approximate (a plot reading), labelled as such in the report.
"""
import os
import struct
import zlib
import sys
import numpy as np
def readpng(p):
    b=open(p,'rb').read(); i=8; idat=b''
    while i<len(b):
        n,=struct.unpack('>I',b[i:i+4]); t=b[i+4:i+8]; d=b[i+8:i+8+n]; i+=12+n
        if t==b'IHDR': w,h,bd,ct=struct.unpack('>IIBB',d[:10])
        elif t==b'IDAT': idat+=d
    ch={2:3,6:4}[ct]; raw=zlib.decompress(idat); stride=w*ch
    out=np.zeros((h,stride),np.int32); prev=np.zeros(stride,np.int32); pos=0
    for y in range(h):
        f=raw[pos]; line=np.frombuffer(raw[pos+1:pos+1+stride],np.uint8).astype(np.int32); pos+=1+stride
        if f==0: cur=line
        elif f==2: cur=(line+prev)&255
        else:
            cur=np.zeros(stride,np.int32)
            for x in range(stride):
                a=cur[x-ch] if x>=ch else 0; c=prev[x-ch] if x>=ch else 0; up=prev[x]
                if f==1: pr=a
                elif f==3: pr=(a+up)//2
                else:
                    pp=a+up-c; pa,pb,pc=abs(pp-a),abs(pp-up),abs(pp-c)
                    pr=a if pa<=pb and pa<=pc else (up if pb<=pc else c)
                cur[x]=(line[x]+pr)&255
        out[y]=cur; prev=cur
    return out.reshape(h,w,ch)[:,:,:3]

GRID = {"brk-26": [300, 200, 100], "qb-26": [9000, 6000, 3000], "sea-26": [45000, 30000], "ast-26": [20000, 15000, 10000, 5000]}
COLORS = {"c51": (224, 128, 96), "hlgauss": (176, 192, 48)}


def main(d):
    for n, labels in GRID.items():
        im = readpng(os.path.join(d, n + ".png")).astype(int)
        h, w, _ = im.shape
        dark = im.max(2) < 90
        L = [x for x in range(w) if dark[:, x].sum() > 150][0] + 1
        B = [y for y in range(h) if dark[y].sum() > 300][0] + 1
        R = L
        while R + 1 < w and dark[B, R + 1]:
            R += 1
        gray = (im.min(2) > 195) & (im.max(2) < 240) & ((im.max(2) - im.min(2)) < 12)
        rows = [y for y in range(B - 5) if gray[y, L + 5:R].sum() > 0.5 * (R - L)]
        grid = []
        for y in rows:
            if grid and y - grid[-1][-1] <= 1:
                grid[-1].append(y)
            else:
                grid.append([y])
        gy = [float(np.mean(g)) for g in grid][:len(labels)]
        slope = (labels[0] - labels[1]) / (gy[1] - gy[0])
        val = lambda y: labels[0] + (gy[0] - y) * slope  # noqa: E731
        for m, c in COLORS.items():
            ys = []
            for x in range(int(L + 37 / 200 * (R - L)), int(L + 43 / 200 * (R - L)) + 1):
                ys += list(np.where(np.abs(im[:B, x] - np.array(c)).sum(1) < 60)[0])
            print(f"{n} {m}: ~{val(np.median(ys)):,.0f} (range {val(max(ys)):,.0f}-{val(min(ys)):,.0f})")


if __name__ == "__main__":
    main(sys.argv[1])
