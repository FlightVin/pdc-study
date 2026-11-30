"""Digitize per-game final values from Farebrother et al. 2024 ("Stop Regressing",
arXiv 2403.03950v1), Figure C.1 (figures/atari-200m-per-game-new-colors.pdf).

The figure is a vector PDF. Curve coordinates come from the drawing paths, not pixels.
All outputs are DIGITIZED ESTIMATES, not reported numbers.

Usage: python -I digitize_fig_c1.py <figure.pdf> <out_dir>
"""
import hashlib
import json
import sys
from pathlib import Path

import pymupdf

GAMES = ["Breakout", "Qbert", "Seaquest", "Asterix"]
# Colours of the direct end-of-line labels (text colour == stroke colour).
LABEL_HEX = {"bbcc33": "HL-Gauss", "44bb99": "Two Hot", "ee8866": "C51", "77aadd": "MSE (DQN(Adam))"}
TICK_HEX = 0x343A40
GRID_RGB = (0.678, 0.71, 0.741)


def rgb_hex(c):
    return "".join(f"{round(v * 255):02x}" for v in c)


def num(s):
    return float(s.replace(",", "").replace("−", "-"))


def linfit(px, val):
    n = len(px)
    mx, my = sum(px) / n, sum(val) / n
    sxx = sum((a - mx) ** 2 for a in px)
    b = sum((a - mx) * (v - my) for a, v in zip(px, val)) / sxx
    a = my - b * mx
    resid = max(abs(a + b * p - v) for p, v in zip(px, val))
    return a, b, resid


def path_vertices(d):
    pts = []
    for it in d["items"]:
        if it[0] != "l":
            raise ValueError(f"unexpected path op {it[0]}")
        p1, p2 = it[1], it[2]
        if not pts:
            pts.append((p1.x, p1.y))
        pts.append((p2.x, p2.y))
    return pts


def main(pdf_path, out_dir):
    pdf_path, out_dir = Path(pdf_path), Path(out_dir)
    sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    spans = [s for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"]]
    drawings = page.get_drawings()
    panels = [d for d in drawings if d["type"] == "f" and d.get("fill") == (1.0, 1.0, 1.0)
              and d["rect"].width < 400]
    # Bottom-row x tick labels (only the bottom row carries them); keyed by column.
    xticks_all = [s for s in spans if s["color"] == TICK_HEX and s["bbox"][1] > 2500
                  and s["text"].strip().isdigit() and abs(s["size"] - 14) < 0.1 and s["bbox"][1] > 2510]
    out = {}
    xa_by_game, ya_by_game = {}, {}
    for game in GAMES:
        title = [s for s in spans if s["text"] == game and s["size"] == 20.0]
        assert len(title) == 1, (game, len(title))
        tb = pymupdf.Rect(title[0]["bbox"])
        cx = (tb.x0 + tb.x1) / 2
        cand = [d["rect"] for d in panels if d["rect"].x0 < cx < d["rect"].x1 and 0 <= d["rect"].y0 - tb.y1 < 30]
        assert len(cand) == 1, (game, cand)
        P = cand[0]
        # x calibration from the bottom-row tick labels of the same column.
        xt = [s for s in xticks_all if P.x0 - 15 < (s["bbox"][0] + s["bbox"][2]) / 2 < P.x1 + 15]
        xpx = [(s["bbox"][0] + s["bbox"][2]) / 2 for s in xt]
        xval = [num(s["text"]) for s in xt]
        xa, xb, xres = linfit(xpx, xval)
        # y calibration: tick labels left of the panel, matched to horizontal grid lines.
        grid = [d["rect"].y0 for d in drawings if d["type"] == "s" and d.get("color")
                and tuple(round(c, 3) for c in d["color"]) == GRID_RGB and d["rect"].height < 0.01
                and abs(d["rect"].x0 - P.x0) < 1 and abs(d["rect"].x1 - P.x1) < 1]
        yl = [s for s in spans if s["color"] == TICK_HEX and P.x0 - 70 < s["bbox"][2] < P.x0 + 1
              and P.y0 - 5 < (s["bbox"][1] + s["bbox"][3]) / 2 < P.y1 + 5]
        yticks = []
        for s in yl:
            yc = (s["bbox"][1] + s["bbox"][3]) / 2
            g = min(grid, key=lambda gy: abs(gy - yc))
            assert abs(g - yc) < 3, (game, s["text"], yc, g)
            yticks.append({"label": s["text"], "value": num(s["text"]), "label_center_y": round(yc, 3),
                           "gridline_y": round(g, 4)})
        ya, yb, yres = linfit([t["gridline_y"] for t in yticks], [t["value"] for t in yticks])
        xa_by_game[game], ya_by_game[game] = (xa, xb), (ya, yb)
        X = lambda px: xa + xb * px
        Y = lambda py: ya + yb * py
        inside = [d for d in drawings if d["rect"].x0 >= P.x0 - 0.5 and d["rect"].x1 <= P.x1 + 0.5
                  and d["rect"].y0 >= P.y0 - 0.5 and d["rect"].y1 <= P.y1 + 0.5]
        g_out = {"panel_rect_pt": [round(v, 3) for v in P],
                 "x_calibration": {"ticks": [{"label": s["text"], "label_center_x": round(p, 3)}
                                            for s, p in zip(xt, xpx)],
                                   "fit": f"iteration = {xa:.4f} + {xb:.6f}*x_pt", "max_tick_residual": round(xres, 4),
                                   "panel_x0_iter": round(X(P.x0), 3), "panel_x1_iter": round(X(P.x1), 3)},
                 "y_calibration": {"ticks": yticks, "fit": f"return = {ya:.3f} + {yb:.5f}*y_pt",
                                   "scale": "linear (tick spacing checked by fit residual)",
                                   "max_tick_residual": round(yres, 4),
                                   "panel_y_bottom_value": round(Y(P.y1), 2), "panel_y_top_value": round(Y(P.y0), 2)},
                 "methods": {}}
        for hx, meth in LABEL_HEX.items():
            lines = [d for d in inside if d["type"] == "s" and d.get("color") and rgb_hex(d["color"]) == hx]
            fills = [d for d in inside if d["type"] == "f" and d.get("fill") and rgb_hex(d["fill"]) == hx]
            assert len(lines) == 1, (game, meth, len(lines))
            v = path_vertices(lines[0])
            fin = v[-1]
            last5 = v[-5:]
            m = {"colour_hex": "#" + hx, "line_vertex_count": len(v),
                 "first_vertex_iter": round(X(v[0][0]), 3), "final_vertex_iter": round(X(fin[0]), 3),
                 "final_value": round(Y(fin[1]), 1),
                 "last5_vertices_iters": [round(X(p[0]), 2) for p in last5],
                 "last5_vertex_mean": round(sum(Y(p[1]) for p in last5) / 5, 1),
                 "max_value_on_curve": round(max(Y(p[1]) for p in v), 1),
                 "_px": [(round(p[0], 3), round(p[1], 3)) for p in v]}
            # Value at iteration 199 (the last iteration every curve has), exact vertex or interpolated.
            def at_iter(it):
                xs = [X(p[0]) for p in v]
                for i in range(len(v)):
                    if abs(xs[i] - it) < 0.05:
                        return Y(v[i][1]), True
                for i in range(1, len(v)):
                    if xs[i - 1] < it < xs[i]:
                        f = (it - xs[i - 1]) / (xs[i] - xs[i - 1])
                        return Y(v[i - 1][1] + f * (v[i][1] - v[i - 1][1])), False
                return None, False
            v199, exact = at_iter(199)
            m["value_iter199"] = round(v199, 1)
            m["value_iter199_is_vertex"] = exact
            m["mean_iters195_199"] = round(sum(at_iter(i)[0] for i in range(195, 200)) / 5, 1)
            if fills:
                assert len(fills) == 1
                fv = path_vertices(fills[0])
                m["band_vertex_count"] = len(fv)

                def band_at(px):
                    ys = sorted({round(p[1], 4) for p in fv if abs(p[0] - px) < 1e-3})
                    return Y(max(ys)), Y(min(ys))
                xmax = max(p[0] for p in fv)
                lo, hi = band_at(xmax)
                m["band_last_iter"] = round(X(xmax), 3)
                m["band_last_lower"], m["band_last_upper"] = round(lo, 1), round(hi, 1)
                px199 = min({p[0] for p in fv}, key=lambda q: abs(X(q) - 199))
                lo, hi = band_at(px199)
                m["band_iter199_lower"], m["band_iter199_upper"] = round(lo, 1), round(hi, 1)
                m["band_meaning"] = "not stated in the paper (caption/text silent); fill opacity 0.2"
            g_out["methods"][meth] = m
        out[game] = g_out
    meta = {"source": "arXiv 2403.03950v1 e-print source (Farebrother et al. 2024, Stop Regressing)",
            "figure": "Figure C.1 (label fig:single-task-online-rl-training-curves)",
            "file": "figures/atari-200m-per-game-new-colors.pdf", "sha256": sha,
            "value_type": "digitized from vector figure paths (Figure C.1)",
            "note": "DIGITIZED ESTIMATES, not reported numbers. Legend label 'MSE' = DQN(Adam). "
                    "y-axis label 'Episode Return'; x-axis 'Iteration' (1 iteration = 1M frames, 200 = 200M).",
            "recommended_field": "value_iter199 (and band_iter199_*). Some curves carry an extra vertex at iteration 200 whose band has zero width (upper == lower), i.e. fewer seeds reached it; final_value/last-vertex fields keep that point for transparency but it is not comparable across methods.",
            "band_observation": "band is symmetric about the line at iteration 199 (checked); its statistic is not stated."}
    res = {"meta": meta, "games": out}
    pub = json.loads(json.dumps(res))
    for g in pub["games"].values():
        for m in g["methods"].values():
            m.pop("_px")
    (out_dir / "digitized_fig_c1.json").write_text(json.dumps(pub, indent=2) + "\n")
    # Check renderings: crop each panel, mark final vertices.
    for game, g in res["games"].items():
        P = pymupdf.Rect(g["panel_rect_pt"])
        clip = pymupdf.Rect(P.x0 - 80, P.y0 - 40, P.x1 + 110, P.y1 + 35)
        shape = page.new_shape()
        for m in g["methods"].values():
            fx, fy = m["_px"][-1]  # last vertex: red circle
            shape.draw_circle((fx, fy), 3.5)
            shape.finish(color=(1, 0, 0), width=1.0)
            ix = (199 - xa_by_game[game][0]) / xa_by_game[game][1]  # iteration 199: black cross
            iy = (m["value_iter199"] - ya_by_game[game][0]) / ya_by_game[game][1]
            shape.draw_line((ix - 4, iy - 4), (ix + 4, iy + 4))
            shape.draw_line((ix - 4, iy + 4), (ix + 4, iy - 4))
            shape.finish(color=(0, 0, 0), width=0.8)
        shape.commit()
        pix = page.get_pixmap(clip=clip, dpi=300)
        pix.save(out_dir / f"check_{game}.png")
    for gm, g in pub["games"].items():
        for mt, v in g["methods"].items():
            print(f"{gm:9s} {mt:16s} it199={v['value_iter199']:>9} vtx={v['value_iter199_is_vertex']!s:5} "
                  f"mean195-199={v['mean_iters195_199']:>9} band199=[{v['band_iter199_lower']}, {v['band_iter199_upper']}] "
                  f"| lastvtx it={v['final_vertex_iter']} val={v['final_value']} band=[{v['band_last_lower']}, "
                  f"{v['band_last_upper']}] last5vtxmean={v['last5_vertex_mean']} nvtx={v['line_vertex_count']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
