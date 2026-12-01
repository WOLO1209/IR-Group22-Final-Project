"""Distance from a map-frame point to the nearest non-free cell in a saved map."""
import math
import re
import sys

yaml_path, px, py = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
meta = open(yaml_path).read()
res = float(re.search(r"resolution:\s*([\d.eE+-]+)", meta).group(1))
ox, oy = map(float, re.search(r"origin:\s*\[([^,]+),\s*([^,]+),", meta).groups())
image = re.search(r"image:\s*(\S+)", meta).group(1)
data = open(yaml_path.rsplit("/", 1)[0] + "/" + image, "rb").read()
tokens, pos = [], 0
while len(tokens) < 4:
    while data[pos:pos + 1].isspace():
        pos += 1
    if data[pos:pos + 1] == b"#":
        pos = data.index(b"\n", pos)
        continue
    end = pos
    while not data[end:end + 1].isspace():
        end += 1
    tokens.append(data[pos:end])
    pos = end
w, h = int(tokens[1]), int(tokens[2])
pix = data[pos + 1:pos + 1 + w * h]


def kind(i, j):
    if not (0 <= i < w and 0 <= j < h):
        return "off-map"
    v = pix[j * w + i]
    return "free" if v >= 250 else "unknown" if v > 100 else "occupied"


ci, cj = int((px - ox) / res), h - 1 - int((py - oy) / res)
print(f"own cell: {kind(ci, cj)}")
best = None
n = int(1.0 / res)
for dj in range(-n, n + 1):
    for di in range(-n, n + 1):
        k = kind(ci + di, cj + dj)
        if k != "free":
            d = math.hypot(di, dj) * res
            if best is None or d < best[0]:
                best = (d, k, di * res, -dj * res)
if best:
    print(f"nearest non-free cell: {best[1]} at {best[0]:.2f} m (dx {best[2]:+.2f}, dy {best[3]:+.2f} map frame)")
    print("explorer needs about 0.255 m for the robot pose; goals need about 0.30 m")
else:
    print("no non-free cell within 1.0 m")
