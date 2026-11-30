"""Print the mapped free width across the rack_1/rack_2 aisle (map x about 6.5) along its length."""
import re
import sys

yaml_path = sys.argv[1]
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
assert tokens[0] == b"P5", "expected a binary PGM"
w, h = int(tokens[1]), int(tokens[2])
pix = data[pos + 1:pos + 1 + w * h]
FREE = 250  # map_saver writes free as 254, occupied 0, unknown 205


def cell(x, y):
    i, j = int((x - ox) / res), h - 1 - int((y - oy) / res)
    return pix[j * w + i] if 0 <= i < w and 0 <= j < h else None


def state(x, y):
    v = cell(x, y)
    return "off-map" if v is None else "free" if v >= FREE else "unknown" if v > 100 else "occupied"


print(f"map {w}x{h} cells, resolution {res}, origin ({ox}, {oy})")
print("  y(map)  centre    free run across x at that y (map frame)")
y = -4.0
while y <= 4.01:
    cx = 6.5
    left = right = cx
    if state(cx, y) == "free":
        while state(left - res, y) == "free":
            left -= res
        while state(right + res, y) == "free":
            right += res
        run = f"{left:5.2f} to {right:5.2f}  width {right - left:4.2f} m"
    else:
        run = "-"
    print(f"  {y:5.1f}   {state(cx, y):9s} {run}")
    y += 0.5
