"""Generate a silhouette-shaped lithophane + stand (STL) from a cut-out PNG.

Usage: python3 make_lithophane.py input.png outdir [width_mm]
"""
import sys
import numpy as np
from PIL import Image
from scipy import ndimage
import trimesh

SRC = sys.argv[1]
OUT = sys.argv[2]
WIDTH_MM = float(sys.argv[3]) if len(sys.argv) > 3 else 140.0
PX_MM = 0.3            # model resolution (mm per pixel)
T_MIN, T_MAX = 0.8, 3.0  # lithophane thickness: white -> T_MIN, black -> T_MAX

im = Image.open(SRC).convert("RGBA")
w_px = int(round(WIDTH_MM / PX_MM))
h_px = int(round(im.height * w_px / im.width))
im = im.resize((w_px, h_px), Image.LANCZOS)
a = np.asarray(im).astype(np.float32) / 255.0
rgb, alpha = a[..., :3], a[..., 3]

# --- silhouette mask: clean specks, keep largest piece, fill holes ---
mask = alpha > 0.5
mask = ndimage.binary_opening(mask, iterations=2)
lab, n = ndimage.label(mask)
sizes = ndimage.sum(mask, lab, range(1, n + 1))
mask = lab == (np.argmax(sizes) + 1)
mask = ndimage.binary_fill_holes(mask)
mask = ndimage.binary_closing(mask, iterations=1) | mask

# --- luminance -> thickness ---
lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
lo, hi = np.percentile(lum[mask], [1, 99])
lum = np.clip((lum - lo) / (hi - lo), 0, 1)
lum = ndimage.gaussian_filter(lum, 0.6)
thick = T_MIN + (1.0 - lum) * (T_MAX - T_MIN)
thick[~mask] = 0

# --- build watertight mesh: one cell per pixel, shared corner vertices ---
H, W = mask.shape
pad = np.pad(mask, 1)
tp = np.pad(thick, 1)
# corner (i,j) touches cells (i-1..i, j-1..j) -> in padded coords (i..i+1, j..j+1)
cm = np.stack([pad[:-1, :-1], pad[:-1, 1:], pad[1:, :-1], pad[1:, 1:]])
ct = np.stack([tp[:-1, :-1], tp[:-1, 1:], tp[1:, :-1], tp[1:, 1:]])
cnt = cm.sum(0)
used = cnt > 0
zc = np.where(used, (ct * cm).sum(0) / np.maximum(cnt, 1), 0)

nv = (H + 1) * (W + 1)
idx = np.arange(nv).reshape(H + 1, W + 1)
jj, ii = np.meshgrid(np.arange(W + 1), np.arange(H + 1))
x = jj * PX_MM
y = (H - ii) * PX_MM  # image top -> +Y
top_v = np.stack([x, y, zc], -1).reshape(-1, 3)
bot_v = np.stack([x, y, np.zeros_like(zc)], -1).reshape(-1, 3)
verts = np.vstack([top_v, bot_v])

ci, cj = np.nonzero(mask)
a_ = idx[ci, cj]; b_ = idx[ci, cj + 1]; c_ = idx[ci + 1, cj + 1]; d_ = idx[ci + 1, cj]
# y is flipped, so (a,d,c) is CCW seen from +Z
faces = [np.stack([a_, d_, c_], 1), np.stack([a_, c_, b_], 1),          # top
         np.stack([a_, c_, d_], 1) + nv, np.stack([a_, b_, c_], 1) + nv]  # bottom


def walls(sel, p, q):
    p, q = p[sel], q[sel]
    return [np.stack([p, q + nv, q], 1), np.stack([p, p + nv, q + nv], 1)]


# boundary edges, ordered so the wall faces outward
faces += walls(~pad[ci, cj + 1], b_, a_)       # neighbour above (image up = +Y)
faces += walls(~pad[ci + 2, cj + 1], d_, c_)   # neighbour below
faces += walls(~pad[ci + 1, cj], a_, d_)       # left
faces += walls(~pad[ci + 1, cj + 2], c_, b_)   # right
faces = np.vstack(faces)

mesh = trimesh.Trimesh(verts, faces, process=True)
mesh.remove_unreferenced_vertices()
assert mesh.is_winding_consistent and mesh.volume > 0, "bad winding"
mesh.export(f"{OUT}/lithophane_sylwetka.stl")
print("lithophane:", mesh.extents.round(1), "mm, watertight:", mesh.is_watertight,
      "tris:", len(mesh.faces), "winding ok:", mesh.is_winding_consistent, "vol:", round(mesh.volume))

# --- stand with a slot (length = width of silhouette's bottom edge + margin) ---
bottom_cols = np.nonzero(mask[-1])[0]
L = (bottom_cols.max() - bottom_cols.min() + 1) * PX_MM + 16
slot_w, slot_d, D, Hb = T_MAX + 0.4, 6.0, 22.0, 10.0
base = trimesh.creation.box((L, D, Hb))
slot = trimesh.creation.box((L - 6, slot_w, slot_d + 1))
slot.apply_translation((0, 0, Hb / 2 - slot_d / 2 + 0.5))
try:
    stand = base.difference(slot)
except Exception:
    # manual fallback: build stand from boxes (two walls + floor + end caps)
    wall_t = (D - slot_w) / 2
    parts = [trimesh.creation.box((L, wall_t, Hb)).apply_translation((0, -(slot_w + wall_t) / 2, 0)),
             trimesh.creation.box((L, wall_t, Hb)).apply_translation((0, (slot_w + wall_t) / 2, 0)),
             trimesh.creation.box((L, slot_w, Hb - slot_d)).apply_translation((0, 0, -slot_d / 2)),
             trimesh.creation.box((3, slot_w, Hb)).apply_translation((-(L - 3) / 2, 0, 0)),
             trimesh.creation.box((3, slot_w, Hb)).apply_translation(((L - 3) / 2, 0, 0))]
    stand = trimesh.util.concatenate(parts)
stand.apply_translation(-stand.bounds[0])
stand.export(f"{OUT}/podstawka.stl")
print("stand:", stand.extents.round(1), "mm, slot", round(slot_w, 2), "mm")

# --- backlit preview (Beer-Lambert approximation) ---
light = np.exp(-1.1 * (thick - T_MIN))
light = (light / light.max()) ** 0.45
prev = np.where(mask, light, 0.0)
glow = np.dstack([prev * 1.0, prev * 0.88, prev * 0.65])
bg = np.full_like(glow, 0.12)
img = np.where(mask[..., None], glow, bg)
Image.fromarray((img * 255).astype(np.uint8)).resize((w_px * 2, h_px * 2), Image.LANCZOS) \
    .save(f"{OUT}/podglad_podswietlenie.png")
