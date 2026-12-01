"""Draw a MuJoCo run (gs_sim.py's .poses.npz) with the trained splat instead of the collision hulls (12/1, styx): every
object's Gaussians ride rigidly on its simulated body — centres moved and their rotations composed with the body's
rotation since the start — and the rest of the scene stays as trained. Drawn from the same head camera.

    python gs_play.py <gs dir> <scene model objects.json> <poses.npz> <out stem>
"""
import json, sys
from pathlib import Path

import cv2, numpy as np, torch
from gsplat import rasterization

GROW = 0.03          # m: wider than for cutting (gs_objects): every splat that draws the object must ride, or a
                     # ghost stays behind; above the table only, and a splat in two objects' regions goes to the nearer
D, OBJ, PZ, OUT = Path(sys.argv[1]), json.load(open(sys.argv[2])), np.load(sys.argv[3]), Path(sys.argv[4])
SH0 = 0.28209479177387814
raw = open(D / "out" / "scene.ply", "rb").read(); hdr, body = raw.split(b"end_header\n", 1)
names = [l.split()[-1].decode() for l in hdr.splitlines() if l.startswith(b"property")]
A = np.frombuffer(body, np.float32).reshape(-1, len(names)); col = {n: i for i, n in enumerate(names)}
g = lambda *ns: A[:, [col[n] for n in ns]].astype(np.float64)
means, quats = g("x", "y", "z"), g("rot_0", "rot_1", "rot_2", "rot_3")
quats /= np.linalg.norm(quats, axis=1, keepdims=True)
scales = np.exp(g("scale_0", "scale_1", "scale_2")); opac = 1 / (1 + np.exp(-g("opacity")[:, 0]))
rgb = np.clip(g("f_dc_0", "f_dc_1", "f_dc_2") * SH0 + 0.5, 0, 1)
model_dir = Path(sys.argv[2]).parent


def inside(kind, size, Q):
    s = np.asarray(size) + GROW
    if kind == "sphere":
        return np.linalg.norm(Q, axis=1) < s[0]
    if kind == "box":
        return np.all(np.abs(Q) < s, axis=1)
    return (np.hypot(Q[:, 0], Q[:, 1]) < s[0]) & (np.abs(Q[:, 2]) < s[1])


masks, dist = {}, {}
for o in OBJ:
    T = np.load(model_dir / f"{o['id']}.npz")["T_rest"]
    Q = (means - T[:3, 3]) @ T[:3, :3]
    masks[o["id"]] = inside(o["geom"][0], o["geom"][1], Q) & (means[:, 2] > 0.003)
    dist[o["id"]] = np.linalg.norm(means - T[:3, 3], axis=1)
for a in masks:
    for b in masks:
        if a != b:
            masks[a] &= ~(masks[b] & (dist[b] < dist[a]))


# Where an object rested, the table under and behind it was never seen: those splats took the object's colours
# (12/1: a ghost can stayed behind). Once the object moves away they show, so they get the table's colour: the median
# of the table splats in a ring round each object, painted over the off-colour ones near it.
on_table = (means[:, 2] > -0.03) & (means[:, 2] < 0.005) & ~np.any(list(masks.values()), axis=0)
for o in OBJ:
    c = np.load(model_dir / f"{o['id']}.npz")["T_rest"][:3, 3]
    reach = max(o["geom"][1]) + 0.08
    dxy = np.hypot(means[:, 0] - c[0], means[:, 1] - c[1])
    ring = on_table & (dxy > reach) & (dxy < reach + 0.08)
    if ring.sum() < 20:
        continue
    table_rgb = np.median(rgb[ring], axis=0)
    near = on_table & (dxy < reach) & (np.abs(rgb - table_rgb).max(1) > 0.12)
    rgb[near] = table_rgb
    # and no splat at all sat in the object's own footprint: a patch of flat table-coloured splats on z = 0 fills it
    g = np.arange(-reach, reach, 0.004)
    gx, gy = np.meshgrid(g, g); keep = np.hypot(gx, gy) < reach
    n = int(keep.sum())
    patch = np.c_[c[0] + gx[keep], c[1] + gy[keep], np.zeros(n)]
    means = np.vstack([means, patch]); quats = np.vstack([quats, np.tile([1.0, 0, 0, 0], (n, 1))])
    scales = np.vstack([scales, np.tile([0.003, 0.003, 0.0005], (n, 1))]); opac = np.r_[opac, np.full(n, 0.95)]
    rgb = np.vstack([rgb, np.tile(table_rgb, (n, 1))])
    for k in masks:
        masks[k] = np.r_[masks[k], np.zeros(n, bool)]
    on_table = np.r_[on_table, np.zeros(n, bool)]
    print(o["id"], "repainted", int(near.sum()), "table splats round it; filled its footprint with", n)


def qmul(a, b):                                            # wxyz, a then applied after b: a * b
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


bnames = [str(n) for n in PZ["names"]]; pos0, track = PZ["pos0"], PZ["track"]
W, H = (int(v) for v in PZ["size"]); K = torch.tensor(PZ["K"], device="cuda", dtype=torch.float32)
T_WC = PZ["T_WC"]; view = torch.tensor(np.linalg.inv(T_WC), device="cuda", dtype=torch.float32)
t = lambda x: torch.tensor(x, device="cuda", dtype=torch.float32)
vw = cv2.VideoWriter(str(OUT.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), int(PZ["fps"]), (W, H))
frames = []
for k, step in enumerate(track):
    M, Qt = means.copy(), quats.copy()
    for b, name in enumerate(bnames):
        m = masks.get(name)
        if m is None:
            continue
        p, q = step[b][:3], step[b][3:]                    # the body now; at the start it was at pos0, unrotated
        M[m] = (means[m] - pos0[b]) @ qmat(q).T + p
        Qt[m] = qmul(np.broadcast_to(q, (m.sum(), 4)), quats[m])
    img, alpha, _ = rasterization(t(M), t(Qt), t(scales), t(opac), t(rgb), view[None], K[None], W, H)
    im = cv2.cvtColor((img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.putText(im, f"MuJoCo physics, drawn with the 3DGS   t = {k / PZ['fps']:.2f} s", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    vw.write(im); frames.append(im)
vw.release()
pick = [frames[i] for i in np.linspace(0, len(frames) - 1, 6).astype(int)]
cv2.imwrite(str(OUT.with_suffix(".jpg")), np.vstack([np.hstack([cv2.resize(p, (640, 360)) for p in pick[:3]]),
                                                     np.hstack([cv2.resize(p, (640, 360)) for p in pick[3:]])]))
print("saved", OUT.with_suffix(".mp4"), len(frames), "frames;", {n: int(m.sum()) for n, m in masks.items()}, "Gaussians moved")
