"""Cut each object out of a trained table 3DGS (runs on styx with gsplat, 12/1). An object's Gaussians are those in
its scene-model proxy grown by GROW (the scene model's VLM boxes + proxy fit say where each object is) and above the
table; each is rendered alone from a ring of views round it. Writes <dir>/out/objects/<id>.npz (means, quats, scales,
opacity, rgb in W) and <id>_ring.jpg.

    python gs_objects.py <gs dir> <scene model objects.json>
"""
import json, math, sys
from pathlib import Path

import cv2, numpy as np, torch
from gsplat import rasterization

GROW = 0.012          # m round the proxy: the proxy fit is a few mm off the surface, splats sit on it
D, OBJ = Path(sys.argv[1]), json.load(open(sys.argv[2]))
O = D / "out"; SH0 = 0.28209479177387814
raw = open(O / "scene.ply", "rb").read(); hdr, body = raw.split(b"end_header\n", 1)
names = [l.split()[-1].decode() for l in hdr.splitlines() if l.startswith(b"property")]
A = np.frombuffer(body, np.float32).reshape(-1, len(names)); col = {n: i for i, n in enumerate(names)}
g = lambda *ns: A[:, [col[n] for n in ns]]
means = g("x", "y", "z"); opac = 1 / (1 + np.exp(-g("opacity")[:, 0]))
rest = {o["id"]: np.load(Path(sys.argv[2]).parent / f"{o['id']}.npz")["T_rest"] for o in OBJ}


def inside(kind, size, Q):
    s = np.asarray(size) + GROW
    if kind == "sphere":
        return np.linalg.norm(Q, axis=1) < s[0]
    if kind == "box":
        return np.all(np.abs(Q) < s, axis=1)
    return (np.hypot(Q[:, 0], Q[:, 1]) < s[0]) & (np.abs(Q[:, 2]) < s[1])     # cylinder: axis = frame z


(O / "objects").mkdir(exist_ok=True)
meta = json.load(open(D / "cameras.json"))["frames"]
K = torch.tensor(meta[0]["K"], device="cuda", dtype=torch.float32); W, H = meta[0]["w"], meta[0]["h"]
for o in OBJ:
    T = rest[o["id"]]
    Q = (means - T[:3, 3]) @ T[:3, :3]
    m = inside(o["geom"][0], o["geom"][1], Q) & (means[:, 2] > 0.004) & (opac > 0.1)
    sel = {k: A[m][:, [col[n] for n in ns]] for k, ns in (("means", ("x", "y", "z")), ("quats", ("rot_0", "rot_1", "rot_2", "rot_3")),
                                                          ("scales", ("scale_0", "scale_1", "scale_2")),
                                                          ("rgb", ("f_dc_0", "f_dc_1", "f_dc_2")), ("opacity", ("opacity",)))}
    sel["scales"] = np.exp(sel["scales"]); sel["rgb"] = np.clip(sel["rgb"] * SH0 + 0.5, 0, 1)
    sel["opacity"] = 1 / (1 + np.exp(-sel["opacity"][:, 0])); sel["quats"] /= np.linalg.norm(sel["quats"], axis=1, keepdims=True)
    np.savez(O / "objects" / f"{o['id']}.npz", label=o["label"], **sel)
    t = lambda x: torch.tensor(x, device="cuda", dtype=torch.float32)
    c = sel["means"].mean(0); r = 0.35
    tiles = []
    for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
        eye = c + np.array([r * math.cos(a), r * math.sin(a), 0.18])
        f = c - eye; f /= np.linalg.norm(f); x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(f, x)
        c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, f, eye
        img, alpha, _ = rasterization(t(sel["means"]), t(sel["quats"]), t(sel["scales"]), t(sel["opacity"]), t(sel["rgb"]),
                                      torch.linalg.inv(t(c2w))[None], K[None], W, H)
        img = img + (1 - alpha)                                      # on white
        im = cv2.cvtColor((img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        tiles.append(cv2.resize(im[H // 4:3 * H // 4, W // 4:3 * W // 4], (320, 180)))
    cv2.imwrite(str(O / "objects" / f"{o['id']}_ring.jpg"), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
    print(o["id"], o["label"], int(m.sum()), "Gaussians")
