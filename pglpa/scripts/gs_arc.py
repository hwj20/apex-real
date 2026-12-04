"""Render a trained table scene (W: table frame) from an arc of cameras looking at the objects, plus render|photo
for each training view.   python gs_arc.py <dir> cx cy cz"""
import json, math, sys
from pathlib import Path
import cv2, numpy as np, torch
from gsplat import rasterization
D = Path(sys.argv[1]); C = torch.tensor([float(v) for v in sys.argv[2:5]], device="cuda")
O = D / "out"; SH0 = 0.28209479177387814
raw = open(O / "scene.ply", "rb").read(); hdr, body = raw.split(b"end_header\n", 1)
names = [l.split()[-1].decode() for l in hdr.splitlines() if l.startswith(b"property")]
A = np.frombuffer(body, np.float32).reshape(-1, len(names)); col = {n: i for i, n in enumerate(names)}
g = lambda *ns: torch.tensor(A[:, [col[n] for n in ns]], device="cuda")
means = g("x", "y", "z"); scales = torch.exp(g("scale_0", "scale_1", "scale_2"))
quats = g("rot_0", "rot_1", "rot_2", "rot_3"); quats = quats / quats.norm(dim=1, keepdim=True)
opac = torch.sigmoid(g("opacity")[:, 0]); rgb = (g("f_dc_0", "f_dc_1", "f_dc_2") * SH0 + 0.5).clamp(0, 1)
meta = json.load(open(D / "cameras.json"))["frames"]; K = torch.tensor(meta[0]["K"], device="cuda", dtype=torch.float32)
W, H = meta[0]["w"], meta[0]["h"]
def render(c2w):
    out, _, _ = rasterization(means, quats, scales, opac, rgb, torch.linalg.inv(c2w)[None], K[None], W, H)
    return cv2.cvtColor((out[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
cams = torch.tensor([m["c2w"] for m in meta], device="cuda", dtype=torch.float32)
eye0 = cams[:, :3, 3].mean(0)                               # where the head was: the arc swings round from there
v = eye0 - C; r = float(torch.hypot(v[0], v[1])); h = float(v[2]); a0 = math.atan2(float(v[1]), float(v[0]))
(O / "arc").mkdir(exist_ok=True)
for k, da in enumerate(np.linspace(-1.2, 1.2, 25)):
    a = a0 + da; eye = C + torch.tensor([r * math.cos(a), r * math.sin(a), h], device="cuda")
    f = C - eye; f = f / f.norm(); x = torch.linalg.cross(f, torch.tensor([0., 0., 1.], device="cuda")); x = x / x.norm()
    y = torch.linalg.cross(f, x); T = torch.eye(4, device="cuda"); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, f, eye
    cv2.imwrite(str(O / "arc" / f"{k:02d}.jpg"), render(T))
(O / "views").mkdir(exist_ok=True)
for k, m in enumerate(meta):
    photo = cv2.imread(str(D / "images" / m["image"]))
    cv2.imwrite(str(O / "views" / f"{k:02d}.jpg"), np.hstack([render(cams[k]), photo]))
print("arc + views done")
