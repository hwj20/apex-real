"""Synthetic head-camera frames for the perception tests: the four corner tags drawn into the colour image, and a
depth image ray-cast against the table plane and primitives (sphere, box, cylinder) at arbitrary poses."""
from __future__ import annotations

import cv2
import numpy as np

from pglpa.perception.apriltag import DICT

K = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]])
W, H = 1280, 720
CORNERS = {0: (0.0, 0.0), 1: (0.9, 0.0), 2: (0.9, 0.6), 3: (0.0, 0.6)}
TAG = 0.08


def look_at(eye, at) -> np.ndarray:
    eye, at = np.asarray(eye, float), np.asarray(at, float)
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    T = np.eye(4); T[:3, :3] = np.column_stack([x, np.cross(z, x), z]); T[:3, 3] = eye
    return T


def render_tag(img, T_CT, tag_id, size, ss: int = 4):
    """Draw the tag into img by the homography of its square under pose T_CT (camera from tag), rendered at ss x the
    resolution and area-averaged down, as a camera integrates over its pixels (11/29: a plain warp leaves jagged
    edges whose 0.3-0.6 px corner errors are the renderer's, not the detector's)."""
    px, pad = 400, 60
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(DICT), tag_id, px, borderBits=1)
    src = cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    h = size / 2 * (px + 2 * pad) / px
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    P = (T_CT[:3, :3] @ obj.T).T + T_CT[:3, 3]
    uv = (K @ P.T).T; uv = uv[:, :2] / uv[:, 2:]
    uv = (uv + 0.5) * ss - 0.5                         # pixel centres of the ss x image
    S = np.float32([[-0.5, -0.5], [src.shape[1] - 0.5, -0.5], [src.shape[1] - 0.5, src.shape[0] - 0.5],
                    [-0.5, src.shape[0] - 0.5]])
    Hm = cv2.getPerspectiveTransform(S, uv.astype(np.float32))
    big = (img.shape[1] * ss, img.shape[0] * ss)
    warped = cv2.warpPerspective(src.astype(np.float32), Hm, big, borderValue=0, flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones(src.shape, np.float32), Hm, big, flags=cv2.INTER_LINEAR)
    small = (img.shape[1], img.shape[0])
    warped, mask = cv2.resize(warped, small, interpolation=cv2.INTER_AREA), cv2.resize(mask, small, interpolation=cv2.INTER_AREA)
    if img.ndim == 3:
        warped, mask = warped[..., None], mask[..., None]
    img[:] = np.clip(img * (1 - mask) + warped * mask, 0, 255).astype(img.dtype)


def colour(T_WC) -> np.ndarray:
    img = np.full((H, W, 3), 128, np.uint8)
    T_CW = np.linalg.inv(T_WC)
    for i, (cx, cy) in CORNERS.items():
        M = np.eye(4); M[:3, 3] = [cx, cy, 0.0]
        render_tag(img, T_CW @ M, i, TAG)
    return img


def _hit(kind, size, T_WO, o, d):
    """Ray parameter s (o + s d) of the first hit with a primitive at T_WO, inf where none. o (3,), d (n, 3)."""
    R, p = T_WO[:3, :3], T_WO[:3, 3]
    ol, dl = R.T @ (o - p), d @ R                     # into the object's frame
    inf = np.full(len(d), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        if kind == "sphere":
            r = size[0]
            b = dl @ ol; a = (dl ** 2).sum(-1); c = ol @ ol - r * r
            disc = b * b - a * c
            s = (-b - np.sqrt(np.maximum(disc, 0))) / a
            return np.where((disc > 0) & (s > 0), s, inf)
        if kind == "box":
            h = np.asarray(size, float)
            t1, t2 = (-h - ol) / dl, (h - ol) / dl
            tn, tf = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
            return np.where((tn < tf) & (tn > 0), tn, inf)
        r, hh = size                                   # cylinder about local z
        a = dl[:, 0] ** 2 + dl[:, 1] ** 2
        b = dl[:, 0] * ol[0] + dl[:, 1] * ol[1]
        c = ol[0] ** 2 + ol[1] ** 2 - r * r
        disc = b * b - a * c
        s = (-b - np.sqrt(np.maximum(disc, 0))) / a
        z = ol[2] + s * dl[:, 2]
        side = np.where((disc > 0) & (s > 0) & (np.abs(z) <= hh), s, inf)
        best = side
        for zc in (-hh, hh):
            sc = (zc - ol[2]) / dl[:, 2]
            q = ol[:2] + sc[:, None] * dl[:, :2]
            cap = np.where((sc > 0) & ((q ** 2).sum(-1) <= r * r), sc, inf)
            best = np.minimum(best, cap)
        return best


def depth(T_WC, prims, table=True) -> np.ndarray:
    """Depth (m along the optical axis) of the table plane z = 0 and prims [(kind, size, T_WO)]; 0 = no return."""
    v, u = np.mgrid[0:H, 0:W]
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1).reshape(-1, 3)
    dw = dc @ T_WC[:3, :3].T                          # unit-z rays: the ray parameter is the depth
    o = T_WC[:3, 3]
    s = np.where(dw[:, 2] < 0, -o[2] / dw[:, 2], np.inf) if table else np.full(len(dw), np.inf)
    for kind, size, T in prims:
        s = np.minimum(s, _hit(kind, size, T, o, dw))
    return np.where(np.isfinite(s), s, 0.0).reshape(H, W)


def pose(p, R=None) -> np.ndarray:
    T = np.eye(4); T[:3, 3] = p
    if R is not None:
        T[:3, :3] = R
    return T


def frame(T_WC, prims, t=0.0) -> dict:
    return {"bgr": colour(T_WC), "K": K, "t": t, "depth": depth(T_WC, prims), "depth_dt": 0.0}
