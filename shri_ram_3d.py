"""Shri Ram 3D — Divya Darshan (2K Native): 30,000-Particle 3D Relief + Surya-Chakra Halo."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageFilter
import pygame

# ---------------- SETTINGS ----------------
W, H = 1440, 1420
RW, RH = W // 2, H // 2
FPS = 60
BG = (4, 3, 10)
N_RELIEF = 45000
N_HALO = 3400
N_RINGS = 1100
N_EMBERS = 1500
N_TOTAL = N_RELIEF + N_HALO + N_RINGS + N_EMBERS
FOV = 1540.0
CYCLE_SEC = 21.0
SOURCE_ART = Path(__file__).resolve().parent / "shri_ram_source.png"
# ------------------------------------------

THEMES: list[dict[str, object]] = [
    {
        "name": "Ayodhya Gold",
        "tint": (1.0, 1.0, 1.0),
        "tint_mix": 0.0,
        "halo_in": (255, 224, 128),
        "halo_out": (255, 132, 36),
        "halo_ray": (255, 246, 198),
        "ring": (255, 178, 62),
        "ember_a": (255, 206, 86),
        "ember_b": (255, 108, 42),
        "flare": (255, 204, 118),
    },
    {
        "name": "Divya Neel",
        "tint": (148, 212, 255),
        "tint_mix": 0.22,
        "halo_in": (195, 242, 255),
        "halo_out": (110, 172, 255),
        "halo_ray": (255, 232, 165),
        "ring": (128, 218, 255),
        "ember_a": (175, 232, 255),
        "ember_b": (255, 215, 122),
        "flare": (152, 214, 255),
    },
    {
        "name": "Surya Tej",
        "tint": (255, 192, 118),
        "tint_mix": 0.24,
        "halo_in": (255, 246, 192),
        "halo_out": (255, 86, 34),
        "halo_ray": (255, 252, 228),
        "ring": (255, 146, 52),
        "ember_a": (255, 228, 122),
        "ember_b": (255, 76, 48),
        "flare": (255, 182, 102),
    },
]


@dataclass
class RamAssets:
    stars_dir: np.ndarray
    stars_col: np.ndarray
    stars_phase: np.ndarray
    # Kind: 0=Relief portrait, 1=Surya-Chakra Halo, 2=Pedestal Rings, 3=Diya Embers
    kind: np.ndarray
    tx: np.ndarray
    ty: np.ndarray
    tz: np.ndarray
    col: np.ndarray
    # Vortex initial scatter coordinates for Divya Pragatya arrival
    vx: np.ndarray
    vy: np.ndarray
    vz: np.ndarray
    v_delay: np.ndarray
    # Auxiliary per-particle motion fields
    rad: np.ndarray
    ang: np.ndarray
    speed: np.ndarray
    phase: np.ndarray


def _smoothstep(x: float) -> float:
    u = max(0.0, min(1.0, x))
    return u * u * (3.0 - 2.0 * u)


def _sample_ram_relief(path: Path, n_relief: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lift Shri Ram Ji artwork into 24,000 high-clarity 3D depth-relief particles."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing Shri Ram artwork: {path}")

    raw_img = Image.open(path).convert("RGB")
    arr_raw = np.asarray(raw_img, dtype=np.uint8)
    fg_mask_0 = arr_raw.max(axis=2) > 16
    ys, xs = np.where(fg_mask_0)
    if len(xs) == 0:
        raise ValueError("Source artwork appears completely black")

    pad = 8
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr_raw.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr_raw.shape[1], int(xs.max()) + pad + 1)
    cropped = raw_img.crop((x0, y0, x1, y1))

    target_h = 265
    target_w = max(120, int(round(cropped.width * (target_h / cropped.height))))
    resized = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
    rgb = np.asarray(resized, dtype=np.float32)

    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    val = rgb.max(axis=2) / 255.0
    fg = np.maximum(lum, val)

    depth_img = resized.convert("L").filter(ImageFilter.GaussianBlur(radius=7))
    depth_s = np.asarray(depth_img, dtype=np.float32) / 255.0

    # Sample every foreground grid pixel cleanly (zero gaps or speckles across face & tilak)
    py_cl, px_cl = np.where(fg > 0.055)
    world_h = 4.65
    world_w = world_h * (target_w / target_h)
    wx = ((px_cl.astype(np.float32) / target_w) - 0.5) * world_w
    wy = (0.5 - (py_cl.astype(np.float32) / target_h)) * world_h

    ds = depth_s[py_cl, px_cl]
    fv = fg[py_cl, px_cl]
    # Smooth convex 3D bas-relief bulging forward at face/crown/bow, curving softly back at edges
    wz = -0.84 * (ds ** 0.72) - 0.22 * fv + 0.30 * ((wx / max(1.0, world_w * 0.5)) ** 2)

    fade_bot = np.clip((target_h - 1 - py_cl.astype(np.float32)) / max(1.0, target_h * 0.075), 0.0, 1.0)[:, None]
    p_col = np.clip((rgb[py_cl, px_cl] * 1.15 + 4.0) * fade_bot, 0.0, 255.0).astype(np.float32)
    return wx.astype(np.float32), wy.astype(np.float32), wz.astype(np.float32), p_col


def build_ram_assets(seed: int = 108) -> RamAssets:
    """Build 40,000+ particle Shri Ram 3D depth-relief + rotating Surya-Chakra scene."""
    rng = np.random.default_rng(seed)
    rx, ry, rz, rcol = _sample_ram_relief(SOURCE_ART, N_RELIEF, rng)
    n_rel = len(rx)
    n = n_rel + N_HALO + N_RINGS + N_EMBERS

    # Deep-field cosmic stars
    n_stars = 320
    su = rng.uniform(-1.0, 1.0, n_stars)
    sp = rng.uniform(0.0, 2.0 * math.pi, n_stars)
    ssr = np.sqrt(1.0 - su * su)
    stars_dir = np.stack([ssr * np.cos(sp), su, ssr * np.sin(sp)], axis=1).astype(np.float32)
    stars_phase = rng.uniform(0.0, 2.0 * math.pi, n_stars).astype(np.float32)
    spal = np.array([[255, 232, 188], [220, 236, 255], [255, 205, 148], [240, 224, 255]], dtype=np.float32)
    stars_col = spal[rng.integers(0, len(spal), n_stars)]

    kind = np.empty(n, dtype=np.int8)
    tx = np.zeros(n, dtype=np.float32)
    ty = np.zeros(n, dtype=np.float32)
    tz = np.zeros(n, dtype=np.float32)
    col = np.zeros((n, 3), dtype=np.float32)
    rad = np.zeros(n, dtype=np.float32)
    ang = np.zeros(n, dtype=np.float32)
    speed = np.zeros(n, dtype=np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi, n).astype(np.float32)

    # 1. Relief Portrait (dense pixel-complete 3D relief)
    kind[:n_rel] = 0
    tx[:n_rel], ty[:n_rel], tz[:n_rel] = rx, ry, rz
    col[:n_rel] = rcol

    # 2. Rotating 3D Surya-Chakra Halo behind head (3,400 pts)
    h0 = n_rel
    h_u = rng.random(N_HALO)
    ha = rng.uniform(0.0, 2.0 * math.pi, N_HALO).astype(np.float32)
    hr = np.empty(N_HALO, dtype=np.float32)
    # Concentric sacred rings + 16 lotus petals + 24 Surya rays
    m_in = h_u < 0.34
    m_lot = (h_u >= 0.34) & (h_u < 0.72)
    m_ray = h_u >= 0.72
    hr = np.where(m_in, np.where(rng.random(N_HALO) < 0.5, 1.56, 1.76) + rng.normal(0.0, 0.018, N_HALO), hr)
    hr = np.where(m_lot, 1.76 + 0.44 * np.abs(np.sin(8.0 * ha)) + rng.normal(0.0, 0.02, N_HALO), hr)
    ray_th = (rng.integers(0, 24, N_HALO) * (2.0 * math.pi / 24.0)).astype(np.float32)
    ha = np.where(m_ray, ray_th + rng.normal(0.0, 0.012, N_HALO).astype(np.float32), ha)
    hr = np.where(m_ray, rng.uniform(1.80, 2.58, N_HALO), hr).astype(np.float32)

    kind[h0:h0 + N_HALO] = 1
    rad[h0:h0 + N_HALO] = hr
    ang[h0:h0 + N_HALO] = ha
    tz[h0:h0 + N_HALO] = (0.78 + rng.normal(0.0, 0.03, N_HALO)).astype(np.float32)
    speed[h0:h0 + N_HALO] = np.where(m_in, -0.32, 0.28).astype(np.float32)

    # 3. Tilted Sacred 3D Pedestal Energy Rings (1,100 pts)
    r0 = h0 + N_HALO
    ra = rng.uniform(0.0, 2.0 * math.pi, N_RINGS).astype(np.float32)
    rr = np.where(rng.random(N_RINGS) < 0.55, 1.72, 2.38).astype(np.float32) + rng.normal(0.0, 0.03, N_RINGS).astype(np.float32)
    kind[r0:r0 + N_RINGS] = 2
    rad[r0:r0 + N_RINGS] = rr
    ang[r0:r0 + N_RINGS] = ra
    ty[r0:r0 + N_RINGS] = (-2.18 + rng.normal(0.0, 0.035, N_RINGS)).astype(np.float32)
    speed[r0:r0 + N_RINGS] = np.where(rr < 2.0, 0.65, -0.45).astype(np.float32)

    # 4. Rising 3D Marigold & Temple Diya Embers (1,500 pts)
    e0 = r0 + N_RINGS
    ea = rng.uniform(0.0, 2.0 * math.pi, N_EMBERS).astype(np.float32)
    er = rng.uniform(0.95, 3.35, N_EMBERS).astype(np.float32)
    kind[e0:] = 3
    rad[e0:] = er
    ang[e0:] = ea
    ty[e0:] = rng.uniform(-2.9, 2.9, N_EMBERS).astype(np.float32)
    speed[e0:] = rng.uniform(0.38, 0.92, N_EMBERS).astype(np.float32)

    # Vortex initial scatter coordinates (golden spiral swirl -> Shri Ram Pragatya)
    va = np.arctan2(ty - 0.5, tx + 1e-4) + rng.uniform(2.2, 4.8, n).astype(np.float32)
    vr = (1.6 + 2.6 * rng.random(n)).astype(np.float32)
    vx = vr * np.cos(va)
    vy = vr * np.sin(va) * 0.72 + rng.normal(0.0, 0.45, n).astype(np.float32)
    vz = rng.uniform(-1.8, 1.8, n).astype(np.float32)
    dist_center = np.sqrt(tx * tx + (ty - 0.75) ** 2)
    v_delay = np.clip(dist_center / 3.2, 0.0, 0.35).astype(np.float32)

    return RamAssets(
        stars_dir=stars_dir,
        stars_col=stars_col,
        stars_phase=stars_phase,
        kind=kind,
        tx=tx,
        ty=ty,
        tz=tz,
        col=col,
        vx=vx,
        vy=vy,
        vz=vz,
        v_delay=v_delay,
        rad=rad,
        ang=ang,
        speed=speed,
        phase=phase,
    )


def _camera_params(t: float) -> tuple[float, float, float]:
    """21-second 4-phase devotional 3D orbit (yaw, pitch, cam_dist)."""
    if t < 5.0:
        u = _smoothstep(t / 5.0)
        return -0.28 * (1.0 - u) - 0.34 * u, 0.04 * math.sin(u * math.pi), 9.4 - 0.8 * u
    if t < 11.2:
        u = _smoothstep((t - 5.0) / 6.2)
        return -0.34 + 0.68 * u, 0.06 * math.sin(u * math.pi), 8.6 - 0.4 * math.sin(u * math.pi)
    if t < 16.5:
        u = _smoothstep((t - 11.2) / 5.3)
        return 0.34 - 0.52 * u, -0.05 * math.sin(u * math.pi), 8.6 - 0.3 * u
    u = _smoothstep((t - 16.5) / 4.5)
    return -0.18 * (1.0 - u), 0.02 * (1.0 - u), 8.3 - 0.6 * u


def _eval_scene_points(
    assets: RamAssets,
    theme: dict[str, object],
    t: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Evaluate 30,000 3D positions and devotional colors at timestamp t."""
    k = assets.kind
    is_rel = k == 0
    is_halo = k == 1
    is_ring = k == 2
    is_emb = k == 3

    px = assets.tx.copy()
    py = assets.ty.copy()
    pz = assets.tz.copy()
    col = assets.col.copy()

    # Optional theme tint blend on relief artwork
    tmix = float(theme["tint_mix"])
    if tmix > 0.01:
        tcol = np.array(theme["tint"], dtype=np.float32)
        lum_r = (0.3 * col[:, 0] + 0.59 * col[:, 1] + 0.11 * col[:, 2])[:, None] / 255.0
        col = np.where(is_rel[:, None], col * (1.0 - tmix) + (tcol * lum_r * 1.15) * tmix, col)

    # Periodic golden divine light ripple sweeping upward across Shri Ram Ji
    ripple_y = -2.8 + ((t * 1.45) % 6.2)
    divine_wave = np.exp(-((assets.ty - ripple_y) / 0.55) ** 2)
    col = np.where(is_rel[:, None], np.clip(col * (1.0 + 0.22 * divine_wave[:, None]), 0.0, 255.0), col)

    # 3D Rotating Surya-Chakra Halo behind head (y_center = +0.88, z = +0.78)
    ha = assets.ang + t * assets.speed
    hx = assets.rad * np.cos(ha)
    hy = 0.88 + assets.rad * np.sin(ha)
    halo_ign = _smoothstep(min(1.0, t / 1.4))
    halo_k = np.clip((assets.rad - 1.56) / 0.95, 0.0, 1.0)[:, None]
    hc = np.array(theme["halo_in"], dtype=np.float32) * (1.0 - halo_k) + np.array(theme["halo_out"], dtype=np.float32) * halo_k
    hc = np.where((assets.rad > 2.05)[:, None], hc * 0.65 + np.array(theme["halo_ray"], dtype=np.float32) * 0.45, hc)
    hc *= halo_ign * (0.76 + 0.24 * np.sin(t * 4.2 + assets.phase))[:, None]

    px = np.where(is_halo, hx, px)
    py = np.where(is_halo, hy, py)
    col = np.where(is_halo[:, None], hc, col)

    # Tilted Pedestal Energy Rings
    ra = assets.ang + t * assets.speed
    rx_r = assets.rad * np.cos(ra)
    rz_r = assets.rad * np.sin(ra)
    px = np.where(is_ring, rx_r, px)
    pz = np.where(is_ring, rz_r, pz)
    ring_ign = _smoothstep(max(0.0, (t - 0.8) / 1.6))
    rc = np.array(theme["ring"], dtype=np.float32)[None, :] * ring_ign * (0.68 + 0.32 * np.sin(t * 5.0 + assets.phase))[:, None]
    col = np.where(is_ring[:, None], rc, col)

    # Rising 3D Marigold & Diya Embers
    ea = assets.ang + t * 0.35
    ex = assets.rad * np.cos(ea)
    ez = assets.rad * np.sin(ea)
    ey = (assets.ty + t * assets.speed + 2.9) % 5.8 - 2.9
    px = np.where(is_emb, ex, px)
    py = np.where(is_emb, ey, py)
    pz = np.where(is_emb, ez, pz)
    emb_mix = (0.5 + 0.5 * np.sin(assets.phase))[:, None]
    ec = (np.array(theme["ember_a"], dtype=np.float32) * (1.0 - emb_mix) + np.array(theme["ember_b"], dtype=np.float32) * emb_mix)
    ec *= (0.55 + 0.45 * np.sin(t * 6.0 + assets.phase))[:, None]
    col = np.where(is_emb[:, None], ec, col)

    # Phase 1: Cosmic Vortex Convergence (0.0s -> 4.6s)
    vortex_swirl = 0.0
    if t < 4.8:
        prog_raw = np.clip((t - 0.35 - assets.v_delay) / 3.85, 0.0, 1.0)
        prog = prog_raw * prog_raw * (3.0 - 2.0 * prog_raw)
        v_arc = np.sin(math.pi * prog)
        vortex_swirl = float(np.mean(v_arc))
        # Relief particles sweep from golden cosmic vortex into sculpted positions
        cur_p = np.where(is_rel, prog, 1.0)
        spin_w = (1.0 - cur_p) * 3.4
        cs_w = np.cos(spin_w)
        sn_w = np.sin(spin_w)
        vx_s = assets.vx * cs_w - assets.vz * sn_w
        vz_s = assets.vx * sn_w + assets.vz * cs_w
        px = px * cur_p + vx_s * (1.0 - cur_p)
        py = py * cur_p + assets.vy * (1.0 - cur_p)
        pz = pz * cur_p + vz_s * (1.0 - cur_p)
        gold_v = np.array(theme["halo_in"], dtype=np.float32)[None, :]
        col = col * cur_p[:, None] + gold_v * (1.0 - cur_p[:, None]) * 0.92

    return px, py, pz, np.clip(col, 0.0, 255.0), vortex_swirl


def draw_ram_frame(screen: pygame.Surface, assets: RamAssets, theme_idx: int, t: float) -> None:
    """Render one 2K frame (1440x1420) of Shri Ram 3D — Divya Darshan."""
    theme = THEMES[theme_idx]
    screen.fill(BG)

    yaw, pitch, cam_dist = _camera_params(t)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    # 1. Deep-field parallax starfield
    sd = assets.stars_dir
    sx1 = sd[:, 0] * cy + sd[:, 2] * sy
    sz1 = -sd[:, 0] * sy + sd[:, 2] * cy
    sy_c = sd[:, 1] * cp + sz1 * sp
    sz_c = -sd[:, 1] * sp + sz1 * cp
    vis_s = sz_c > 0.05
    if np.any(vis_s):
        inv_s = FOV / np.maximum(0.25, sz_c[vis_s] * 1.05)
        stx = W * 0.5 + sx1[vis_s] * inv_s
        sty = H * 0.5 - sy_c[vis_s] * inv_s
        tw = 0.48 + 0.50 * np.sin(t * 2.5 + assets.stars_phase[vis_s])
        scols = np.clip(assets.stars_col[vis_s] * tw[:, None], 0.0, 255.0)
        for i in range(len(stx)):
            px_i, py_i = int(stx[i]), int(sty[i])
            if 2 <= px_i < W - 2 and 2 <= py_i < H - 2:
                screen.set_at((px_i, py_i), (int(scols[i, 0]), int(scols[i, 1]), int(scols[i, 2])))

    # 2. Evaluate 30,000 3D particles and project through camera
    px, py, pz, col, vortex_swirl = _eval_scene_points(assets, theme, t)
    x1 = px * cy + pz * sy
    z1 = -px * sy + pz * cy
    y_cam = py * cp + z1 * sp
    z_cam = -py * sp + z1 * cp

    depth = cam_dist + z_cam
    inv_z = FOV / np.maximum(1.5, depth)
    sx = np.rint(W * 0.5 + x1 * inv_z).astype(np.int32)
    sy_scr = np.rint(H * 0.5 - y_cam * inv_z).astype(np.int32)

    valid = (depth > 1.5) & (sx >= 5) & (sx < W - 5) & (sy_scr >= 5) & (sy_scr < H - 5)

    # Layer A: Cosmic HDR aura (strong for Surya-Chakra halo/rings/embers & Phase-1 vortex)
    aura_acc = np.zeros((RH, RW, 3), dtype=np.float32)
    sx_v = sx[valid]
    sy_v = sy_scr[valid]
    c_v = col[valid]
    rel_w = 0.08 + 0.65 * vortex_swirl
    w_aura = np.where(assets.kind[valid] == 0, rel_w, 1.0)[:, None]
    c_aura = c_v * w_aura
    hx = sx_v >> 1
    hy = sy_v >> 1
    flat = hy * RW + hx
    total_px = RH * RW
    for ch in range(3):
        aura_acc[:, :, ch] += np.bincount(flat, weights=c_aura[:, ch], minlength=total_px).reshape(RH, RW)

    # Layer B: Depth-sorted 2K backdrop sparks + solid 3x3 3D relief portrait occluding halo behind him
    bg_buf = np.zeros((W, H, 3), dtype=np.uint8)
    rel_buf = np.zeros((W, H, 3), dtype=np.uint8)
    z_v = z_cam[valid]
    k_v = assets.kind[valid]
    order = np.argsort(-z_v)

    sx_o = sx_v[order]
    sy_o = sy_v[order]
    c_o = c_v[order].astype(np.uint8)
    k_o = k_v[order]

    rel_mask = k_o == 0
    bg_mask = ~rel_mask
    if np.any(bg_mask):
        bx, by, bc = sx_o[bg_mask], sy_o[bg_mask], c_o[bg_mask]
        bg_buf[bx, by] = np.maximum(bg_buf[bx, by], bc)
        bg_buf[bx + 1, by] = np.maximum(bg_buf[bx + 1, by], bc // 2)
        bg_buf[bx, by + 1] = np.maximum(bg_buf[bx, by + 1], bc // 2)

    if np.any(rel_mask):
        rx_s, ry_s, rc = sx_o[rel_mask], sy_o[rel_mask], c_o[rel_mask]
        for dx in (-1, 0, 1, 2):
            for dy in (-1, 0, 1, 2):
                rel_buf[rx_s + dx, ry_s + dy] = rc

    hdr_u8 = np.clip(255.0 * (1.0 - np.exp(-aura_acc / 230.0)), 0, 255).astype(np.uint8)
    hdr_surf = pygame.image.frombuffer(hdr_u8.tobytes(), (RW, RH), "RGB")
    vol_glow = pygame.transform.smoothscale(hdr_surf, (W, H))

    bg_surf = pygame.surfarray.make_surface(bg_buf)
    rel_surf = pygame.surfarray.make_surface(rel_buf)
    rel_surf.set_colorkey((0, 0, 0))

    # 3. Optical Composite: Halo + Aura behind cleanly occluding 3D sculpted portrait
    bloom_wide = pygame.transform.smoothscale(pygame.transform.smoothscale(hdr_surf, (W // 8, H // 8)), (W, H))
    screen.blit(bloom_wide, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(vol_glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    screen.blit(bg_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    if vortex_swirl > 0.25:
        screen.blit(rel_surf, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
    else:
        screen.blit(rel_surf, (0, 0))

    # Subtle golden anamorphic flare (opaque 24-bit additive, zero alpha issues)
    flare_k = 0.14 + 0.24 * vortex_swirl
    flare_strip = pygame.transform.smoothscale(hdr_surf, (max(8, W // 26), max(8, H // 5)))
    flare_full = pygame.transform.smoothscale(flare_strip, (W, H))
    f_tint = tuple(min(255, int(c * flare_k)) for c in theme["flare"])
    flare_full.fill(f_tint, special_flags=pygame.BLEND_RGB_MULT)
    screen.blit(flare_full, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def phase_label(t: float) -> str:
    if t < 5.0:
        return "Phase 1: Divya Pragatya"
    if t < 11.2:
        return "Phase 2: 3D Relief Orbit"
    if t < 16.5:
        return "Phase 3: Surya-Chakra"
    return "Phase 4: Divya Darshan"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shri Ram 3D — Divya Darshan (2K) preview.")
    parser.add_argument("--theme", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--frames", type=int, default=None)
    args = parser.parse_args(argv)

    pygame.init()
    try:
        win_w, win_h = 820, 808
        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("Shri Ram 3D — Divya Darshan (2K)")
        canvas = pygame.Surface((W, H))
        assets = build_ram_assets()

        theme_idx = args.theme
        elapsed, paused = 0.0, False
        clock = pygame.time.Clock()
        last = time.monotonic()
        frames = 0
        running = True
        while running:
            now = time.monotonic()
            dt = min(0.08, now - last)
            last = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_r:
                        elapsed = 0.0
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_c:
                        theme_idx = (theme_idx + 1) % len(THEMES)
                    elif event.key == pygame.K_1:
                        elapsed = 2.8
                    elif event.key == pygame.K_2:
                        elapsed = 8.2
                    elif event.key == pygame.K_3:
                        elapsed = 14.0
                    elif event.key == pygame.K_4:
                        elapsed = 19.2
            if not paused:
                elapsed = (elapsed + dt) % CYCLE_SEC
            draw_ram_frame(canvas, assets, theme_idx, elapsed)
            screen.blit(pygame.transform.smoothscale(canvas, (win_w, win_h)), (0, 0))
            pygame.display.flip()
            frames += 1
            if args.frames is not None and frames >= args.frames:
                break
            clock.tick(FPS)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
