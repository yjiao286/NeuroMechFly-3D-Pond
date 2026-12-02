"""3D 池塘自然生态场景：大气渐变天空、有机距离场水体、连续地形岸坡、
SoftZCanvas 苔藓巨岩与分层灌木、摇曳芦苇香蒲、微翘荷叶、三层雕塑荷花与诱人食饵。

彻底消除旧版直角盒子岸墙与气球灌木，保持全部公共常量与接口兼容 main.py。
"""

from __future__ import annotations

import math
import random

import numpy as np
import pygame

from render3d import (LIGHT_XY, Painter, SoftZCanvas, V3, add_light, clamp,
                      dome, draw_mesh, flat_polygon, limb, mix, polyline,
                      segment, shade, soft_shadow, sphere, view_scale)

POND_W2, POND_H2 = 620, 350          # 池塘半宽 / 半高（世界单位）
WATER_S = (28, 74, 64)
WATER_M = (48, 102, 88)
WATER_N = (112, 154, 144)
GLINT = (236, 246, 238)
FOAM = (214, 232, 222)
SAND = (198, 176, 136)
SAND_WET = (138, 116, 86)
SAND_TOP = (218, 198, 160)
MEADOW = (94, 134, 62)
BANK_H = 18                          # 岸高基准
PAD_TOP = 2.2                        # 荷叶叶面高度


def _hash01(i, j, k=0):
    """确定性伪随机(0~1)，不随帧抖动。"""
    n = (int(i) * 73856093) ^ (int(j) * 19349663) ^ (int(k) * 83492791)
    n &= 0xFFFFFFFF
    n = (n ^ (n >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 65535.0


# ---------------------------------------------------------------- 有机岸线与连续地形框架
_SHORE_BASE = None
_SHORE_FRAME = None


def _shore_base():
    """静态有机池岸：96 个 (x, y, nx, ny, s)。

    采用超椭圆(p=3.5)叠加多频湾曲，彻底消除直边矩形泳池感；
    同时保证全活动区(±545/±285)严格位于水线以内。
    """
    global _SHORE_BASE
    if _SHORE_BASE is None:
        n = 96
        rx, ry, p = 680.0, 396.0, 3.5
        raw = []
        for i in range(n):
            s = i / n
            th = s * math.tau
            ct, st = math.cos(th), math.sin(th)
            r_se = (abs(ct) ** p + abs(st) ** p) ** (-1.0 / p)
            cove = (1.0
                    - 0.024 * math.sin(th * 2.0 + 1.1)
                    - 0.015 * math.sin(th * 5.0 + 3.4)
                    - 0.008 * math.sin(th * 8.0 + 0.7))
            raw.append((rx * r_se * cove * ct, ry * r_se * cove * st, s))
        pts = []
        for i in range(n):
            x, y, s = raw[i]
            xp, yp, _ = raw[(i - 1) % n]
            xn, yn, _ = raw[(i + 1) % n]
            tx, ty = xn - xp, yn - yp
            L = math.hypot(tx, ty) or 1.0
            pts.append((x, y, -ty / L, tx / L, s))
        _SHORE_BASE = pts
    return _SHORE_BASE


def _shore_frame():
    """平滑后的岸线外法线框架：[(x, y, ox, oy, s)]，保证外扩永不自交或折返。"""
    global _SHORE_FRAME
    if _SHORE_FRAME is None:
        base = _shore_base()
        # 用椭圆规范化径向向量 (x/POND_W2, y/POND_H2) 作为基础外法线：
        # 对星形池岸而言严格朝外且在四角处完全光滑，绝不跨越池心。
        raw = []
        for (x, y, _nx, _ny, s) in base:
            ox = x / POND_W2
            oy = y / POND_H2
            L = math.hypot(ox, oy) or 1.0
            raw.append((ox / L, oy / L))
        n = len(raw)
        sm = list(raw)
        for _ in range(3):
            nxt = []
            for i in range(n):
                ox = 0.25 * sm[(i - 1) % n][0] + 0.5 * sm[i][0] + 0.25 * sm[(i + 1) % n][0]
                oy = 0.25 * sm[(i - 1) % n][1] + 0.5 * sm[i][1] + 0.25 * sm[(i + 1) % n][1]
                L = math.hypot(ox, oy) or 1.0
                nxt.append((ox / L, oy / L))
            sm = nxt
        _SHORE_FRAME = [(base[i][0], base[i][1], sm[i][0], sm[i][1], base[i][4])
                        for i in range(n)]
    return _SHORE_FRAME


def shore_line(t):
    """某一时刻的水线：静态岸线加轻微呼吸起伏。"""
    out = []
    for (bx, by, nx, ny, s) in _shore_base():
        lap = (2.4 * math.sin(s * math.tau * 3 - t * 1.05)
               + 1.3 * math.sin(s * math.tau * 7 + t * 0.7))
        out.append((bx + nx * lap, by + ny * lap, nx, ny, s))
    return out


def inside_shore(px, py):
    """点是否在静态水线以内(射线法)。"""
    pts = _shore_base()
    inside = False
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i][0], pts[i][1]
        x2, y2 = pts[(i + 1) % n][0], pts[(i + 1) % n][1]
        if (y1 > py) != (y2 > py):
            xc = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            if px < xc:
                inside = not inside
    return inside


# ---------------------------------------------------------------- 天空、远山与云朵
_SKY_CACHE = {}
_CLOUD_CACHE = {}


def _sky_strip(hy, w):
    """无条带的逐像素大气渐变天空缓存条。"""
    key = (hy, w)
    img = _SKY_CACHE.get(key)
    if img is None and hy > 0:
        f = np.linspace(0.0, 1.0, hy, dtype=np.float32)[:, None]
        c_top = np.array((68, 118, 168), np.float32)
        c_mid = np.array((148, 190, 218), np.float32)
        c_hor = np.array((232, 224, 196), np.float32)
        c_warm = np.array((244, 214, 172), np.float32)

        t1 = np.clip(f / 0.65, 0.0, 1.0) ** 0.9
        t2 = np.clip((f - 0.55) / 0.45, 0.0, 1.0) ** 1.15
        t3 = np.clip((f - 0.80) / 0.20, 0.0, 1.0) ** 1.3
        rgb = c_top * (1.0 - t1) + c_mid * t1
        rgb = rgb * (1.0 - t2) + c_hor * t2
        rgb = rgb * (1.0 - t3 * 0.6) + c_warm * (t3 * 0.6)
        arr = np.clip(rgb, 0, 255).astype(np.uint8)
        strip = pygame.image.frombuffer(arr.tobytes(), (1, hy), "RGB")
        img = pygame.transform.smoothscale(strip, (w, hy))
        if len(_SKY_CACHE) > 12:
            _SKY_CACHE.clear()
        _SKY_CACHE[key] = img
    return img


def _cloud_sprite(blobs=6, size=128):
    """预生成带亮顶与冷蓝阴影底的双色调积云贴图。"""
    key = (blobs, size)
    surf = _CLOUD_CACHE.get(key)
    if surf is None:
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        for i in range(blobs):
            f = (i + 0.5) / blobs
            cx = size * (0.18 + 0.64 * f)
            cy = size * (0.60 - 0.22 * math.sin(f * math.pi))
            r = size * (0.15 + 0.12 * math.sin(f * 2.4))
            # 冷蓝灰云底阴影
            for k in range(3, 0, -1):
                a = int(34 * (1 - k / 4.0) + 8)
                pygame.draw.circle(surf, (186, 206, 226, a),
                                   (int(cx + 2), int(cy + size * 0.06)), int(r * k / 3), 0)
            # 暖白受光云冠
            for k in range(4, 0, -1):
                a = int(52 * (1 - k / 5.0) + 12)
                pygame.draw.circle(surf, (255, 252, 246, a),
                                   (int(cx), int(cy)), int(r * k / 4), 0)
        _CLOUD_CACHE[key] = surf
    return surf


_CLOUDS = [(2.1, 900, 6200, 6), (3.4, 1350, 8200, 8), (4.6, 700, 5400, 5),
           (0.7, 1500, 7000, 9), (5.6, 1050, 6600, 6), (1.4, 1750, 9000, 7),
           (5.0, 820, 5800, 5), (2.9, 1200, 7600, 8)]


def draw_sky(surf, cam, t):
    """大气渐变天空 + 太阳辉光 + 远山薄雾轮廓 + 积云。"""
    hor = cam.project(cam.pos + cam.fwd * 3000)
    if hor is None:
        return
    w, h = surf.get_width(), surf.get_height()
    hy = clamp(int(hor[1]), 0, h)
    if hy > 0:
        sky = _sky_strip(hy, w)
        if sky is not None:
            surf.blit(sky, (0, 0))
    pygame.draw.rect(surf, (18, 48, 42), (0, hy, w, h - hy))

    # 太阳辉光
    sun = cam.project(V3(LIGHT_XY[0] * 2400, LIGHT_XY[1] * 2400, 620))
    if sun and sun[1] < hy + 60:
        glow = _cloud_sprite(4, 96)
        for k, alpha in ((7.5, 28), (3.8, 38), (1.7, 52)):
            r = int(92 * k / 4)
            img = pygame.transform.smoothscale(glow, (r * 2, r * 2))
            img.set_alpha(alpha)
            surf.blit(img, (int(sun[0] - r), int(sun[1] - r - 20)))

    # 飘动积云
    for (ang, height, radius, blobs) in _CLOUDS:
        drift = t * 18.0
        wx = math.cos(ang) * radius + drift
        wy = math.sin(ang) * radius * 0.6
        p = cam.project(V3(wx, wy, height))
        if p is None:
            continue
        sx, sy, depth = p
        if not (-220 < sx < w + 220 and -120 < sy < hy + 30):
            continue
        cw = cam.screen_radius(radius * 0.45, depth) * 2.0
        ch = cw * 0.42
        if cw < 8:
            continue
        img = pygame.transform.smoothscale(_cloud_sprite(blobs, 128),
                                           (max(8, int(cw)), max(8, int(ch))))
        img.set_alpha(155)
        surf.blit(img, (int(sx - cw / 2), int(sy - ch / 2)))

    # 远山薄雾轮廓（随水平视角平滑移动，消解地平线生硬直线）
    if hy > 12:
        yaw = math.atan2(cam.fwd.y, cam.fwd.x)
        for ridge_col, amp, freq, spd, base_off in (
            ((128, 158, 140), 26.0, 2.3, 1.0, 0.0),
            ((104, 138, 114), 16.0, 3.8, 1.4, 2.0),
        ):
            pts = [(0, hy + 4)]
            steps = 36
            for i in range(steps + 1):
                fx = i / steps
                ang = yaw * spd + fx * 2.4 + base_off
                elev = (0.45 + 0.35 * math.sin(ang * freq)
                        + 0.20 * math.cos(ang * (freq * 1.9) + 1.1))
                pts.append((int(fx * w), int(hy - elev * amp)))
            pts.append((w, hy + 4))
            pygame.draw.polygon(surf, ridge_col, pts)


# ---------------------------------------------------------------- 水面(有机距离场 + 焦散 + 阳光闪点)
WATER_Q = 2                              # 镜头静止时的采样步长(单位: 设计分辨率像素)
WATER_Q_MOVING = 3                       # 镜头运动时的采样步长(每帧重算, 采更稀)
DEEP = (26, 66, 58)                      # 池心深水
MID_WATER = (46, 102, 86)                # 中段翡翠绿
SHALLOW = (122, 162, 122)                # 近岸浅水(透出沙底)
SKY_REFLECT = (158, 194, 200)
_WATER_CACHE: dict = {}


def _shore_mask(q, w, h, cam):
    """有机岸线遮罩光栅化。"""
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    pts = []
    for (x, y, nx, ny, _s) in _shore_base():
        d = V3(x, y, 0.3) - cam.pos
        depth = max(cam.NEAR * 0.5, d.dot(cam.fwd))
        pts.append(((cam.cx + cam.focal * d.dot(cam.right) / depth) / q,
                    (cam.cy - cam.focal * d.dot(cam.up) / depth) / q))
    pygame.draw.polygon(surf, (255, 255, 255, 255), pts)
    return np.ascontiguousarray(pygame.surfarray.array_alpha(surf).T > 127)


def _organic_shallow_field(mask, iters=12):
    """从有机岸线遮罩扩散计算浅水过渡场：贴合每一个水湾，而非椭圆假边。"""
    d = mask.astype(np.float32)
    h, w = d.shape
    if h < 4 or w < 4:
        return d
    for _ in range(iters):
        # 同样的左到右求和顺序，只是改成原地累加：少分配 9 个整幅临时数组
        core = d[:-2, :-2].copy()
        core += d[:-2, 1:-1]
        core += d[:-2, 2:]
        core += d[1:-1, :-2]
        core += d[1:-1, 1:-1]
        core += d[1:-1, 2:]
        core += d[2:, :-2]
        core += d[2:, 1:-1]
        core += d[2:, 2:]
        core *= (1.0 / 9.0)
        np.copyto(d[1:-1, 1:-1], core, where=mask[1:-1, 1:-1])
    return np.clip(1.0 - d, 0.0, 1.0) ** 0.85


def _water_plane(cam, q=WATER_Q):
    """屏幕像素 → 水面世界坐标 + 有机浅水场 + 基础水色(按机位缓存)。

    q 以设计分辨率像素计, 实际步长 = q × view_scale(cam): 采样数不随 Retina 2x
    这类高像素密度视口成倍增长, 这块最贵的逐像素开销在 4K 屏上也不会翻倍。
    缓存项里同时存放焦散要用到的"只跟机位有关"的采样点与三角函数表, 每次动画
    更新只需叠加随时间变化的相位。
    """
    k = view_scale(cam)
    iters = 14 if float(q) == float(WATER_Q) else 9
    q = float(q) * k
    key = (round(cam.pos.x, 2), round(cam.pos.y, 2), round(cam.pos.z, 2),
           round(cam.fwd.x, 4), round(cam.fwd.y, 4), round(cam.fwd.z, 4),
           round(cam.right.x, 4), round(cam.right.y, 4), round(cam.right.z, 4),
           round(cam.up.x, 4), round(cam.up.y, 4), round(cam.up.z, 4),
           round(cam.focal, 1), cam.w, cam.h, round(q, 4))
    hit = _WATER_CACHE.get(key)
    if hit is not None:
        return hit
    w, h = max(1, int(cam.w // q)), max(1, int(cam.h // q))
    px = (np.arange(w) + 0.5) * q
    py = (np.arange(h) + 0.5) * q
    # 整个水色场用 float32 计算：世界坐标范围只有几千，精度足够，
    # 镜头运动时每帧都要重算这一块，float64 的超越函数要慢 5 倍以上
    X = ((px - cam.cx) / cam.focal).astype(np.float32)
    Y = (-(py - cam.cy) / cam.focal).astype(np.float32)
    rx, ry, rz = cam.right
    ux, uy, uz = cam.up
    fx, fy, fz = cam.fwd
    Dx = fx + X[None, :] * rx + Y[:, None] * ux
    Dy = fy + X[None, :] * ry + Y[:, None] * uy
    Dz = fz + X[None, :] * rz + Y[:, None] * uz
    with np.errstate(divide="ignore", invalid="ignore"):
        tt = np.where(Dz < -1e-4, -cam.pos.z / Dz, np.inf)
    tt = np.where(np.isfinite(tt), tt, 0.0).astype(np.float32)
    mask = _shore_mask(q, w, h, cam) & (tt > 0.0)
    shallow = _organic_shallow_field(mask, iters=iters)

    # 水色只在池内的采样点上计算（池外 alpha=0，颜色用不上），
    # 比在整幅网格上算少一半以上的工作量
    ys, xs = np.nonzero(mask)
    idx = (ys * w + xs).astype(np.intp)
    mtt = tt[ys, xs]
    mdx, mdy, mdz = Dx[ys, xs], Dy[ys, xs], Dz[ys, xs]
    mx = (cam.pos.x + mdx * mtt).astype(np.float32, copy=False)
    my = (cam.pos.y + mdy * mtt).astype(np.float32, copy=False)
    ms = shallow[ys, xs]
    graze = np.clip(1.0 - np.abs(mdz) / np.maximum(np.sqrt(mdx * mdx + mdy * mdy + mdz * mdz), 1e-6),
                    0.0, 1.0) ** 2.2

    # 中深过渡 + 浅水贴岸渐变
    rr = np.sqrt((mx / POND_W2) ** 2 + (my / POND_H2) ** 2)
    mid_f = np.clip(rr * 1.15 - 0.10, 0.0, 1.0)
    deep_c = np.array(DEEP, np.float32)
    mid_c = np.array(MID_WATER, np.float32)
    near_c = np.array(SHALLOW, np.float32)
    sky_c = np.array(SKY_REFLECT, np.float32)

    col = deep_c + (mid_c - deep_c) * mid_f[:, None]
    col = col + (near_c - col) * ms[:, None]
    # 浅滩水底淡淡沙斑纹理
    bed_mottle = 0.5 + 0.5 * np.sin(mx * 0.055 + np.cos(my * 0.042)) * np.cos(my * 0.062)
    col = col * (1.0 + 0.08 * ms * (bed_mottle - 0.5))[:, None]
    # 菲涅尔天空掠射反射
    col = col + (sky_c - col) * (graze * 0.28)[:, None]
    # 大尺度涌浪微光
    swell = 0.5 + 0.5 * np.sin(mx * 0.0046) * np.sin(my * 0.0054)
    col = col * (0.96 + 0.08 * swell)[:, None]

    base = np.zeros((h, w, 4), np.uint8)
    if xs.size:
        base[ys, xs, :3] = np.clip(col, 0, 255).astype(np.uint8)
        base[ys, xs, 3] = 255

    # 只跟机位有关、每帧都要用的量在这里一次算好
    box = ((int(xs.min() * q), int(ys.min() * q),
            int(xs.max() * q + q), int(ys.max() * q + q))
           if xs.size else (0, 0, 0, 0))
    hit = {"base": base, "size": (w, h), "q": q,
           "idx": idx,
           # u = mx*0.028 + 0.95·sin(my*0.011 + t·0.20) + 0.45·sin(mx*0.008 − t·0.13)
           "u0": mx * 0.028, "ua_s": np.sin(my * 0.011), "ua_c": np.cos(my * 0.011),
           "ub_s": np.sin(mx * 0.008), "ub_c": np.cos(mx * 0.008),
           # v = my*0.024 + 0.95·sin(mx*0.013 − t·0.17) + 0.45·sin(my*0.009 + t·0.15)
           "v0": my * 0.024, "va_s": np.sin(mx * 0.013), "va_c": np.cos(mx * 0.013),
           "vb_s": np.sin(my * 0.009), "vb_c": np.cos(my * 0.009),
           "gain": 0.46 * (0.28 + 0.72 * ms),
           "s1_a": mx * 0.052 + my * 0.071, "s1_b": np.sin(my * 0.02),
           "s2_a": mx * 0.083 - my * 0.044, "s2_b": np.cos(mx * 0.025),
           "box": box}
    if len(_WATER_CACHE) > 8:
        _WATER_CACHE.clear()
    _WATER_CACHE[key] = hit
    return hit


def _water_frame(wp, t):
    """在缓存的水色上叠加当前时刻的双层阳光焦散 + 斜向闪点, 返回 RGBA 字节数组。

    和角公式把 sin(相位 + t·ω) 拆成"缓存的 sin/cos(相位) × 标量", 每次更新从
    10 次超越函数降到 4 次; 整数次幂用连乘代替逐元素 pow()。
    """
    arr = wp["base"].copy()
    idx = wp["idx"]
    if idx.size == 0:
        return arr
    c1, s1p = math.cos(t * 0.20), math.sin(t * 0.20)
    c2, s2p = math.cos(t * 0.13), math.sin(t * 0.13)
    u = (wp["u0"] + 0.95 * (wp["ua_s"] * c1 + wp["ua_c"] * s1p)
         + 0.45 * (wp["ub_s"] * c2 - wp["ub_c"] * s2p))
    c3, s3p = math.cos(t * 0.17), math.sin(t * 0.17)
    c4, s4p = math.cos(t * 0.15), math.sin(t * 0.15)
    v = (wp["v0"] + 0.95 * (wp["va_s"] * c3 - wp["va_c"] * s3p)
         + 0.45 * (wp["vb_s"] * c4 + wp["vb_c"] * s4p))

    au = np.abs(np.sin(u))
    av = np.abs(np.sin(v))
    au2, av2 = au * au, av * av
    au4, av4 = au2 * au2, av2 * av2
    au8, av8 = au4 * au4, av4 * av4
    l1 = (au8 * au8) * au2                  # |sin u|^18
    l2 = (av8 * av8) * av2
    glow = np.clip(l1 + l2 + 1.6 * l1 * l2, 0.0, 1.0) * wp["gain"]

    # 非对称斜向微光涟漪闪点（避免规则网格点阵）
    s1 = np.sin(wp["s1_a"] + (t * 1.35) + wp["s1_b"])
    s2 = np.cos(wp["s2_a"] - t * 1.15 + wp["s2_b"])
    cc = np.clip(s1 * s2, 0.0, 1.0)
    cc2 = cc * cc
    cc4 = cc2 * cc2
    sparkle = ((cc4 * cc4) * cc4) * cc2 * 0.28   # clip(s1·s2)^14

    sub = arr.reshape(-1, 4)[idx]
    rgb = sub[:, :3].astype(np.float32)
    glint = np.array(GLINT, np.float32)
    rgb += (glint - rgb) * np.clip(glow * 0.36 + sparkle * 0.25, 0.0, 0.65)[:, None]
    sub[:, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    arr.reshape(-1, 4)[idx] = sub
    return arr


def draw_pond(painter, cam, t, moving=False):
    """逐像素解析水面(有机浅滩 + 双层阳光焦散 + 波峰闪点) + 呼吸水线泡沫。"""
    wp = _water_plane(cam, WATER_Q_MOVING if moving else WATER_Q)
    st = wp
    if st.get("surf") is None or st.get("age", 0) >= 4:
        arr = _water_frame(wp, t)
        surf = pygame.image.frombuffer(arr.tobytes(), wp["size"], "RGBA")
        img = pygame.transform.smoothscale(surf, (cam.w, cam.h))
        # 转成显示格式：RGBA 字节序表面整幅贴回屏幕会走逐像素慢速混合
        if pygame.display.get_init():
            try:
                img = img.convert_alpha()
            except pygame.error:
                pass
        st["surf"] = img
        st["age"] = 0
    st["age"] = st.get("age", 0) + 1
    img, (bx0, by0, bx1, by1) = st["surf"], wp["box"]
    if bx1 > bx0:
        rect = pygame.Rect(bx0, by0, bx1 - bx0, by1 - by0).clip(pygame.Rect(0, 0, cam.w, cam.h))
        painter.add(1e9, lambda s, img=img, rect=rect: s.blit(img, rect.topleft, rect),
                    Painter.WATER)

    # 水岸呼吸浅波细边（柔和半水色，避免生硬白框）
    shore = shore_line(t)
    n_s = len(shore)
    for i in range(n_s):
        x0, y0, nx0, ny0, _ = shore[i]
        x1, y1, nx1, ny1, _ = shore[(i + 1) % n_s]
        flat_polygon(painter, cam,
                     [V3(x0, y0, 0.34), V3(x1, y1, 0.34),
                      V3(x1 + nx1 * 1.8, y1 + ny1 * 1.8, 0.34),
                      V3(x0 + nx0 * 1.8, y0 + ny0 * 1.8, 0.34)],
                     mix(SHALLOW, FOAM, 0.34), layer=Painter.BANK)


# ---------------------------------------------------------------- 连续有机 3D 地形(告别直角箱壁)
def _terrain_rings():
    """基于 _shore_frame() 构造从水底延伸至远方草地的有机 3D 环带网格顶点。"""
    frame = _shore_frame()
    # (基准外扩距离, 波幅, 频率, 相位, z基准, z波幅, 颜色)
    specs = (
        (-16.0, 0.0, 1, 0.0, -3.5, 0.0, (124, 118, 86)),                 # 0: 水下沙底
        (0.0,   0.0, 1, 0.0,  0.22, 0.0, SAND_WET),                      # 1: 湿沙水线
        (24.0,  4.5, 7, 0.8,  5.6, 1.0, mix(SAND_WET, SAND, 0.65)),      # 2: 沙岸斜坡
        (56.0,  8.0, 5, 1.4, BANK_H, 1.6, (108, 144, 68)),               # 3: 草岸坡顶
        (135.0, 12.0, 4, 0.3, BANK_H + 0.6, 1.2, MEADOW),                # 4: 近池草坪
        (460.0, 18.0, 3, 2.0, BANK_H + 1.0, 1.0, (98, 136, 70)),         # 5: 中景缓坡草地
        (1250.0, 0.0, 1, 0.0, BANK_H + 1.2, 0.0, (124, 152, 108)),        # 6: 远方浅雾草地
        (3600.0, 0.0, 1, 0.0, BANK_H + 1.2, 0.0, (166, 184, 158)),       # 7: 天际草地边缘（融入地平雾）
    )
    rings = []
    for off, amp, freq, ph, zb, zamp, col in specs:
        ring = []
        for idx, (x, y, ox, oy, s) in enumerate(frame):
            d = off + amp * math.sin(s * math.tau * freq + ph)
            z = zb + zamp * math.sin(s * math.tau * max(1, freq - 1) + ph * 1.3)
            # 远环逐渐转向纯径向，保持外围圆整不交叉
            if off > 100.0:
                rl = math.hypot(x, y) or 1.0
                rx, ry = x / rl, y / rl
                blend = clamp((off - 100.0) / 400.0, 0.0, 1.0)
                ux = ox * (1.0 - blend) + rx * blend
                uy = oy * (1.0 - blend) + ry * blend
                ul = math.hypot(ux, uy) or 1.0
                ux, uy = ux / ul, uy / ul
            else:
                ux, uy = ox, oy
            g = (_hash01(idx, int(off + 100), 31) - 0.5) * 0.08
            c = mix(col, (240, 244, 224) if g > 0 else (56, 78, 44), abs(g))
            ring.append((V3(x + ux * d, y + uy * d, z), c))
        rings.append(ring)
    return rings


_TERRAIN_CACHE = None


def _get_terrain_rings():
    global _TERRAIN_CACHE
    if _TERRAIN_CACHE is None:
        _TERRAIN_CACHE = _terrain_rings()
    return _TERRAIN_CACHE


def draw_beach_base(painter, cam):
    """水线内湿润浅滩（绘制在水面层，与岸坡无缝衔接）。"""
    rings = _get_terrain_rings()
    r0, r1 = rings[0], rings[1]
    n = len(r0)
    verts = [p for p, _ in r0] + [p for p, _ in r1]
    faces = []
    for i in range(n):
        i1 = (i + 1) % n
        col = mix(r0[i][1], r1[i][1], 0.5)
        faces.append(((i, i1, n + i1, n + i), col))
    draw_mesh(painter, cam, verts, faces, layer=Painter.WATER, cull=False,
              spec=0.05, rim=0.0)


class Ripples:
    """扩散涟漪：3D 水面上的圆环（外圈 sunlit 亮边 + 内圈微暗水谷）。"""

    def __init__(self):
        self.items = []

    def add(self, pos, strength=1.0):
        for i, delay in enumerate((0.0, 0.16, 0.36)):
            self.items.append({"pos": pygame.math.Vector2(pos), "r": 5 + i * 7,
                               "speed": 52 + 26 * strength, "life": 1.0,
                               "strength": strength, "delay": delay})

    def update(self, dt):
        keep = []
        for it in self.items:
            if it["delay"] > 0:
                it["delay"] -= dt
                keep.append(it)
                continue
            it["r"] += it["speed"] * dt
            it["life"] -= dt * 1.15
            if it["life"] > 0:
                keep.append(it)
        self.items = keep

    def draw(self, painter, cam):
        for it in self.items:
            if it["delay"] > 0:
                continue
            k = max(0.0, min(1.0, it["life"] * min(1.0, it["strength"] + 0.3)))
            ring = [V3(it["pos"].x + it["r"] * math.cos(a),
                       it["pos"].y + it["r"] * math.sin(a), 0.8)
                    for a in [math.tau * i / 28 for i in range(29)]]
            polyline(painter, cam, ring, mix(shade(FOAM, 0.55), FOAM, k),
                     2 if k > 0.5 else 1, layer=1)
            if k > 0.35:
                inner = [V3(it["pos"].x + (it["r"] - 3.2) * math.cos(a),
                            it["pos"].y + (it["r"] - 3.2) * math.sin(a), 0.74)
                         for a in [math.tau * i / 22 for i in range(23)]]
                polyline(painter, cam, inner, mix(WATER_S, GLINT, 0.28 * k), 1, layer=1)


# ---------------------------------------------------------------- 微翘荷叶与三层雕塑荷花
class LilyPad3D:
    """植物学荷叶：圆润微波浪边缘 + V 形裂口 + 卷边红褐叶缘 + 放射叶脉 + 晶亮水珠 + 三层立体荷花。"""

    def __init__(self, pos, r, with_flower=False):
        self.pos = pygame.math.Vector2(pos)
        self.r = r
        self.phase = random.uniform(0, math.tau)
        self.notch = random.uniform(0, math.tau)
        self.flower = with_flower
        self.tone = random.uniform(0.90, 1.12)
        self.marks = [(random.uniform(0, math.tau), random.uniform(0.2, 0.72),
                       random.uniform(1.6, 3.0), random.random() < 0.5)
                      for _ in range(7)]
        self.veins = [random.uniform(-0.22, 0.22) for _ in range(8)]
        self.drops = [(self.notch + random.uniform(0.9, 5.2),
                       random.uniform(0.28, 0.68), random.uniform(1.1, 1.8))
                      for _ in range(3)]
        self.dip = 0.0
        self.dip_v = 0.0

    def bump(self, strength=1.0):
        """青蛙落叶时触发弹簧下沉回弹。"""
        self.dip_v -= 18.0 * strength

    def update(self, dt):
        if abs(self.dip) > 1e-3 or abs(self.dip_v) > 1e-3:
            acc = -95.0 * self.dip - 6.8 * self.dip_v
            self.dip_v += acc * dt
            self.dip = clamp(self.dip + self.dip_v * dt, -4.5, 2.5)
        else:
            self.dip = self.dip_v = 0.0

    def leaf_pts(self, z, scale=1.0, cup=0.0):
        pts = [V3(self.pos.x, self.pos.y, z)]
        a0 = self.notch + 0.26
        steps = 36
        for i in range(steps + 1):
            f = i / steps
            a = a0 + (math.tau - 0.52) * f
            # 叶片边缘轻微天然波浪，末端(靠近缺口处)平滑收进
            edge_wob = 1.0 + 0.025 * math.sin(f * math.tau * 7 + self.phase)
            lip_z = z + cup * (1.0 if 0.04 < f < 0.96 else 0.45)
            pts.append(V3(self.pos.x + math.cos(a) * self.r * scale * edge_wob,
                          self.pos.y + math.sin(a) * self.r * 0.92 * scale * edge_wob,
                          lip_z))
        return pts

    def surface_dist(self, pos):
        dx = pos.x - self.pos.x
        dy = (pos.y - self.pos.y) / 0.92
        return math.hypot(dx, dy) - self.r

    def height_at(self, pos, t):
        if self.surface_dist(pos) < 0:
            return max(0.2, PAD_TOP + math.sin(t * 1.2 + self.phase) * 1.6 + self.dip)
        return 0.0

    def draw(self, painter, cam, t):
        bob = math.sin(t * 1.2 + self.phase) * 1.6 + self.dip
        z = max(0.3, PAD_TOP + bob)
        base = shade((58, 128, 62), self.tone)
        # 柔光叶影
        soft_shadow(painter, cam, V3(self.pos.x + 4, self.pos.y + 5, 0.25),
                    self.r * 1.04, self.r * 0.95, 0.72, bias=-4, layer=3)
        # 微翘铜褐叶背底边
        flat_polygon(painter, cam,
                     self.leaf_pts(z - 0.25, 1.022, cup=0.58),
                     shade((106, 70, 56), self.tone), bias=-1.4, layer=3, aa=True)
        # 主叶面（带外缘微翘 0.85 立体杯感）
        dome(painter, cam, self.leaf_pts(z, 1.0, cup=0.85), base, bias=-1.0, layer=3,
             color_top=add_light(base, 0.12), sheen=0.22, steps=5, spread=0.10)
        flat_polygon(painter, cam, self.leaf_pts(z + 0.45, 0.86, cup=0.35),
                     add_light(base, 0.08), bias=0.45, layer=3, aa=True)
        flat_polygon(painter, cam, self.leaf_pts(z + 0.75, 0.56, cup=0.10),
                     add_light(base, 0.14), bias=0.55, layer=3)
        # 亮绿卷边叶缘圈
        rim_pts = self.leaf_pts(z + 0.85, 0.995, cup=0.85)[1:]
        polyline(painter, cam, rim_pts, mix(base, (198, 232, 152), 0.44), 2,
                 layer=3, bias=0.65)
        # 放射分支叶脉
        for idx, dv in enumerate(self.veins):
            ang = self.notch + 0.65 + idx * (math.tau - 1.3) / 7.5 + dv * 0.35
            mid = V3(self.pos.x + math.cos(ang) * self.r * 0.46,
                     self.pos.y + math.sin(ang) * self.r * 0.42, z + 0.28)
            tip = V3(self.pos.x + math.cos(ang) * self.r * 0.82,
                     self.pos.y + math.sin(ang) * self.r * 0.75, z + 0.55)
            segment(painter, cam, V3(self.pos.x, self.pos.y, z + 0.85), mid,
                    mix(base, (176, 222, 136), 0.48), 2, bias=0.72, layer=3)
            segment(painter, cam, mid, tip, mix(base, (162, 210, 126), 0.28), 1,
                    bias=0.72, layer=3)
            # 末端 Y 型分叉细脉
            for sgn in (-1, 1):
                sub_a = ang + sgn * 0.22
                sub_t = V3(self.pos.x + math.cos(sub_a) * self.r * 0.88,
                           self.pos.y + math.sin(sub_a) * self.r * 0.81, z + 0.65)
                segment(painter, cam, mid.lerp(tip, 0.65), sub_t,
                        mix(base, (158, 204, 124), 0.22), 1, bias=0.72, layer=3)

        for (ma, md, mr, dark) in self.marks:
            px = self.pos.x + math.cos(ma) * self.r * md
            py = self.pos.y + math.sin(ma) * self.r * 0.86 * md
            col = mix(base, (34, 76, 38), 0.52) if dark else mix(base, (148, 204, 118), 0.40)
            flat_polygon(painter, cam,
                         [V3(px + math.cos(a) * mr, py + math.sin(a) * mr * 0.8, z + 0.25)
                          for a in [math.tau * i / 6 for i in range(6)]],
                         col, bias=0.35, layer=3)

        # 荷叶上晶莹露珠
        for da, dd, dr in self.drops:
            dx = self.pos.x + math.cos(da) * self.r * dd
            dy = self.pos.y + math.sin(da) * self.r * 0.88 * dd
            sphere(painter, cam, V3(dx, dy, z + 0.9), dr, (206, 236, 232),
                   bias=0.78, layer=3, sheen=1.2)

        if self.flower:
            self._draw_flower(painter, cam, z)

    def _draw_flower(self, painter, cam, z):
        """雕塑感三层立体荷花：外层绿萼片 + 粉白渐变曲面花瓣(三圈) + 金黄莲蓬与雄蕊冠。"""
        cx, cy = self.pos
        verts = []
        faces = []

        def add_petal(ang, r0, r_mid, r_tip, w_base, w_mid, z0, z_mid, z_tip,
                      c_base, c_mid, c_tip):
            ca, sa = math.cos(ang), math.sin(ang)
            tx, ty = -sa, ca
            b = len(verts)
            verts.extend([
                V3(cx + ca * r0 - tx * w_base * 0.5, cy + sa * r0 - ty * w_base * 0.5, z + z0),
                V3(cx + ca * r0 + tx * w_base * 0.5, cy + sa * r0 + ty * w_base * 0.5, z + z0),
                V3(cx + ca * r_mid - tx * w_mid * 0.65, cy + sa * r_mid - ty * w_mid * 0.65, z + z_mid + 0.4),
                V3(cx + ca * r_mid + tx * w_mid * 0.65, cy + sa * r_mid + ty * w_mid * 0.65, z + z_mid + 0.4),
                V3(cx + ca * r_tip, cy + sa * r_tip, z + z_tip),
            ])
            faces.append(((b + 0, b + 1, b + 3, b + 2), mix(c_base, c_mid, 0.55)))
            faces.append(((b + 2, b + 3, b + 4), mix(c_mid, c_tip, 0.65)))

        # 底层 5 片嫩绿花萼
        for i in range(5):
            a = math.tau * i / 5 + self.phase
            add_petal(a, 1.8, 6.2, 9.2, 2.8, 3.2, 1.4, 2.2, 1.8,
                      (78, 128, 60), (96, 146, 72), (124, 162, 88))
        # 外层 7 片舒展大花瓣(乳白基→柔粉尖)
        for i in range(7):
            a = math.tau * i / 7 + self.phase + 0.2
            add_petal(a, 2.0, 7.2, 11.4, 3.2, 4.2, 2.0, 5.2, 7.6,
                      (252, 236, 240), (244, 186, 210), (234, 134, 174))
        # 中层 6 片微翘花瓣(柔粉→艳粉尖)
        for i in range(6):
            a = math.tau * i / 6 + self.phase * 1.3 + 0.55
            add_petal(a, 1.6, 5.4, 8.6, 2.8, 3.6, 2.8, 7.0, 10.6,
                      (254, 226, 236), (246, 170, 202), (232, 114, 164))
        # 内层 4 片半抱花苞瓣
        for i in range(4):
            a = math.tau * i / 4 + self.phase * 0.7 + 0.9
            add_petal(a, 1.1, 3.4, 5.2, 2.2, 2.8, 3.6, 8.6, 12.2,
                      (255, 238, 244), (250, 192, 218), (240, 144, 184))

        draw_mesh(painter, cam, verts, faces, layer=3, bias=0.40, cull=False,
                  spec=0.14, rim=0.12)

        # 金黄莲蓬与一圈雄蕊
        pod_z = z + 8.6
        sphere(painter, cam, V3(cx, cy, pod_z), 2.5, (236, 200, 92),
               bias=0.52, layer=3, sheen=0.4)
        for i in range(6):
            sa = math.tau * i / 6 + self.phase
            sphere(painter, cam, V3(cx + math.cos(sa) * 1.3, cy + math.sin(sa) * 1.3, pod_z + 1.4),
                   0.42, (124, 92, 34), bias=0.58, layer=3, sheen=0.1)
        for i in range(12):
            sa = math.tau * i / 12 + self.phase * 0.5
            sphere(painter, cam, V3(cx + math.cos(sa) * 2.9, cy + math.sin(sa) * 2.9, pod_z + 0.4),
                   0.55, (252, 218, 86), bias=0.55, layer=3, sheen=0.3)


class FoodCrumb:
    """荷叶上的成熟果肉食饵碎屑：光泽琥珀莓果粒，被啃食后缩小，2.5~4 秒后长回来。"""

    CAPACITY = 1

    def __init__(self, pad, side=None):
        self.pad = pad
        self.amount = 0.0
        self.timer = random.uniform(0.5, 3.0)
        self.offset = pygame.math.Vector2(0, 0)
        self.claims = 0
        self.feeders = 0
        self.waiters = []
        self.seated = set()
        self.side = side
        self.seed_off = random.uniform(0, 6.28)
        self.respawn()

    def seats_for(self, dist):
        closer = sum(1 for (d, _fid, eating) in self.waiters if not eating and d < dist)
        return max(0, self.CAPACITY - self.feeders - closer)

    def full(self, for_fly=None):
        dist = for_fly.pos.distance_to(self.pos()) if for_fly is not None else 0.0
        return self.seats_for(dist) <= 0

    def respawn(self):
        self.amount = 6.0
        if self.side is None:
            a = random.uniform(0, math.tau)
        else:
            a = self.side * math.pi + random.uniform(-0.6, 0.6)
        d = random.uniform(0.15, 0.5) * self.pad.r if not self.pad.flower \
            else random.uniform(0.55, 0.8) * self.pad.r
        self.offset = pygame.math.Vector2(math.cos(a) * d, math.sin(a) * d * 0.9)

    def bite(self, dt):
        self.amount = max(0.0, self.amount - dt * 0.8)
        if self.amount <= 0:
            self.timer = random.uniform(2.5, 4.0)
            return True
        return False

    def pos(self):
        return self.pad.pos + self.offset

    def draw(self, painter, cam, t):
        if self.amount <= 0:
            return
        s = 0.45 + 0.55 * self.amount / 6.0
        k = 1.45
        cx, cy = self.pos()
        soft_shadow(painter, cam, V3(cx + 1.2, cy + 1.2, PAD_TOP + 0.8), 5.2 * k * s,
                    3.8 * k * s, 0.58, bias=0.05, layer=Painter.MAIN)
        grains = (
            (0.0, 0.0, 2.35, (192, 118, 52)),
            (2.8, 1.8, 1.85, (176, 98, 44)),
            (-2.8, 1.4, 1.80, (206, 138, 62)),
            (0.9, -2.7, 1.68, (184, 108, 48)),
            (-1.2, -1.3, 1.30, (226, 166, 86)),
        )
        for dx, dy, rr, col in grains:
            sphere(painter, cam, V3(cx + dx * k * s, cy + dy * k * s, PAD_TOP + 1.3),
                   rr * k * s, col, bias=0.22, layer=Painter.MAIN, sheen=0.85)
        sphere(painter, cam, V3(cx - 0.8 * k * s, cy - 0.8 * k * s, PAD_TOP + 2.4),
               0.85 * k * s, (250, 224, 180), bias=0.28, layer=Painter.MAIN, sheen=0.0)


def make_pads(n=6):
    pads, tries = [], 0
    while len(pads) < n and tries < 500:
        tries += 1
        pos = pygame.math.Vector2(random.uniform(-POND_W2 + 150, POND_W2 - 150),
                                  random.uniform(-POND_H2 + 130, POND_H2 - 130))
        if all(p.pos.distance_to(pos) > 200 for p in pads):
            pads.append(LilyPad3D(pos, random.uniform(46, 66), with_flower=random.random() < 0.45))
    return pads


def make_duckweed(n=16):
    """浮萍：三叶簇生漂在水面，只落在水线以内。"""
    clusters = []
    for _ in range(n):
        for _try in range(24):
            x = random.uniform(-POND_W2 + 40, POND_W2 - 40)
            y = random.uniform(-POND_H2 + 40, POND_H2 - 40)
            if inside_shore(x, y):
                break
        else:
            continue
        dots = [(random.uniform(-4.8, 4.8), random.uniform(-4.8, 4.8),
                 random.uniform(1.0, 2.2), random.uniform(0, math.tau))
                for _ in range(random.randint(4, 7))]
        clusters.append({"x": x, "y": y, "dots": dots, "phase": random.uniform(0, math.tau)})
    return clusters


def draw_duckweed(painter, cam, t, clusters):
    for cl in clusters:
        drift = math.sin(t * 0.22 + cl["phase"]) * 3.0
        for dx, dy, r, rot in cl["dots"]:
            px, py = cl["x"] + dx + drift, cl["y"] + dy
            top = (126, 192, 92) if (dx + dy) > 0 else (98, 166, 78)
            flat_polygon(painter, cam,
                         [V3(px + math.cos(rot + a) * r * 1.15,
                             py + math.sin(rot + a) * r * 0.95, 0.18)
                          for a in [math.tau * i / 7 for i in range(7)]],
                         shade(top, 0.68), bias=-0.2, layer=1)
            flat_polygon(painter, cam,
                         [V3(px + math.cos(rot + a) * r, py + math.sin(rot + a) * r * 0.85, 0.28)
                          for a in [math.tau * i / 7 for i in range(7)]],
                         top, bias=0.2, layer=1)


# ---------------------------------------------------------------- 岸边布景：苔藓巨岩、分层灌木、摇曳芦苇与野花
def make_bank_props():
    """沿有机岸线轮廓自然簇生摆放苔岩、卵石、灌木丛、芦苇香蒲与岸草。"""
    rng = random.Random(24)
    frame = _shore_frame()
    n_f = len(frame)
    rocks, grass, reeds, bushes, pebbles, flowers = [], [], [], [], [], []

    def shore_pt(idx, off):
        x, y, ox, oy, _ = frame[idx % n_f]
        return x + ox * off, y + oy * off

    # 1. 岸线苔藓巨岩（顺着有机水湾散布，北/东/西岸多，南岸稀疏不挡视角）
    for i in range(0, n_f, 4):
        x, y, ox, oy, s = frame[i]
        is_south = y < -POND_H2 + 70 and abs(x) < POND_W2 - 90
        if is_south and rng.random() < 0.72:
            continue
        if rng.random() < 0.35:
            continue
        off = rng.uniform(12.0, 26.0)
        rx, ry = shore_pt(i, off)
        rr = rng.uniform(9.0, 17.0)
        rcol = rng.choice(((136, 134, 122), (148, 142, 128), (124, 126, 118)))
        rocks.append((rx, ry, rr, rcol, rng.uniform(0, 100.0)))

    # 2. 岸坡背后分层灌木丛（自然成丛簇生，远岸茂密、近岸南侧低矮留视野）
    for i in range(1, n_f, 4):
        x, y, ox, oy, s = frame[i]
        is_south = y < -POND_H2 + 80 and abs(x) < POND_W2 - 60
        if is_south:
            continue
        if rng.random() < 0.22:
            continue
        off = rng.uniform(56.0, 96.0)
        bx, by = shore_pt(i, off)
        br = rng.uniform(28.0, 54.0)
        bc = rng.choice(((64, 108, 52), (76, 120, 58), (58, 98, 48)))
        bushes.append((bx, by, br, bc, rng.uniform(0, 100.0)))

    # 3. 芦苇与香蒲（沿水湾成丛分布，南岸仅角落留几丛）
    for i in range(0, n_f, 2):
        x, y, ox, oy, s = frame[i]
        is_south = y < -POND_H2 + 65 and abs(x) < POND_W2 - 110
        if is_south:
            continue
        clump = 0.5 + 0.5 * math.sin(s * math.tau * 7 + 0.4)
        if rng.random() > (0.45 + 0.50 * clump):
            continue
        count = 2 if clump > 0.65 else 1
        for _ in range(count):
            off = rng.uniform(16.0, 38.0)
            rx, ry = shore_pt(i, off)
            rx += rng.uniform(-6, 6)
            ry += rng.uniform(-6, 6)
            reeds.append((rx, ry, rng.uniform(52, 98), rng.random() < 0.34,
                          rng.random() < 0.25, rng.uniform(0, math.tau)))

    # 4. 岸草丛
    for _ in range(75):
        idx = rng.randrange(n_f)
        x, y, ox, oy, _ = frame[idx]
        if y < -POND_H2 + 65 and abs(x) < POND_W2 - 100 and rng.random() < 0.7:
            continue
        off = rng.uniform(22.0, 56.0)
        gx, gy = shore_pt(idx, off)
        grass.append(((gx + rng.uniform(-8, 8), gy + rng.uniform(-8, 8)),
                      rng.uniform(11, 22), rng.uniform(0, math.tau)))

    # 5. 湿沙滩卵石
    for _ in range(85):
        idx = rng.randrange(n_f)
        off = rng.uniform(5.0, 30.0)
        px, py = shore_pt(idx, off)
        pebbles.append((px + rng.uniform(-5, 5), py + rng.uniform(-5, 5),
                        rng.uniform(1.4, 3.2),
                        rng.choice(((174, 162, 140), (144, 136, 120), (192, 180, 154)))))

    # 6. 岸边野花点缀（含白雏菊、金毛茛与淡紫野花）
    for _ in range(60):
        idx = rng.randrange(n_f)
        x, y, _, _, _ = frame[idx]
        if y < -POND_H2 + 70 and abs(x) < POND_W2 - 100:
            continue
        off = rng.uniform(44.0, 165.0)
        fx, fy = shore_pt(idx, off)
        flowers.append((fx + rng.uniform(-14, 14), fy + rng.uniform(-14, 14),
                        rng.choice(((250, 246, 226), (252, 218, 92), (222, 198, 244)))))

    # 7. 岸边紫鸢尾花丛（紧邻芦苇丛与水湾）
    irises = []
    for i in range(3, n_f, 7):
        x, y, _, _, _ = frame[i]
        if y < -POND_H2 + 75 and abs(x) < POND_W2 - 90:
            continue
        if rng.random() < 0.35:
            continue
        off = rng.uniform(24.0, 42.0)
        ix, iy = shore_pt(i, off)
        irises.append((ix, iy, rng.uniform(18.0, 27.0), rng.uniform(0, math.tau),
                       rng.choice(((126, 98, 206), (104, 122, 218), (156, 114, 214)))))

    # 8. 风化苔藓汀步石（北岸与西北岸坡点缀）
    stones = []
    for idx in (48, 52, 62, 66):
        sx, sy = shore_pt(idx, rng.uniform(32.0, 44.0))
        stones.append((sx, sy, rng.uniform(11.0, 15.0), rng.uniform(0, math.tau)))

    return {"rocks": rocks, "grass": grass, "reeds": reeds, "bushes": bushes,
            "pebbles": pebbles, "flowers": flowers, "irises": irises, "stones": stones}


def _terrain_height_at(px, py):
    """估算岸边点 (px, py) 的近似地形高度(让石/灌木/草稳稳落地)。"""
    d_in = min(POND_W2 - abs(px), POND_H2 - abs(py))
    if d_in > -15:
        return clamp((-d_in) * 0.35 + 3.0, 1.5, BANK_H + 1.0)
    return BANK_H + 1.2


def _draw_mossy_rock(painter, cam, rx, ry, rr, rcol, seed, z_base):
    """用 SoftZCanvas 雕刻单块或双拼苔藓河石：花岗岩麻点 + 顶面天鹅绒青苔。"""
    soft_shadow(painter, cam, V3(rx + rr * 0.40, ry + rr * 0.32, z_base + 0.3),
                rr * 1.15, rr * 0.85, 0.62, bias=-0.4, layer=Painter.BANK)

    canvas = SoftZCanvas(cam, V3(rx, ry, z_base), V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1),
                         scale=1.0, bound_r=rr * 1.9, max_res=72, ss_small=1.3)
    if not canvas.active:
        return
    ang = seed * 1.37
    ca, sa = math.cos(ang), math.sin(ang)
    rot = ((ca, -sa, 0.0), (sa, ca, 0.0), (0.0, 0.0, 1.0))
    canvas.add_ellipsoid((0.0, 0.0, rr * 0.25), (rr * 1.08, rr * 0.84, rr * 0.62),
                         rot_mat=rot, col=rcol, spec=0.14, mat=0, blend=0.0)
    canvas.add_ellipsoid((rr * 0.42 * ca, rr * 0.42 * sa, rr * 0.14),
                         (rr * 0.62, rr * 0.56, rr * 0.44),
                         col=shade(rcol, 0.92), spec=0.14, mat=0, blend=rr * 0.32)
    canvas.add_ellipsoid((-rr * 0.55 * sa, rr * 0.50 * ca, rr * 0.06),
                         (rr * 0.42, rr * 0.36, rr * 0.26),
                         col=shade(rcol, 0.84), spec=0.12, mat=0, blend=0.0)

    base_c = np.array(rcol, np.float32)
    moss_c = np.array((86, 128, 54), np.float32)
    wet_c = np.array(shade(rcol, 0.55), np.float32)

    def rock_shade(p, n, mat, col, spec, ao):
        px, py, pz = p[:, 0], p[:, 1], p[:, 2]
        nz = n[:, 2]
        # 岩石麻点微凸纹理
        grain = np.sin(px * 0.8 + seed) * np.cos(py * 0.9 - seed) + 0.5 * np.sin(pz * 1.6)
        n[:, 0] += 0.10 * np.cos(px * 1.1 + py * 0.7)
        n[:, 1] += 0.10 * np.sin(py * 1.2 - px * 0.6)
        rc = base_c * (1.0 + 0.10 * grain)[:, None]

        # 顶面青苔盖
        moss_n = nz + 0.14 * np.sin(px * 0.5 + seed) * np.cos(py * 0.5)
        mf = np.clip((moss_n - 0.50) / 0.24, 0.0, 1.0) * np.clip((pz - rr * 0.18) / (rr * 0.30), 0.0, 1.0)
        rc = rc * (1.0 - 0.85 * mf)[:, None] + moss_c * (0.85 * mf)[:, None]

        # 底部湿润深色边
        wf = np.clip((rr * 0.18 - pz) / (rr * 0.25), 0.0, 1.0)
        rc = rc * (1.0 - 0.5 * wf)[:, None] + wet_c * (0.5 * wf)[:, None]
        col[:] = rc
        spec[:] = np.where(mf > 0.4, 0.05, 0.14)

    canvas.finish(painter, layer=Painter.BANK, bias=0.2, shade_fn=rock_shade,
                  sss=0.0, rim=0.05, shininess=12.0)


def _draw_sculpted_bush(painter, cam, bx, by, br, bc, seed, z_base):
    """用 SoftZCanvas 雕刻多层次丰盈灌木丛：内部深荫 + 凹凸叶冠微纹理 + 阳光嫩梢。"""
    if br > 34:
        soft_shadow(painter, cam, V3(bx + br * 0.35, by + br * 0.28, z_base + 0.4),
                    br * 1.05, br * 0.78, 0.58, bias=-0.4, layer=Painter.BANK)

    canvas = SoftZCanvas(cam, V3(bx, by, z_base), V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1),
                         scale=1.0, bound_r=br * 1.65, max_res=86, ss_small=1.2)
    if not canvas.active:
        return

    # 8 团不规则叶簇融合成有机的自然灌木冠
    puffs = (
        (0.0,   0.0,   0.52, 0.78, 0.72, 0.64),
        (0.45,  0.18,  0.40, 0.52, 0.48, 0.44),
        (-0.46, -0.16, 0.36, 0.50, 0.46, 0.42),
        (0.12,  -0.46, 0.38, 0.48, 0.48, 0.42),
        (-0.18, 0.46,  0.44, 0.48, 0.46, 0.44),
        (0.24,  0.22,  0.76, 0.44, 0.42, 0.38),
        (-0.22, -0.14, 0.72, 0.42, 0.40, 0.36),
    )
    for idx, (dx, dy, dz, rxk, ryk, rzk) in enumerate(puffs):
        ang = seed * 1.7 + idx * 1.1
        jit = 0.88 + 0.22 * math.sin(ang)
        canvas.add_ellipsoid((dx * br, dy * br, dz * br * 0.85),
                             (br * rxk * jit, br * ryk * jit, br * rzk * jit),
                             col=bc, spec=0.06, mat=0,
                             blend=0.0 if idx == 0 else br * 0.20,
                             ao_crease=0.28)

    base_c = np.array(bc, np.float32)
    dark_c = np.array(shade(bc, 0.46), np.float32)
    tip_c = np.array(add_light(bc, 0.26), np.float32)

    def bush_shade(p, n, mat, col, spec, ao):
        px, py, pz = p[:, 0], p[:, 1], p[:, 2]
        # 高频树叶团簇微凹凸，打破光滑球面感
        f1 = np.sin(px * 0.36 + seed) * np.cos(py * 0.36 - seed)
        f2 = np.sin(pz * 0.44 + px * 0.25)
        n[:, 0] += 0.24 * np.cos(px * 0.42 + py * 0.30 + seed)
        n[:, 1] += 0.24 * np.sin(py * 0.42 - pz * 0.32)
        n[:, 2] += 0.16 * f1

        leaf_noise = 0.5 + 0.5 * (0.6 * f1 + 0.4 * f2)
        top_f = np.clip((pz / max(1.0, br) - 0.25) / 0.80, 0.0, 1.0)
        bcol = dark_c * (1.0 - top_f)[:, None] + base_c * top_f[:, None]
        tip_f = np.clip((leaf_noise * 0.65 + top_f * 0.45) - 0.48, 0.0, 1.0) * 1.4
        bcol = bcol * (1.0 - np.clip(tip_f, 0.0, 0.75))[:, None] \
            + tip_c * np.clip(tip_f, 0.0, 0.75)[:, None]
        col[:] = bcol
        spec[:] = 0.05

    canvas.finish(painter, layer=Painter.BANK, bias=0.2, shade_fn=bush_shade,
                  sss=0.08, rim=0.04, shininess=10.0)


def draw_banks(painter, cam, t, props):
    """完整绘制岸坡地形、静态苔岩灌木与摇曳植物。"""
    draw_bank_base(painter, cam, props)
    draw_bank_plants(painter, cam, t, props)


def draw_bank_base(painter, cam, props):
    """静态岸坡地形网格 + 卵石 + 苔岩 + 灌木 + 野花（由主循环离线缓存）。"""
    rings = _get_terrain_rings()
    n_seg = len(rings[0])
    # 把 Ring 1 → Ring 7 拼成一个整体 3D 地形网格
    verts = []
    for r in rings[1:]:
        for p, _ in r:
            verts.append(p)
    faces = []
    for r_idx in range(len(rings) - 2):
        base0 = r_idx * n_seg
        base1 = (r_idx + 1) * n_seg
        ra = rings[r_idx + 1]
        rb = rings[r_idx + 2]
        for i in range(n_seg):
            i1 = (i + 1) % n_seg
            col = mix(ra[i][1], rb[i][1], 0.5)
            faces.append(((base0 + i, base0 + i1, base1 + i1, base1 + i), col))
    draw_mesh(painter, cam, verts, faces, layer=Painter.PAD, cull=False,
              spec=0.03, rim=0.0)

    # 草地零星苔斑与阴影窝（贴地放置在近中景草坪上，绝不飘到天边）
    for k in range(36):
        a = _hash01(k, 3, 21) * math.tau
        d = 460 + 520 * _hash01(k, 4, 22)
        tx, ty = math.cos(a) * d * 1.3, math.sin(a) * d * 0.85
        if abs(tx) < POND_W2 + 90 and abs(ty) < POND_H2 + 90:
            continue
        r = 16 + 26 * _hash01(k, 5, 23)
        flat_polygon(painter, cam,
                     [V3(tx + math.cos(a2) * r, ty + math.sin(a2) * r * 0.72, BANK_H + 1.5)
                      for a2 in [math.tau * i / 8 for i in range(8)]],
                     mix(MEADOW, (52, 84, 42), 0.40), layer=Painter.PAD)

    # 沙滩平滑卵石
    for (px, py, pr, pcol) in props["pebbles"]:
        pz = _terrain_height_at(px, py)
        sphere(painter, cam, V3(px, py, pz + pr * 0.2), pr, pcol, layer=Painter.BANK, sheen=0.25)

    # 岸边野花
    for (fx, fy, fcol) in props["flowers"]:
        fz = BANK_H + 1.8
        sphere(painter, cam, V3(fx, fy, fz), 1.9, fcol, layer=Painter.BANK, sheen=0.1)

    # 风化苔藓汀步石
    for (sx, sy, sr, sang) in props.get("stones", ()):
        sz = _terrain_height_at(sx, sy)
        soft_shadow(painter, cam, V3(sx + 2.5, sy + 2.0, sz + 0.1),
                    sr * 1.08, sr * 0.85, 0.50, bias=-0.3, layer=Painter.BANK)
        pts_s = [V3(sx + math.cos(sang + math.tau * i / 10) * sr * (0.95 + 0.08 * math.sin(i * 2.1)),
                    sy + math.sin(sang + math.tau * i / 10) * sr * 0.78, sz + 1.4)
                 for i in range(10)]
        dome(painter, cam, pts_s, (150, 146, 134), bias=0.1, layer=Painter.BANK,
             color_top=(126, 148, 92), sheen=0.12, steps=3)

    # 雕塑苔藓巨岩
    for (rx, ry, rr, rcol, rseed) in props["rocks"]:
        rz = _terrain_height_at(rx, ry)
        _draw_mossy_rock(painter, cam, rx, ry, rr, rcol, rseed, rz)

    # 分层蓬松灌木丛
    for (bx, by, br, bc, bseed) in props["bushes"]:
        _draw_sculpted_bush(painter, cam, bx, by, br, bc, bseed, BANK_H + 1.0)


def draw_bank_plants(painter, cam, t, props):
    """会随风摇曳的岸边植物：扇形草丛、三段弧弯芦苇、宽叶莎草与绒毛香蒲。"""
    # 草丛: 4 片弯曲锥形草叶
    for (gx, gy), gh, gph in props["grass"]:
        gz = _terrain_height_at(gx, gy) - 0.5
        for k in range(4):
            a = gph + k * 0.55 - 0.9
            lean = 0.55 + 0.35 * math.sin(t * 0.75 + gph + k * 0.6)
            mid = V3(gx + math.cos(a) * 4.2 * lean, gy + math.sin(a) * 4.2 * lean,
                     gz + gh * 0.58)
            tip = V3(gx + math.cos(a) * 7.6 * lean, gy + math.sin(a) * 7.6 * lean,
                     gz + gh)
            col = mix((68, 112, 48), (112, 156, 72), ((k * 5 + int(gph * 7)) % 4) / 3.0)
            segment(painter, cam, V3(gx, gy, gz), mid, col, 2, layer=Painter.BANK)
            segment(painter, cam, mid, tip, add_light(col, 0.18), 1, layer=Painter.BANK)

    # 芦苇与香蒲: 优雅三段弧弯茎 + 宽叶带 + 饱满香蒲穗或芦花穗
    for (rx, ry, rh, cattail, plume, ph2) in props["reeds"]:
        rz = _terrain_height_at(rx, ry) - 0.5
        sway = math.sin(t * 0.95 + ph2 + rx * 0.008) * 4.0
        sway_y = math.cos(t * 0.75 + ph2) * 1.8
        base = V3(rx, ry, rz)
        p1 = V3(rx + sway * 0.22, ry + sway_y * 0.22, rz + rh * 0.38)
        p2 = V3(rx + sway * 0.60, ry + sway_y * 0.60, rz + rh * 0.74)
        tip = V3(rx + sway, ry + sway_y, rz + rh)

        limb(painter, cam, base, p1, 1.55, (60, 104, 48), taper=0.80, layer=Painter.BANK)
        limb(painter, cam, p1, p2, 1.24, (78, 126, 58), taper=0.72, layer=Painter.BANK)
        limb(painter, cam, p2, tip, 0.90, (108, 152, 68), taper=0.32, layer=Painter.BANK)

        # 优雅外弯的宽叶扁带
        ba = ph2 * 1.7
        bx, by = math.cos(ba), math.sin(ba)
        b_mid = V3(rx + sway * 0.3 + bx * 5.5, ry + by * 5.5, rz + rh * 0.42)
        b_tip = V3(rx + sway * 0.5 + bx * 11.5, ry + by * 11.5, rz + rh * 0.28)
        limb(painter, cam, p1.lerp(base, 0.4), b_mid, 1.15, (76, 124, 56), taper=0.65, layer=Painter.BANK)
        limb(painter, cam, b_mid, b_tip, 0.75, (104, 150, 68), taper=0.10, layer=Painter.BANK)

        if cattail:
            c0 = p2.lerp(tip, 0.42)
            c1 = p2.lerp(tip, 0.88)
            limb(painter, cam, c0, c1, 2.75, (86, 52, 30), taper=0.96, layer=Painter.BANK)
            limb(painter, cam, c1, V3(tip.x, tip.y, tip.z + 2.5), 0.70,
                 (138, 104, 62), taper=0.25, layer=Painter.BANK)
        elif plume:
            # 淡金白羽毛芦苇花穗
            for k in range(3):
                fa = ph2 + k * 0.45 - 0.45
                pt = V3(tip.x + math.cos(fa) * 4.5, tip.y + math.sin(fa) * 4.5, tip.z + 4.0)
                limb(painter, cam, p2.lerp(tip, 0.75), pt, 1.35, (214, 202, 166),
                     taper=0.25, layer=Painter.BANK)

    # 岸边紫鸢尾花丛
    for (ix, iy, ih, iph, icol) in props.get("irises", ()):
        iz = _terrain_height_at(ix, iy) - 0.4
        sway = math.sin(t * 0.85 + iph) * 2.2
        base = V3(ix, iy, iz)
        top = V3(ix + sway, iy + sway * 0.4, iz + ih)
        for k in (-1, 1):
            la = iph + k * 0.85
            l_tip = V3(ix + math.cos(la) * 8.5 + sway * 0.5,
                       iy + math.sin(la) * 8.5, iz + ih * 0.72)
            segment(painter, cam, base, l_tip, (72, 120, 56), 2, layer=Painter.BANK)
        limb(painter, cam, base, top, 0.9, (68, 114, 52), taper=0.6, layer=Painter.BANK)
        for k in range(3):
            pa = iph + math.tau * k / 3.0
            petal_p = V3(top.x + math.cos(pa) * 3.0, top.y + math.sin(pa) * 3.0, top.z + 0.6)
            sphere(painter, cam, petal_p, 1.85, icol, bias=0.12, layer=Painter.BANK, sheen=0.35)
        sphere(painter, cam, V3(top.x, top.y, top.z + 1.6), 1.05, (250, 214, 78),
               bias=0.18, layer=Painter.BANK, sheen=0.2)


class KoiSchool:
    """水下锦鲤群：在水底(Painter.FX)以优雅 S 形摆尾游弋，从荷叶与水波下方游过。"""

    MORPHS = (
        ((244, 240, 232), (222, 68, 42), (240, 234, 224)),    # 红白锦鲤
        ((246, 198, 72),  (234, 152, 40), (252, 226, 128)),   # 山吹黄金
        ((242, 238, 228), (44, 42, 46),  (218, 66, 42)),      # 昭和三色
    )

    def __init__(self, n=3):
        rng = random.Random(71)
        self.fish = []
        for i in range(n):
            self.fish.append({
                "cx": rng.uniform(-180, 180),
                "cy": rng.uniform(-80, 80),
                "ax": rng.uniform(160, 290),
                "ay": rng.uniform(95, 165),
                "spd": rng.uniform(0.14, 0.22) * (1 if i % 2 == 0 else -1),
                "ph": rng.uniform(0, math.tau),
                "size": rng.uniform(0.95, 1.18),
                "morph": self.MORPHS[i % len(self.MORPHS)],
            })
        self.t = 0.0

    def update(self, dt):
        self.t += dt

    def draw(self, painter, cam, t):
        wt = WATER_M
        for k in self.fish:
            a = t * k["spd"] + k["ph"]
            px = k["cx"] + math.cos(a) * k["ax"]
            py = k["cy"] + math.sin(a * 1.5) * k["ay"]
            vx = -math.sin(a) * k["ax"] * k["spd"]
            vy = math.cos(a * 1.5) * 1.5 * k["ay"] * k["spd"]
            hdg = math.atan2(vy, vx)
            fx, fy = math.cos(hdg), math.sin(hdg)
            sx, sy = -fy, fx
            sc = k["size"]
            c_base, c_patch, c_fin = k["morph"]

            # 生成 6 节 S 形游动体轴
            pts = []
            for j in range(6):
                back = j * 4.8 * sc
                wag = math.sin(t * 4.4 + k["ph"] - j * 0.72) * (0.4 + 0.45 * j) * sc
                pts.append(V3(px - fx * back + sx * wag,
                              py - fy * back + sy * wag, -2.6))

            radii = (3.0 * sc, 3.8 * sc, 3.2 * sc, 2.2 * sc, 1.3 * sc, 0.6 * sc)
            cols = (c_base, c_patch, c_base, c_patch, c_base, c_fin)
            for j in range(5):
                col_sub = mix(cols[j], wt, 0.44)
                limb(painter, cam, pts[j], pts[j + 1], radii[j], col_sub,
                     taper=radii[j + 1] / radii[j], shade_ratio=0.82,
                     bias=0.05 - j * 0.01, layer=Painter.FX)

            # 胸鳍 & 尾鳍
            fin_col = mix(c_fin, wt, 0.52)
            for m in (-1, 1):
                f_base = pts[1]
                f_tip = V3(f_base.x - fx * 3.0 * sc + sx * m * 5.8 * sc,
                           f_base.y - fy * 3.0 * sc + sy * m * 5.8 * sc, -2.8)
                f_back = V3(f_base.x - fx * 5.2 * sc + sx * m * 2.5 * sc,
                            f_base.y - fy * 5.2 * sc + sy * m * 2.5 * sc, -2.8)
                flat_polygon(painter, cam, [f_base, f_tip, f_back], fin_col, layer=Painter.FX)
            tail = pts[-1]
            t_wag = math.sin(t * 4.4 + k["ph"] - 3.9) * 3.4 * sc
            t1 = V3(tail.x - fx * 5.8 * sc + sx * (t_wag + 3.0 * sc),
                    tail.y - fy * 5.8 * sc + sy * (t_wag + 3.0 * sc), -2.6)
            t2 = V3(tail.x - fx * 5.8 * sc + sx * (t_wag - 3.0 * sc),
                    tail.y - fy * 5.8 * sc + sy * (t_wag - 3.0 * sc), -2.6)
            flat_polygon(painter, cam, [tail, t1, t2], fin_col, layer=Painter.FX)


class AmbientMotes:
    """阳光下在荷叶与芦苇间缓缓飘浮的金色花粉微尘。"""

    def __init__(self, n=18):
        rng = random.Random(91)
        self.motes = [
            (rng.uniform(-480, 480), rng.uniform(-240, 240), rng.uniform(14.0, 58.0),
             rng.uniform(0.4, 0.9), rng.uniform(0, math.tau))
            for _ in range(n)
        ]

    def draw(self, painter, cam, t):
        for mx, my, mz, mr, mph in self.motes:
            px = mx + math.sin(t * 0.35 + mph) * 22.0
            py = my + math.cos(t * 0.28 + mph * 1.3) * 18.0
            pz = mz + math.sin(t * 0.65 + mph * 0.7) * 5.5
            glow = 0.5 + 0.5 * math.sin(t * 1.8 + mph * 2.1)
            col = mix((198, 194, 146), (255, 244, 198), glow)
            sphere(painter, cam, V3(px, py, pz), mr * (0.8 + 0.3 * glow),
                   col, bias=0.1, layer=Painter.MAIN, sheen=0.0)

