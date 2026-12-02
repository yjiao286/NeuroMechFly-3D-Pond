"""生物建模层：基于 SoftZCanvas 逐像素解析 3D 雕刻的青蛙与黑腹果蝇。

彻底摒弃旧的多边形堆叠与低模面片：
  · 青蛙：柔和粘土融合的头吻、喉囊、骶骨拱起、眼窝眉檐、3D 金铜虹膜横瞳蛙眼、
    肌肉感虎纹折叠四肢、半透明 Z 遮挡蹼膜，以及带皮肤微凸湿润质感的豹纹着色器；
  · 黑腹果蝇：琥珀胸背 + 小盾片 + 锐利分节环抱横带腹部 + 小眼微纹理砖红复眼 +
    平衡棒/刚毛/羽状触角 + 3 节式六足 + Z 遮挡半透明虹彩翅脉。

保持全部外部接口与常量（Body, SKIN, FLY_SKIN, FLY_SCALE, draw_frog, draw_fly）
与 main.py 完全兼容。
"""

from __future__ import annotations

import math

import numpy as np
import pygame

from render3d import SoftZCanvas, V3, clamp, mix, soft_shadow, view_scale

# ------------------------------------------------------------------ 通用坐标系


class Body:
    """一只生物的局部坐标系(前=+x, 侧=+y, 上=+z)与世界坐标之间的桥。"""

    def __init__(self, pos, heading, z, scale=1.0, pitch=0.0):
        self.x, self.y, self.z = pos[0], pos[1], z
        self.heading = heading
        self.scale = scale
        self.pitch = pitch
        self.c, self.s = math.cos(heading), math.sin(heading)
        pc, ps = math.cos(pitch), math.sin(pitch)
        # 局部坐标三轴在世界空间中的单位基向量
        self.ax = V3(self.c * pc, self.s * pc, ps)
        self.ay = V3(-self.s, self.c, 0.0)
        self.az = V3(-self.c * ps, -self.s * ps, pc)

    def at(self, lx, ly, lz=0.0):
        lx, ly, lz = lx * self.scale, ly * self.scale, lz * self.scale
        if self.pitch:
            pc, ps = math.cos(self.pitch), math.sin(self.pitch)
            lx, lz = lx * pc - lz * ps, lx * ps + lz * pc
        return V3(self.x + lx * self.c - ly * self.s,
                  self.y + lx * self.s + ly * self.c, self.z + lz)

    def up(self, world_dz):
        return world_dz / self.scale


def _rot_y(ang):
    """绕局部 Y 轴旋转矩阵(用于微调躯干俯仰角)。"""
    ca, sa = math.cos(ang), math.sin(ang)
    return ((ca, 0.0, sa), (0.0, 1.0, 0.0), (-sa, 0.0, ca))


def _rot_z(ang):
    """绕局部 Z 轴旋转矩阵(用于复眼/肢体微朝向)。"""
    ca, sa = math.cos(ang), math.sin(ang)
    return ((ca, -sa, 0.0), (sa, ca, 0.0), (0.0, 0.0, 1.0))


# ================================================================== 青蛙
SKIN = {
    "flank": (152, 186, 112),
    "side": (106, 156, 68),
    "mid": (88, 140, 58),
    "back": (66, 122, 48),
    "back_lit": (132, 178, 88),
    "fold": (190, 214, 128),
    "spot": (40, 68, 28),
    "throat": (224, 220, 182),
    "iris": (212, 168, 52),
    "iris_dark": (118, 82, 22),
    "pupil": (16, 14, 12),
    "tympanum": (108, 96, 56),
}

_MAT_FROG_SKIN = 0
_MAT_FROG_EYE = 1
_MAT_FROG_LID = 2
_MAT_FROG_TOE = 3

FOOT = {
    "hind": dict(toes=5, length=14.8, r=1.55, fan=math.radians(58), webbed=True),
    "front": dict(toes=4, length=7.2, r=1.12, fan=math.radians(50), webbed=False),
}


def _make_frog_shader(spots, breathe):
    """生成青蛙逐像素皮肤、豹纹、虎纹、鼓膜、鼻孔、嘴线与金属虹膜着色器。"""
    spot_data = []
    for (sx, sy), sr in spots:
        spot_data.append((sx, clamp(sy, -13.0, 13.0), max(3.4, sr * 0.72)))
    # 固定增加一对肩部/眉后小斑，保证自然对称感
    spot_data.extend([(-20.0, -7.5, 4.2), (-20.0, 7.5, 4.2), (12.0, -6.0, 3.2), (12.0, 6.0, 3.2)])

    c_back = np.array(SKIN["back"], np.float32)
    c_mid = np.array(SKIN["mid"], np.float32)
    c_flank = np.array(SKIN["flank"], np.float32)
    c_throat = np.array(SKIN["throat"], np.float32)
    c_fold = np.array(SKIN["fold"], np.float32)
    c_spot = np.array(SKIN["spot"], np.float32)
    c_tymp = np.array(SKIN["tympanum"], np.float32)
    c_toe = np.array((156, 174, 108), np.float32)

    def shade_frog(p, n, mat, col, spec, ao):
        px, py, pz = p[:, 0], p[:, 1], p[:, 2]
        nx, ny, nz = n[:, 0], n[:, 1], n[:, 2]

        # ---- 1. 眼睛着色（金属金铜虹膜 + 水平黑瞳 + 湿润角膜反光） ----
        eye_m = mat == _MAT_FROG_EYE
        if eye_m.any():
            ep = p[eye_m]
            en = n[eye_m]
            sgn = np.where(ep[:, 1] >= 0.0, 1.0, -1.0)
            # 以眼球中心到表面的方向近似眼球法线，视角更稳
            ex = ep[:, 0] - 24.2
            ey = ep[:, 1] - sgn * 12.0
            ez = ep[:, 2] - 14.2
            el = np.maximum(np.sqrt(ex * ex + ey * ey + ez * ez), 1e-5)
            ex /= el
            ey /= el
            ez /= el

            # 视轴朝前外上方
            gx, gy, gz = 0.28, 0.52, 0.80
            gn = math.sqrt(gx * gx + gy * gy + gz * gz)
            gx, gy, gz = gx / gn, gy / gn, gz / gn
            ux, uy = 0.88, -0.47
            un = math.hypot(ux, uy)
            ux, uy = ux / un, uy / un

            # gaze x axis_u (垂直瞳孔轴)
            sy_g = gy * sgn
            sy_u = uy * sgn
            vx = sy_g * 0.0 - gz * sy_u
            vy = gz * ux - gx * 0.0
            vz = gx * sy_u - sy_g * ux

            w_e = ex * gx + ey * sy_g + ez * gz
            u_e = ex * ux + ey * sy_u
            v_e = ex * vx + ey * vy + ez * vz

            # 虹膜底色 + 放射状虹膜纹
            ang = np.arctan2(v_e, u_e)
            stri = 0.5 + 0.5 * np.sin(ang * 16.0)
            iris_col = np.array((192, 140, 36), np.float32) * (1.0 - 0.25 * stri)[:, None] \
                + np.array((236, 194, 72), np.float32) * (0.25 * stri)[:, None]
            # 虹膜外缘压暗
            limbus = np.clip((0.36 - w_e) / 0.26, 0.0, 1.0)
            iris_col = iris_col * (1.0 - 0.55 * limbus)[:, None] \
                + np.array((76, 56, 20), np.float32) * (0.55 * limbus)[:, None]
            # 眼球后侧暗巩膜
            back_eye = np.clip((-w_e) / 0.25, 0.0, 1.0)
            iris_col = iris_col * (1.0 - back_eye)[:, None] \
                + np.array((62, 72, 34), np.float32) * back_eye[:, None]

            # 水平椭圆黑瞳
            pup_d2 = (u_e / 0.42) ** 2 + (v_e / 0.21) ** 2
            pup_m = (w_e > 0.28) & (pup_d2 < 1.0)
            pup_edge = np.clip((1.0 - pup_d2) * 5.0, 0.0, 1.0) * (w_e > 0.28)
            ecol = iris_col * (1.0 - pup_edge)[:, None] + np.array((16, 14, 12), np.float32) * pup_edge[:, None]

            # 晶亮角膜反光点
            glint = ((u_e - 0.16) ** 2 + (v_e - 0.24) ** 2 < 0.015) & (w_e > 0.45)
            ecol[glint] = np.array((252, 254, 245), np.float32)

            col[eye_m] = ecol
            spec[eye_m] = np.where(pup_m, 0.80, 0.60)
            n[eye_m] = en

        # ---- 2. 皮肤 / 眼睑 / 趾垫 ----
        skin_m = mat != _MAT_FROG_EYE
        if not skin_m.any():
            return

        # 湿润蛙皮微细凹凸质感(只在身体皮肤加微弱凹凸)
        body_m = mat == _MAT_FROG_SKIN
        if body_m.any():
            bpx, bpy, bpz = px[body_m], py[body_m], pz[body_m]
            bump_x = 0.042 * np.sin(bpx * 1.1 + bpy * 0.9) * np.cos(bpz * 1.3)
            bump_y = 0.042 * np.cos(bpx * 0.95 - bpy * 1.2) * np.sin(bpz * 1.2)
            n[body_m, 0] += bump_x
            n[body_m, 1] += bump_y

        # 背-侧-腹基础渐变(仅真腹面/喉底用米白，避免低机位看尾臀发白)
        belly_f = np.clip((-nz - 0.24) / 0.48, 0.0, 1.0) * (px > -18.0)
        belly_f = np.maximum(belly_f, np.clip((3.6 - pz) / 2.0, 0.0, 1.0) * (px > 10.0))
        dors_f = np.clip((nz - 0.16) / 0.65, 0.0, 1.0)

        scol = c_flank * (1.0 - dors_f)[:, None] + c_back * dors_f[:, None]
        scol = scol * (1.0 - belly_f)[:, None] + c_throat * belly_f[:, None]

        # 脚趾/指垫着色
        toe_m = mat == _MAT_FROG_TOE
        if toe_m.any():
            scol[toe_m] = c_toe

        # 背侧褶(浅金绿纵脊) & 微弱脊中线
        trunk = body_m & (px > -25.0) & (px < 19.0) & (nz > 0.25)
        if trunk.any():
            tpx, tpy, tnz = px[trunk], py[trunk], nz[trunk]
            fold_band = np.exp(-((np.abs(tpy) - 11.8) / 2.4) ** 2) * (tnz > 0.35)
            mid_band = np.exp(-(tpy / 1.5) ** 2) * (tnz > 0.72) * 0.38
            ff = np.clip(fold_band * 0.42 + mid_band, 0.0, 0.55)
            scol[trunk] = scol[trunk] * (1.0 - ff)[:, None] + c_fold * ff[:, None]

        # 皮肤豹纹斑（仅背部）
        dors_mask = body_m & (nz > 0.26) & (px > -27.0) & (px < 21.0) & (np.abs(py) < 16.5)
        if dors_mask.any():
            dpx, dpy = px[dors_mask], py[dors_mask]
            sp_w = np.zeros(dpx.shape[0], np.float32)
            for sx, sy, sr in spot_data:
                ds = (dpx - sx) / (sr * 1.22)
                dy = (dpy - sy) / (sr * 0.92)
                d2 = ds * ds + dy * dy
                w = np.clip(1.0 - d2, 0.0, 1.0) ** 0.75
                sp_w = np.maximum(sp_w, w)
            if (sp_w > 0.01).any():
                scol[dors_mask] = scol[dors_mask] * (1.0 - 0.74 * sp_w)[:, None] \
                    + c_spot * (0.74 * sp_w)[:, None]

        # 四肢暗色虎纹横带
        limb_m = body_m & (nz > 0.05) & (
            ((np.abs(py) > 15.8) & (px < 10.0)) |
            ((px > 12.0) & (np.abs(py) > 13.5))
        )
        if limb_m.any():
            lpx, lpy = px[limb_m], py[limb_m]
            band = np.clip(np.sin(lpx * 0.46 + np.abs(lpy) * 0.20) * 1.4 - 0.35, 0.0, 1.0) * 0.55
            scol[limb_m] = scol[limb_m] * (1.0 - band)[:, None] + c_spot * band[:, None]

        # 鼓膜(眼后颊部圆形耳盘)
        tymp_m = body_m & (px > 13.0) & (px < 21.5) & (np.abs(py) > 11.5) & (pz > 5.0)
        if tymp_m.any():
            tpx, tpy, tpz = px[tymp_m], np.abs(py[tymp_m]), pz[tymp_m]
            td = np.sqrt(((tpx - 17.0) / 2.9) ** 2 + ((tpz - 8.0) / 2.5) ** 2)
            in_tymp = td < 1.0
            rim_t = np.clip(1.0 - np.abs(td - 0.90) * 4.5, 0.0, 1.0) * 0.5
            fill_t = np.clip((1.0 - td) * 3.5, 0.0, 1.0) * 0.80
            tc = scol[tymp_m] * (1.0 - fill_t)[:, None] + c_tymp * fill_t[:, None]
            tc = tc * (1.0 - rim_t)[:, None] + c_spot * rim_t[:, None]
            scol[tymp_m] = tc

        # 颊部眼-鼓膜暗色面罩
        cheek_m = body_m & (px > 14.0) & (px < 29.0) & (np.abs(py) > 8.0) & (pz > 6.5) & (nz < 0.45)
        if cheek_m.any():
            c_f = np.clip(1.0 - np.abs(px[cheek_m] - 21.5) / 8.0, 0.0, 1.0) * 0.28
            scol[cheek_m] = scol[cheek_m] * (1.0 - c_f)[:, None] + c_spot * c_f[:, None]

        # 吻端双鼻孔(紧贴吻背表面凹坑)
        nost_m = body_m & (px > 30.0) & (pz > 7.4) & (np.abs(py) < 6.0)
        if nost_m.any():
            npx, npy, npz = px[nost_m], np.abs(py[nost_m]), pz[nost_m]
            nd = np.sqrt((npx - 32.8) ** 2 + (npy - 3.1) ** 2 + (npz - 9.0) ** 2)
            nw = np.clip((1.15 - nd) / 0.65, 0.0, 1.0)
            scol[nost_m] = scol[nost_m] * (1.0 - 0.82 * nw)[:, None] \
                + np.array((22, 32, 16), np.float32) * (0.82 * nw)[:, None]
            ao[nost_m] *= (1.0 - 0.55 * nw)

        # 嘴裂微笑线(沿吻下颌外缘)
        jaw_m = body_m & (px > 18.0) & (pz > 3.2) & (pz < 7.8) & (nz < 0.25) & (nz > -0.45)
        if jaw_m.any():
            jpx, jpz = px[jaw_m], pz[jaw_m]
            # 嘴线随 px 向上微微收拢到吻尖
            mouth_z = 4.6 + 0.09 * (jpx - 18.0)
            md = np.abs(jpz - mouth_z)
            mw = np.clip((0.55 - md) / 0.35, 0.0, 1.0) * np.clip((jpx - 18.5) / 4.0, 0.0, 1.0)
            scol[jaw_m] = scol[jaw_m] * (1.0 - 0.75 * mw)[:, None] \
                + np.array((28, 42, 20), np.float32) * (0.75 * mw)[:, None]
            ao[jaw_m] *= (1.0 - 0.35 * mw)

        col[skin_m] = scol[skin_m]
        spec[skin_m] = np.where(belly_f[skin_m] > 0.5, 0.06, 0.14)

    return shade_frog


def _frog_foot(canvas, s, y, fwd, kind, z, lod_close=True):
    """在 SoftZCanvas 上雕刻青蛙脚掌：脚踝 + 锥形足趾 + 趾端圆垫 + Z 遮挡蹼膜。"""
    spec = FOOT[kind]
    n = spec["toes"]
    tips = []
    for k in range(n):
        f = k / (n - 1) - 0.5
        ang = fwd + f * spec["fan"]
        L = spec["length"] * (1.0 - 0.20 * (abs(f) * 2) ** 1.45)
        tips.append((ang, L))
    base = (s, y, z)
    toe_c = SKIN["side"] if kind == "hind" else SKIN["mid"]
    for ang, L in tips:
        tip = (s + math.cos(ang) * L, y + math.sin(ang) * L, z - 0.55)
        canvas.add_capsule(base, tip, spec["r"], spec["r"] * 0.52,
                           col=toe_c, spec=0.30, mat=_MAT_FROG_SKIN, blend=0.85)
        if lod_close:
            canvas.add_ellipsoid(tip, (spec["r"] * 0.72, spec["r"] * 0.72, spec["r"] * 0.58),
                                 col=(156, 174, 108), spec=0.42, mat=_MAT_FROG_TOE, blend=0.45)
    if spec["webbed"] and lod_close:
        web_col = mix(SKIN["flank"], SKIN["side"], 0.38)
        for k in range(n - 1):
            a0, L0 = tips[k]
            a1, L1 = tips[k + 1]
            fc = 0.56
            p0 = (s + math.cos(a0) * L0 * fc, y + math.sin(a0) * L0 * fc, z - 0.40)
            p1 = (s + math.cos(a1) * L1 * fc, y + math.sin(a1) * L1 * fc, z - 0.40)
            amid = 0.5 * (a0 + a1)
            Lm = 0.5 * (L0 + L1) * fc * 0.68
            pc = (s + math.cos(amid) * Lm, y + math.sin(amid) * Lm, z - 0.55)
            m0 = (s + math.cos(a0) * L0 * fc * 0.48, y + math.sin(a0) * L0 * fc * 0.48, z - 0.45)
            m1 = (s + math.cos(a1) * L1 * fc * 0.48, y + math.sin(a1) * L1 * fc * 0.48, z - 0.45)
            canvas.add_translucent_poly([base, m0, p0, pc, p1, m1], web_col, alpha=142, z_bias=0.2)
    elif spec["webbed"]:
        web_col = mix(SKIN["flank"], SKIN["side"], 0.38)
        a0, L0 = tips[0]
        a1, L1 = tips[-1]
        amid = 0.5 * (a0 + a1)
        Lm = 0.5 * (L0 + L1) * 0.52
        poly_pts = [base,
                    (s + math.cos(a0) * L0 * 0.54, y + math.sin(a0) * L0 * 0.54, z - 0.45),
                    (s + math.cos(amid) * Lm, y + math.sin(amid) * Lm, z - 0.45),
                    (s + math.cos(a1) * L1 * 0.54, y + math.sin(a1) * L1 * 0.54, z - 0.45)]
        canvas.add_translucent_poly(poly_pts, web_col, alpha=132, z_bias=0.2)


def draw_frog(painter, cam, frog, t, pads):
    """雕刻级 3D 青蛙：接触软阴影 + 逐像素 SoftZCanvas 躯干/四肢/眼睛/蹼膜。"""
    x, y = frog.pos
    h = frog.heading
    z = frog.z
    gz = 0.0
    for p in pads:
        gz = max(gz, p.height_at(frog.pos, t))
    s_scale = 1.0 - z / 170.0
    airborne = frog.state == "air"
    moving = getattr(frog, "_moving", False) and not airborne
    k_air = clamp(z / (frog.JUMP_H * 0.8), 0.0, 1.0) if airborne else 0.0
    wk = math.sin(frog.walk_phase) if moving else 0.0
    breathe = 1.0 + (0.024 * math.sin(t * 2.6) if not airborne and not moving else 0.0)
    bob = abs(math.sin(frog.walk_phase)) * 1.4 if moving else 0.0

    soft_shadow(painter, cam, V3(x + 9, y + 7, gz + 0.18), 40 * s_scale, 30 * s_scale,
                0.68, bias=-4, layer=painter.BANK)

    body = Body(frog.pos, h, z + bob + gz * 0.92)
    canvas = SoftZCanvas(cam, V3(x, y, z + bob + gz * 0.92), body.ax, body.ay, body.az,
                         scale=1.0, bound_r=82.0 if k_air > 0.05 else 64.0,
                         max_res=135, ss_small=1.0)
    if not canvas.active:
        return
    # 以设计分辨率像素衡量“近”：高像素密度视口下阈值同比放大，出细节的距离与 1280x800 一致
    lod_close = max(canvas.box[2], canvas.box[3]) >= 120 * view_scale(cam)

    # ---- 1. 躯干 + 骶骨拱起 + 平顺收拢的骨盆尾端 + 肩胸 ----
    canvas.add_ellipsoid((-1.0, 0.0, 9.5), (20.5, 16.0 * breathe, 8.0),
                         rot_mat=_rot_y(-0.06), col=SKIN["mid"], spec=0.18,
                         mat=_MAT_FROG_SKIN, blend=0.0)
    canvas.add_ellipsoid((-13.5, 0.0, 10.2), (12.0, 13.4, 7.4),
                         rot_mat=_rot_y(0.14), col=SKIN["back"], spec=0.18,
                         mat=_MAT_FROG_SKIN, blend=4.6)
    canvas.add_ellipsoid((-17.5, 0.0, 8.2), (12.2, 11.2, 6.2),
                         rot_mat=_rot_y(0.26), col=SKIN["mid"], spec=0.16,
                         mat=_MAT_FROG_SKIN, blend=5.2)
    canvas.add_ellipsoid((11.5, 0.0, 8.6), (12.0, 14.5, 7.2),
                         col=SKIN["mid"], spec=0.18, mat=_MAT_FROG_SKIN, blend=4.4)

    # ---- 2. 头部 + 圆润吻端 + 两颊 + 呼吸喉囊 ----
    canvas.add_ellipsoid((21.0, 0.0, 8.8), (11.5, 15.0, 6.8),
                         rot_mat=_rot_y(0.08), col=SKIN["back"], spec=0.22,
                         mat=_MAT_FROG_SKIN, blend=4.5)
    canvas.add_ellipsoid((29.5, 0.0, 6.9), (8.2, 9.8, 4.6),
                         rot_mat=_rot_y(0.22), col=SKIN["mid"], spec=0.22,
                         mat=_MAT_FROG_SKIN, blend=4.0)
    for m in (-1, 1):
        canvas.add_ellipsoid((21.8, m * 11.4, 6.0), (8.6, 6.0, 4.4),
                             col=SKIN["side"], spec=0.20, mat=_MAT_FROG_SKIN, blend=3.6)
    throat_drop = (breathe - 1.0) * 18.0
    canvas.add_ellipsoid((21.0, 0.0, 4.4 - throat_drop), (9.5, 10.8, 3.8 + throat_drop),
                         col=SKIN["throat"], spec=0.08, mat=_MAT_FROG_SKIN, blend=3.4)

    # ---- 3. 立体四肢（贴紧体侧的折叠姿态与流畅后蹬） ----
    for m in (-1, 1):
        wob = wk * 1.6 * m
        if k_air > 0.02:
            hip = (-12.5, m * 13.0, 5.8)
            knee = (-10.0 - 25.0 * k_air, m * (20.0 + 5.0 * k_air), 6.2 - 1.0 * k_air)
            ankle = (-15.0 - 44.0 * k_air, m * (17.5 + 1.5 * k_air), 4.2 - 1.0 * k_air)
            foot_s, foot_y = ankle[0] - 2.2, ankle[1] - m * 0.4
            toe_fwd = math.pi - m * 0.28
        else:
            hip = (-12.0, m * 13.6, 6.0)
            knee = (2.0 + wob * 0.3, m * (25.8 + wob * 0.35), 7.5)
            ankle = (-19.2 + wob * 0.45, m * (21.2 + wob * 0.3), 4.0)
            foot_s, foot_y = ankle[0] - 1.8, ankle[1] + m * 0.4
            toe_fwd = m * 0.62

        canvas.add_capsule(hip, knee, 7.2 - 0.7 * k_air, 4.8 - 0.4 * k_air,
                           col=SKIN["side"], spec=0.28, mat=_MAT_FROG_SKIN,
                           blend=2.8, ao_crease=0.16)
        canvas.add_capsule(knee, ankle, 4.7 - 0.4 * k_air, 3.0 - 0.3 * k_air,
                           col=SKIN["mid"], spec=0.26, mat=_MAT_FROG_SKIN,
                           blend=2.0, ao_crease=0.12)
        _frog_foot(canvas, foot_s, foot_y, toe_fwd, "hind", 3.3 - 0.4 * k_air, lod_close)

        if k_air > 0.02:
            sh = (11.5, m * 11.2, 5.6)
            el = (19.0 + 13.0 * k_air, m * (15.5 + 4.0 * k_air), 4.6 - 0.6 * k_air)
            wr = (24.5 + 20.0 * k_air, m * (14.5 + 3.5 * k_air), 3.4 - 0.8 * k_air)
            hand_fwd = m * 0.18
        else:
            sh = (11.5, m * 11.2, 5.6)
            el = (17.5 + wk * 0.35, m * (17.0 + wob * 0.4), 4.6)
            wr = (22.5 + wk * 0.55, m * (15.2 + wob * 0.45), 2.8)
            hand_fwd = m * 0.28

        canvas.add_capsule(sh, el, 4.3, 3.3, col=SKIN["side"], spec=0.26,
                           mat=_MAT_FROG_SKIN, blend=2.0, ao_crease=0.14)
        canvas.add_capsule(el, wr, 3.2, 2.4, col=SKIN["mid"], spec=0.24,
                           mat=_MAT_FROG_SKIN, blend=1.5, ao_crease=0.10)
        _frog_foot(canvas, wr[0] + 0.6, wr[1], hand_fwd, "front", 2.6 - 0.4 * k_air, lod_close)

    # ---- 4. 雕塑感眼窝 + 金铜横瞳蛙眼 + 上眼睑眉檐 ----
    for m in (-1, 1):
        canvas.add_ellipsoid((23.4, m * 11.2, 12.6), (6.4, 5.8, 4.6),
                             col=SKIN["back"], spec=0.30, mat=_MAT_FROG_SKIN,
                             blend=3.0, ao_crease=0.16)
        if frog.blink > 0:
            canvas.add_ellipsoid((24.2, m * 12.0, 14.2), (4.6, 4.5, 4.4),
                                 col=SKIN["mid"], spec=0.28, mat=_MAT_FROG_LID,
                                 blend=0.4, ao_crease=0.18)
        else:
            canvas.add_ellipsoid((24.2, m * 12.0, 14.2), (4.55, 4.45, 4.45),
                                 col=SKIN["iris"], spec=0.65, mat=_MAT_FROG_EYE,
                                 blend=0.0, ao_crease=0.24)
            canvas.add_ellipsoid((22.4, m * 11.0, 16.2), (4.8, 4.2, 2.2),
                                 rot_mat=_rot_y(0.18), col=SKIN["back"], spec=0.30,
                                 mat=_MAT_FROG_LID, blend=0.8, ao_crease=0.16)

    shade_fn = _make_frog_shader(getattr(frog, "skin_spots", ()), breathe)
    canvas.finish(painter, layer=painter.MAIN, bias=0.2, shade_fn=shade_fn,
                  sss=0.05, rim=0.11, shininess=38.0)


# ================================================================== 果蝇
FLY_SKIN = {
    "thorax": (194, 152, 94),
    "thorax_dark": (126, 88, 50),
    "scutellum": (182, 140, 86),
    "abdomen": (182, 140, 84),
    "abdomen_belly": (204, 168, 114),
    "band": (58, 38, 24),
    "eye": (158, 30, 26),
    "eye_lit": (224, 68, 52),
    "leg": (162, 124, 78),
    "leg_dark": (112, 80, 48),
    "bristle": (40, 26, 18),
    "wing": (224, 240, 246),
    "vein": (92, 74, 52),
    "haltere": (244, 218, 130),
}

FLY_SCALE = 1.85

_MAT_FLY_BODY = 0
_MAT_FLY_EYE = 1
_MAT_FLY_LEG = 2
_MAT_FLY_HALTERE = 3

FLY_LEGS = (
    ((3.8, 1.15), (5.2, 2.25), (5.8, 2.15), (6.4, 2.00)),
    ((1.2, 1.40), (2.2, 2.90), (1.7, 3.35), (1.2, 3.60)),
    ((-1.3, 1.25), (-2.6, 2.75), (-3.9, 2.85), (-5.0, 2.70)),
)
FLY_WING = dict(root=(1.10, 0.72, 3.00), length=13.8, width=3.6)
FLY_FOLD_TIP = (-9.6, 1.20, 3.00)


def _fly_shade(p, n, mat, col, spec, ao):
    """果蝇逐像素着色：腹部 4 道锐利背板黑褐横带、胸背几丁质、复眼六角微晶闪烁。"""
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    nz = n[:, 2]

    # ---- 1. 砖红复眼 (小眼微晶阵列闪烁 + 深红过渡) ----
    eye_m = mat == _MAT_FLY_EYE
    if eye_m.any():
        ep = p[eye_m]
        en = n[eye_m]
        # 高频小眼微凸点阵
        ommat = np.sin(ep[:, 0] * 14.0) * np.sin(ep[:, 1] * 14.0) * np.sin(ep[:, 2] * 14.0)
        en[:, 0] += 0.06 * ommat
        en[:, 2] += 0.06 * np.cos(ep[:, 0] * 14.0)
        n[eye_m] = en

        c_eye_d = np.array((136, 22, 20), np.float32)
        c_eye_l = np.array((218, 56, 44), np.float32)
        lit = np.clip(0.35 + 0.45 * en[:, 2] + 0.20 * (ep[:, 0] > 5.3) + 0.12 * ommat, 0.0, 1.0)
        col[eye_m] = c_eye_d * (1.0 - lit)[:, None] + c_eye_l * lit[:, None]
        spec[eye_m] = 0.56

    # ---- 2. 躯干 (胸部 + 小盾片 + 分节横带腹部) ----
    body_m = mat == _MAT_FLY_BODY
    if body_m.any():
        bpx, bpz, bnz = px[body_m], pz[body_m], nz[body_m]
        scol = col[body_m].copy()

        # 腹部 (px < -0.3): 纯净琥珀渐变，无条纹、单尾一体化柔顺收尖
        abd = bpx < -0.3
        if abd.any():
            apx, anz = bpx[abd], bnz[abd]
            c_abd = np.array(FLY_SKIN["abdomen"], np.float32)
            c_bel = np.array(FLY_SKIN["abdomen_belly"], np.float32)
            c_tip = np.array((142, 102, 58), np.float32)

            bel_f = np.clip((-anz - 0.05) / 0.50, 0.0, 1.0)
            acol = c_abd * (1.0 - bel_f)[:, None] + c_bel * bel_f[:, None]
            tip_f = np.clip((-apx - 4.8) / 3.4, 0.0, 1.0) * 0.55
            acol = acol * (1.0 - tip_f)[:, None] + c_tip * tip_f[:, None]
            scol[abd] = acol

        # 胸部侧腹面略暗
        thor = bpx >= -0.3
        if thor.any():
            tnz = bnz[thor]
            side_d = np.clip(-tnz * 1.1 + 0.1, 0.0, 0.65)
            scol[thor] = scol[thor] * (1.0 - side_d)[:, None] \
                + np.array(FLY_SKIN["thorax_dark"], np.float32) * side_d[:, None]

        col[body_m] = scol
        spec[body_m] = 0.34


def _wing_quad(spread, beat, m):
    rx, ry, rz = FLY_WING["root"]
    L = FLY_WING["length"]
    root = (rx, m * ry, rz)
    fx, fy, fz = FLY_FOLD_TIP
    fold_tip = (fx, m * fy, fz)
    ang = 1.20 + 0.36 * beat
    fly_tip = (rx + math.cos(ang) * L, m * (ry + math.sin(ang) * L),
               rz + 0.75 + 2.6 * beat)
    tip = (fold_tip[0] + (fly_tip[0] - fold_tip[0]) * spread,
           fold_tip[1] + (fly_tip[1] - fold_tip[1]) * spread,
           fold_tip[2] + (fly_tip[2] - fold_tip[2]) * spread)
    return root, tip


def _wing_geom(root, tip, width):
    """生成果蝇局部空间翅膜多边形与生物学翅脉。"""
    dx, dy, dz = tip[0] - root[0], tip[1] - root[1], tip[2] - root[2]
    hl = math.hypot(dx, dy) or 1.0
    wx, wy = -dy / hl, dx / hl

    def pt(u, s, camber=0.0):
        w = width * s * 0.5
        return (root[0] + dx * u + wx * w,
                root[1] + dy * u + wy * w,
                root[2] + dz * u + camber)

    prof = (
        (0.00, 0.36, 0.0), (0.14, 0.78, 0.25), (0.36, 1.00, 0.32),
        (0.62, 0.96, 0.25), (0.86, 0.68, 0.12), (1.00, 0.08, 0.0),
        (0.92, -0.42, -0.05), (0.72, -0.82, -0.10), (0.46, -0.94, -0.10),
        (0.22, -0.76, -0.05), (0.08, -0.44, 0.0),
    )
    outline = [pt(u, s, c) for u, s, c in prof]

    vein_col = FLY_SKIN["vein"]
    costa_col = (72, 56, 40)
    veins = [
        (pt(0.02, 0.35), pt(0.45, 0.96, 0.26), costa_col, 2),
        (pt(0.45, 0.96, 0.26), pt(0.94, 0.44, 0.08), costa_col, 1),
        (pt(0.08, 0.22), pt(0.76, 0.60, 0.14), vein_col, 1),
        (pt(0.08, 0.12), pt(0.96, 0.14, 0.04), vein_col, 1),
        (pt(0.10, -0.04), pt(0.92, -0.26, -0.04), vein_col, 1),
        (pt(0.14, -0.22), pt(0.66, -0.72, -0.08), vein_col, 1),
        (pt(0.48, 0.04, 0.05), pt(0.52, -0.24, -0.02), vein_col, 1),
    ]
    return outline, veins


def draw_fly(painter, cam, fly, t, pads):
    """雕刻级 3D 黑腹果蝇：软阴影 + SoftZCanvas 全身/六足/刚毛/虹彩翅。"""
    x, y = fly.pos
    h = fly.heading
    z = fly.z
    gz = 0.0
    for p in pads:
        gz = max(gz, p.height_at(fly.pos, t))
    land_z = 3.0 * FLY_SCALE
    fly_amt = clamp((z - land_z * 1.1) / (4.8 * FLY_SCALE), 0.0, 1.0)
    eating = fly.eating_now and fly.groom_t <= 0

    lunge = crouch = tremble = 0.0
    foe = getattr(fly, "contest_foe", None)
    if getattr(fly, "contest_t", 0.0) > 0.0 and foe is not None:
        if getattr(fly, "contest_role", "") == "attacker":
            prox = clamp((32.0 - foe.pos.distance_to(fly.pos)) / 10.0, 0.0, 1.0)
            lunge = prox * max(0.0, math.sin(fly.contest_t * 7.0)) ** 1.5
        else:
            crouch = clamp(fly.contest_t / 1.5, 0.0, 1.0)
            tremble = crouch * math.sin(t * 30.0)
    contesting = lunge > 0.0 or crouch > 0.0
    grooming = fly.groom_t > 0 and fly_amt < 0.35 and not contesting
    sh = clamp(1.0 - z / 55.0, 0.25, 1.0)

    groom_amt = 0.0
    if grooming:
        total = getattr(fly, "GROOM_TIME", 1.6)
        groom_amt = clamp(min((total - fly.groom_t) / 0.18, fly.groom_t / 0.18), 0.0, 1.0)

    body_z = z + gz * 0.92 * (1.0 - fly_amt) - 1.7 * crouch * (1.0 - fly_amt)
    bx = fly.pos.x + fly.contest_dir.x * (5.0 * lunge) \
        + (-fly.contest_dir.y) * (0.7 * tremble)
    by = fly.pos.y + fly.contest_dir.y * (5.0 * lunge) \
        + fly.contest_dir.x * (0.7 * tremble)
    pitch = -0.14 * groom_amt + 0.07 * groom_amt * math.sin(t * 13.0) \
        + 0.50 * lunge - 0.08 * crouch
    body = Body((bx, by), h, body_z, scale=FLY_SCALE, pitch=pitch)
    surf_dz = gz + 0.35 - body_z
    prob_z = body.up(clamp(surf_dz, -2.6, 0.0))
    foot_z = body.up(clamp(surf_dz, -6.0, 0.6))

    soft_shadow(painter, cam, V3(x + 4 * sh, y + 3 * sh, gz + 0.16),
                9.4 * FLY_SCALE * sh, 5.6 * FLY_SCALE * sh, 0.58, bias=-4)

    canvas = SoftZCanvas(cam, V3(bx, by, body_z), body.ax, body.ay, body.az,
                         scale=FLY_SCALE, bound_r=17.5 * FLY_SCALE,
                         max_res=185, ss_small=1.0)
    if not canvas.active:
        return
    lod_close = max(canvas.box[2], canvas.box[3]) >= 80 * view_scale(cam)

    # ---- 1. 胸部 + 小盾片 + 分节腹部 + 头壳 ----
    canvas.add_ellipsoid((1.65, 0.0, 1.90), (2.70, 2.38, 1.75),
                         col=FLY_SKIN["thorax"], spec=0.36, mat=_MAT_FLY_BODY, blend=0.0)
    canvas.add_ellipsoid((-0.75, 0.0, 2.10), (1.28, 1.28, 0.88),
                         rot_mat=_rot_y(-0.18), col=FLY_SKIN["scutellum"], spec=0.34,
                         mat=_MAT_FLY_BODY, blend=0.75)

    # 单体流线型腹部（平滑单一尾端，彻底消除双尾观感）
    canvas.add_ellipsoid((-4.10, 0.0, 1.48), (3.65, 1.78, 1.32),
                         rot_mat=_rot_y(-0.10), col=FLY_SKIN["abdomen"], spec=0.30,
                         mat=_MAT_FLY_BODY, blend=0.55)

    # 颈领 + 头壳
    canvas.add_ellipsoid((4.05, 0.0, 1.75), (0.90, 0.96, 0.86),
                         col=FLY_SKIN["thorax_dark"], spec=0.25, mat=_MAT_FLY_BODY, blend=0.65)
    canvas.add_ellipsoid((5.25, 0.0, 1.85), (1.35, 1.35, 1.32),
                         col=FLY_SKIN["thorax"], spec=0.32, mat=_MAT_FLY_BODY, blend=0.65)

    # ---- 2. 3D 砖红复眼 + 三单眼 + 羽状触角 + 口器 ----
    for m in (-1, 1):
        canvas.add_ellipsoid((5.35, m * 1.28, 1.96), (1.42, 1.12, 1.54),
                             rot_mat=_rot_z(m * 0.16), col=FLY_SKIN["eye"], spec=0.58,
                             mat=_MAT_FLY_EYE, blend=0.0, ao_crease=0.16)
        # 触角基节 + 羽状触角芒
        a0 = (6.5, m * 0.48, 2.32)
        a1 = (7.4, m * 0.78, 2.60)
        canvas.add_capsule(a0, a1, 0.28, 0.20, col=FLY_SKIN["leg_dark"],
                           spec=0.24, mat=_MAT_FLY_LEG, blend=0.15)
        canvas.add_segment(a1, (8.45, m * 1.28, 3.12), FLY_SKIN["bristle"], 1, z_bias=0.25)

    if lod_close:
        for (ox, oy) in ((-0.45, 0.0), (0.35, -0.35), (0.35, 0.35)):
            canvas.add_ellipsoid((4.95 + ox, oy, 3.22), (0.22, 0.22, 0.18),
                                 col=(54, 34, 22), spec=0.65, mat=_MAT_FLY_LEG, blend=0.0)

    canvas.add_ellipsoid((6.45, 0.0, 1.05), (0.68, 0.65, 0.58),
                         col=FLY_SKIN["leg_dark"], spec=0.28, mat=_MAT_FLY_LEG, blend=0.3)
    if eating:
        tip_p = (10.1, 0.0, prob_z)
        canvas.add_capsule((6.9, 0.0, 1.0), tip_p, 0.42, 0.26,
                           col=FLY_SKIN["leg"], spec=0.28, mat=_MAT_FLY_LEG, blend=0.2)
        for m in (-1, 1):
            canvas.add_ellipsoid((10.2, m * 0.26, prob_z), (0.40, 0.34, 0.32),
                                 col=(176, 110, 86), spec=0.45, mat=_MAT_FLY_LEG, blend=0.2)

    # ---- 3. 平衡棒 + 背中/小盾片刚毛 ----
    for m in (-1, 1):
        h1 = (-1.85, m * 1.85, 1.56)
        if lod_close:
            canvas.add_capsule((-1.1, m * 1.25, 1.48), h1, 0.22, 0.16, col=FLY_SKIN["haltere"],
                               spec=0.40, mat=_MAT_FLY_HALTERE, blend=0.15)
        canvas.add_ellipsoid(h1, (0.50, 0.46, 0.46), col=FLY_SKIN["haltere"],
                             spec=0.45, mat=_MAT_FLY_HALTERE, blend=0.2)
        if lod_close:
            canvas.add_segment((-1.2, m * 0.45, 2.25), (-2.55, -m * 0.12, 3.35),
                               (56, 38, 26), 1, z_bias=0.35)
    if lod_close:
        for k in range(6):
            side_y = ((k % 2) - 0.5) * 1.15
            sx_b = -0.1 + 0.72 * k
            canvas.add_segment((sx_b, side_y, 3.25), (sx_b - 0.90, side_y * 1.35, 4.45),
                               (56, 38, 26), 1, z_bias=0.35)

    # ---- 4. 3 节式六足 (股节 → 胫节 → 跗节) ----
    for i, (hip, knee, ankle, foot) in enumerate(FLY_LEGS):
        for m in (1, -1):
            if lunge > 0.05 and i == 0:
                hp = (hip[0], m * hip[1], 1.2)
                kn = (knee[0] + 0.8, m * knee[1] * 0.9, 1.9 + 1.8 * lunge)
                ak = (ankle[0] + 1.1 + 2.4 * lunge, m * ankle[1] * 0.8, 2.3 + 3.2 * lunge)
                ft = (foot[0] + 1.2 + 4.4 * lunge, m * foot[1] * 0.68, 2.7 + 4.4 * lunge)
            elif grooming and i == 0:
                ph = t * 6.5 + (0 if m > 0 else math.pi)
                hp = (hip[0], m * hip[1], 1.9 + 0.4 * groom_amt)
                kn = (knee[0] * 0.60, m * (knee[1] * 1.05 + 0.55 * groom_amt), 3.0 + 0.45 * groom_amt)
                ak = (5.2 + math.cos(ph) * 0.8, m * (1.85 + math.sin(ph) * 0.5),
                      4.1 + 0.35 * math.sin(ph) + 0.35 * groom_amt)
                ft = (5.5 + math.cos(ph) * (1.25 + 0.35 * groom_amt),
                      m * (1.45 + math.sin(ph) * (0.70 + 0.30 * groom_amt)),
                      4.75 + 0.55 * math.sin(ph) + 0.45 * groom_amt)
            elif grooming:
                hp = (hip[0], m * hip[1] * 1.08, 1.0)
                kn = (knee[0] * 0.9, m * knee[1] * 1.16, 1.5)
                ak = (ankle[0] - 0.5, m * ankle[1] * 1.18, 0.85)
                ft = (foot[0] - 0.9, m * foot[1] * 1.18, 0.3)
            elif eating and i == 0:
                rub = math.sin(t * 16 + (0 if m > 0 else math.pi)) * 1.05
                hp = (hip[0], m * hip[1], 1.0)
                kn = (knee[0], m * knee[1], foot_z * 0.55 + 0.95)
                ak = (ankle[0] * 0.72 + 0.6, m * (ankle[1] * 0.62 + rub * 0.5),
                      foot_z * 0.25 + 0.65)
                ft = (foot[0] * 0.55 + 1.0, m * (foot[1] * 0.45 + rub), foot_z + 0.45)
            elif eating:
                hp = (hip[0], m * hip[1], 1.0)
                kn = (knee[0], m * knee[1], foot_z * 0.5 + 0.85)
                ak = (ankle[0], m * ankle[1], foot_z * 0.22 + 0.45)
                ft = (foot[0], m * foot[1], foot_z)
            elif fly_amt > 0.02:
                jit = math.sin(t * 30 + i * 2.1) * 0.45
                if i == 0:
                    hp = (3.5, m * 1.1, 0.8)
                    kn = (4.2, m * 1.7, 0.0)
                    ak = (4.4, m * 1.4, -1.0)
                    ft = (4.5, m * 1.1, -1.7 + jit * 0.4)
                elif i == 1:
                    hp = (1.1, m * 1.3, 0.8)
                    kn = (0.9, m * 2.2, -0.1)
                    ak = (0.4, m * 1.9, -1.2)
                    ft = (-0.2, m * 1.5, -2.0 + jit * 0.4)
                else:
                    hp = (-1.2, m * 1.2, 0.8)
                    kn = (-1.8, m * 2.1, -0.1)
                    ak = (-2.6, m * 1.8, -1.2)
                    ft = (-3.3, m * 1.4, -2.0 + jit * 0.4)
            else:
                g = (i + (0 if m > 0 else 1)) % 2
                phs = fly.leg_phase * 6 + g * math.pi
                stride = math.sin(phs) * 1.7
                lift = max(0.0, math.cos(phs)) * 1.5
                hp = (hip[0], m * hip[1], 1.0)
                kn = (knee[0], m * knee[1], 1.65 + lift * 0.45)
                ak = (ankle[0] + stride * 0.5, m * ankle[1], 0.95 + lift * 0.8)
                ft = (foot[0] + stride, m * foot[1], 0.32 + lift)

            if grooming and i == 0:
                tc = mix(FLY_SKIN["leg"], (222, 198, 148), 0.40)
                sc = mix(FLY_SKIN["leg_dark"], (210, 182, 130), 0.45)
            else:
                tc, sc = FLY_SKIN["leg"], FLY_SKIN["leg_dark"]
            if lod_close:
                canvas.add_capsule(hp, kn, 0.66, 0.46, col=tc, spec=0.25, mat=_MAT_FLY_LEG, blend=0.25)
                canvas.add_capsule(kn, ak, 0.44, 0.28, col=sc, spec=0.24, mat=_MAT_FLY_LEG, blend=0.18)
                canvas.add_capsule(ak, ft, 0.26, 0.16, col=sc, spec=0.22, mat=_MAT_FLY_LEG, blend=0.12)
            else:
                canvas.add_capsule(hp, kn, 0.55, 0.55, col=tc, spec=0.25, mat=_MAT_FLY_LEG, blend=0.0)
                canvas.add_capsule(kn, ft, 0.34, 0.34, col=sc, spec=0.24, mat=_MAT_FLY_LEG, blend=0.0)

    # ---- 5. Z 遮挡半透明虹彩翅 + 翅脉 + 振翅残影 ----
    quiver = 0.20 * groom_amt * (0.55 + 0.45 * math.sin(t * 17))
    spread = clamp(fly_amt * 1.25 + quiver + 0.52 * lunge, 0.0, 1.0)
    beat = math.sin(fly.wing_phase)
    for m in (-1, 1):
        ph = fly.wing_phase + (0.0 if m > 0 else math.pi)
        b = beat if m > 0 else math.sin(ph)
        root, tip = _wing_quad(spread, b, m)
        w = FLY_WING["width"] * (0.74 + 0.26 * spread)
        pts, veins = _wing_geom(root, tip, w)
        irid = mix(FLY_SKIN["wing"], (244, 228, 240) if b > 0 else (208, 238, 246),
                   0.38 * abs(b) + 0.15)
        alpha = int(108 + 42 * spread)
        canvas.add_translucent_poly(pts, irid, alpha, lines=veins if lod_close else veins[:2], z_bias=0.2)
        if lod_close and spread > 0.38:
            for lag, ea in ((0.55, 34), (1.10, 18)):
                b_lag = math.sin(ph - lag)
                r2, t2 = _wing_quad(spread, b_lag, m)
                p2, _ = _wing_geom(r2, t2, w * 0.96)
                canvas.add_translucent_poly(p2, irid, ea, z_bias=0.1)

    canvas.finish(painter, layer=painter.MAIN, bias=0.1, shade_fn=_fly_shade,
                  sss=0.08, rim=0.14, shininess=28.0)
