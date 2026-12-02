"""极简 3D 渲染层：透视投影 + 画家算法（按深度从远到近绘制），基于 pygame 2D 图元。

不依赖 OpenGL，保证在任何能跑 pygame 的机器上工作，且无头渲染可用于自动化测试。
"""

from __future__ import annotations

import math

import numpy as np
import pygame

W, H = 1280, 800
UP = pygame.math.Vector3(0, 0, 1)
V3 = pygame.math.Vector3


def clamp(x, a, b):
    return max(a, min(b, x))


def shade(color, k):
    r = int(color[0] * k)
    g = int(color[1] * k)
    b = int(color[2] * k)
    return (0 if r < 0 else (255 if r > 255 else r),
            0 if g < 0 else (255 if g > 255 else g),
            0 if b < 0 else (255 if b > 255 else b))


def view_scale(cam):
    """相机视口高度相对设计分辨率(H)的倍率。

    屏幕像素相关的阈值(细节 LOD、水面采样步长)都应乘上它，这样在 Retina 2x
    像素下"多大算近"、"采多少样"与 1280x800 时一致，渲染开销不随分辨率膨胀。
    """
    return cam.h / H


def mix(a, b, f):
    """颜色线性插值: f=0 → a, f=1 → b。"""
    if f <= 0.0:
        return a
    if f >= 1.0:
        return b
    r = int(a[0] + (b[0] - a[0]) * f)
    g = int(a[1] + (b[1] - a[1]) * f)
    b_ = int(a[2] + (b[2] - a[2]) * f)
    return (0 if r < 0 else (255 if r > 255 else r),
            0 if g < 0 else (255 if g > 255 else g),
            0 if b_ < 0 else (255 if b_ > 255 else b_))


# 世界空间的主光方向(俯视投影, 西北方高角度的太阳), 所有明暗都按它保持一致
LIGHT_XY = (-0.58, -0.42)
SUN_DIR = V3(-0.56, -0.40, 0.72).normalize()
WHITE = (255, 255, 255)
_SKY_AMBIENT = (196, 224, 242)
_GROUND_AMBIENT = (42, 74, 64)
_SUN_COLOR = (255, 248, 228)

# 风格参数：整体偏"哑光卡通"而不是塑料球——边缘只略压暗, 高光小而淡, 描边很轻。
EDGE_K = 0.80            # 暗面 = 本色 × EDGE_K
LIT_K = 1.07             # 亮面 = 本色 × LIT_K
SPEC_MIX = 0.30          # 镜面高光与白色的混合比(越大越亮)
SPEC_SIZE = 0.17         # 镜面高光半径 / 球半径
OUTLINE_K = 0.70         # 描边颜色


def add_light(color, k=0.25):
    return mix(color, WHITE, k)


def shade_surface(base_col, normal, view_dir=None, spec=0.22, shininess=18.0,
                  rim=0.10, ao=1.0):
    """物理启发式曲面着色：半球环境光 + 柔和太阳漫反射 + Blinn-Phong 高光 + 菲涅尔轮廓光。"""
    hemi = 0.5 + 0.5 * clamp(normal.z, -1.0, 1.0)
    amb_r = _GROUND_AMBIENT[0] + (_SKY_AMBIENT[0] - _GROUND_AMBIENT[0]) * hemi
    amb_g = _GROUND_AMBIENT[1] + (_SKY_AMBIENT[1] - _GROUND_AMBIENT[1]) * hemi
    amb_b = _GROUND_AMBIENT[2] + (_SKY_AMBIENT[2] - _GROUND_AMBIENT[2]) * hemi

    ndotl = clamp((normal.dot(SUN_DIR) + 0.22) / 1.22, 0.0, 1.0)
    diff_k = 0.56 * ndotl + 0.48
    r = base_col[0] * (amb_r / 255.0 * 0.42 + _SUN_COLOR[0] / 255.0 * diff_k * 0.72) * ao
    g = base_col[1] * (amb_g / 255.0 * 0.42 + _SUN_COLOR[1] / 255.0 * diff_k * 0.72) * ao
    b = base_col[2] * (amb_b / 255.0 * 0.42 + _SUN_COLOR[2] / 255.0 * diff_k * 0.72) * ao

    if view_dir is not None:
        if spec > 0.0:
            hv = SUN_DIR + view_dir
            hlen = hv.length()
            if hlen > 1e-6:
                hv /= hlen
                sp = max(0.0, normal.dot(hv)) ** shininess * spec
                r += _SUN_COLOR[0] * sp
                g += _SUN_COLOR[1] * sp
                b += _SUN_COLOR[2] * sp
        if rim > 0.0:
            ndotv = clamp(normal.dot(view_dir), 0.0, 1.0)
            fres = (1.0 - ndotv) ** 2.6 * rim
            r += _SKY_AMBIENT[0] * fres
            g += _SKY_AMBIENT[1] * fres
            b += _SKY_AMBIENT[2] * fres

    return (clamp(int(r), 0, 255), clamp(int(g), 0, 255), clamp(int(b), 0, 255))


def _screen_light(cam):
    """把世界光方向投影成屏幕方向, 让高光永远朝着光源那一侧。"""
    p0 = cam.project(V3(0, 0, 0))
    p1 = cam.project(V3(LIGHT_XY[0] * 120, LIGHT_XY[1] * 120, 0))
    if p0 is None or p1 is None:
        return (-0.55, -0.83)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy) or 1.0
    return (dx / n, dy / n)


_BLOBS = {}
_SHADOW_SCALED = {}


def _shadow_blob(size=80, alpha=132):
    """预生成一张径向衰减的软阴影贴图(只做一次, 之后复用/缩放)。"""
    key = (size, alpha)
    surf = _BLOBS.get(key)
    if surf is None:
        surf = pygame.Surface((size, size), pygame.SRCALPHA)
        c = size / 2
        for i in range(size // 2, 0, -1):
            f = i / (size / 2)
            a = int(alpha * (1.0 - f) ** 1.15)
            pygame.draw.circle(surf, (6, 22, 18, a), (int(c), int(c)), i)
        _BLOBS[key] = surf
    return surf


def soft_shadow(painter, cam, pos, rx, ry=None, strength=1.0, bias=-6.0, layer=4):
    """地面柔光阴影: 一张径向渐变贴图按投影尺寸缩放贴到地面上(比硬多边形柔很多)。"""
    ry = rx if ry is None else ry
    p = cam.project(pos)
    if p is None:
        return
    sx, sy, depth = p
    w = cam.screen_radius(rx, depth)
    h = cam.screen_radius(ry, depth)
    if w < 1.0 or h < 1.0:
        return
    blob = _shadow_blob(80, int(clamp(96 * strength, 14, 130)))
    size = (max(2, int(w * 1.8)), max(2, int(h * 1.8)))
    key = (int(strength * 1000), size[0] // 4, size[1] // 4)
    img = _SHADOW_SCALED.get(key)
    if img is None:
        img = pygame.transform.smoothscale(blob, size)
        if len(_SHADOW_SCALED) > 400:            # 机位变化后旧尺寸会堆积, 定期清一次
            _SHADOW_SCALED.clear()
        _SHADOW_SCALED[key] = img

    def draw(s, sx=sx, sy=sy, size=size, img=img):
        s.blit(img, (int(sx - size[0] / 2), int(sy - size[1] / 2)))

    painter.add(depth - bias, draw, layer)


def ellipse_pts(cx, cy, z, rx, ry, heading=0.0, n=14):
    """世界空间水平椭圆的多边形顶点。"""
    c, s = math.cos(heading), math.sin(heading)
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        ex, ey = math.cos(a) * rx, math.sin(a) * ry
        pts.append(V3(cx + ex * c - ey * s, cy + ex * s + ey * c, z))
    return pts


class Camera3D:
    def __init__(self, pos, target, focal=1400.0, cx=W / 2, cy=H * 0.44):
        self.pos = V3(pos)
        self.target = V3(target)
        self.focal = focal
        self.cx, self.cy = cx, cy
        self.w, self.h = W, H
        self._calc()

    def set_viewport(self, w, h, focal):
        """切换渲染视口（窗口缩放 / 全屏 / 画质档位变化时调用）。

        主点按设计比例重排 (cx=w/2, cy=0.44h)，焦距由调用方给出：保持竖直视场角
        不变就能让 16:10 以外的窗口只是多看见/少看见两侧，而不是画面变形。
        """
        self.w, self.h = int(w), int(h)
        self.focal = float(focal)
        self.cx, self.cy = self.w / 2, self.h * 0.44

    def _calc(self):
        self.fwd = (self.target - self.pos).normalize()
        self.right = self.fwd.cross(UP)
        if self.right.length_squared() < 1e-6:
            self.right = V3(1, 0, 0)
        self.right.normalize_ip()
        self.up = self.right.cross(self.fwd).normalize()

    def set_view(self, pos, target):
        self.pos.update(pos)
        self.target.update(target)
        self._calc()

    NEAR = 14.0                          # 近平面距离

    def view(self, p):
        """世界坐标 → 视空间 (右, 上, 前)。"""
        d = p - self.pos
        return (d.dot(self.right), d.dot(self.up), d.dot(self.fwd))

    def project_v(self, v):
        vx, vy, vz = v
        return (self.cx + self.focal * vx / vz,
                self.cy - self.focal * vy / vz,
                vz)

    def project(self, p):
        d = p - self.pos
        depth = d.dot(self.fwd)
        if depth < self.NEAR:
            return None
        return (self.cx + self.focal * d.dot(self.right) / depth,
                self.cy - self.focal * d.dot(self.up) / depth,
                depth)

    def screen_radius(self, r, depth):
        return self.focal * r / depth


class SubCamera:
    """把主相机的成像平面平移/放大后的"子相机"。

    生物在自己的离屏画布里绘制时用它：屏幕坐标 = (主相机屏幕坐标 - 画布原点) × ss。
    因此焦距与主点按同样规则变换, 其余几何量(位置/朝向)与主相机完全一致——
    渲染图元拿到子相机就照常工作, 不需要任何特判。
    """

    def __init__(self, cam, ox, oy, ss):
        self.pos, self.target = cam.pos, cam.target
        self.fwd, self.right, self.up = cam.fwd, cam.right, cam.up
        self.NEAR = cam.NEAR
        self.ss = ss
        self.focal = cam.focal * ss
        self.cx = (cam.cx - ox) * ss
        self.cy = (cam.cy - oy) * ss
        self.w, self.h = cam.w, cam.h

    def project(self, p):
        d = p - self.pos
        depth = d.dot(self.fwd)
        if depth < self.NEAR:
            return None
        return (self.cx + self.focal * d.dot(self.right) / depth,
                self.cy - self.focal * d.dot(self.up) / depth,
                depth)

    def view(self, p):
        """世界坐标 → 视空间(子相机只是平移放大像平面, 视空间与主相机一致)。"""
        d = p - self.pos
        return (d.dot(self.right), d.dot(self.up), d.dot(self.fwd))

    def project_v(self, v):
        vx, vy, vz = v
        return (self.cx + self.focal * vx / vz, self.cy - self.focal * vy / vz, vz)

    def screen_radius(self, r, depth):
        return self.focal * r / depth


class Painter:
    """多层画家算法: 按 layer 从小到大分批绘制, 层内按深度远→近。
    层号约定: 0=水面 1=水波/焦散/涟漪 2=荷叶 3=岸上立体物 4=生物与食饵。
    大片地面永远先于站在它上面的生物; 立体物之间仍按深度互相遮挡。"""

    WATER, FX, PAD, BANK, MAIN = 0, 1, 2, 3, 4

    def __init__(self):
        self.layers = {}

    def add(self, depth, fn, layer=MAIN):
        self.layers.setdefault(layer, []).append((depth, fn))

    def flush(self, surf):
        for k in sorted(self.layers):
            items = self.layers[k]
            for _, fn in sorted(items, key=lambda it: -it[0]):
                fn(surf)
            self.layers[k].clear()

    def creature(self, cam, center, radius, layer=MAIN, bias=0.0, ss=3,
                 pad=1.22, opacity=255):
        """把一只生物画进独立的超采样画布, 再整体抗锯齿贴回场景。

        好处有三：轮廓不再是硬多边形锯齿；同一生物内部由子 painter 稳定排序,
        不会与自身抖动；对外只占一个绘制项, 场景排序更省。
        用法：
            with painter.creature(cam, pos, 40) as (sub, scam):
                blob(sub, scam, ...)
        """
        return _CreatureScope(self, cam, center, radius, layer, bias, ss, pad, opacity)


class _CreatureScope:
    def __init__(self, painter, cam, center, radius, layer, bias, ss, pad, opacity):
        self.painter, self.cam, self.center = painter, cam, center
        self.radius, self.layer, self.bias = radius, layer, bias
        self.ss, self.pad, self.opacity = ss, pad, opacity
        self.active = False

    def __enter__(self):
        cam = self.cam
        p = cam.project(self.center)
        if p is None:                                   # 整体在近平面之后
            return _Discard(), _NullCamera()
        sx, sy, depth = p
        r = cam.screen_radius(self.radius * self.pad, depth)
        if r < 1.0:
            return _Discard(), _NullCamera()
        x0 = int(sx - r)
        y0 = int(sy - r)
        x1 = int(sx + r) + 1
        y1 = int(sy + r) + 1
        # 裁到屏幕内(生物在画面边缘时只画露出的一半, 省填充)
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(cam.w, x1), min(cam.h, y1)
        if cx1 - cx0 < 2 or cy1 - cy0 < 2:
            return _Discard(), _NullCamera()
        self.box = (cx0, cy0, cx1, cy1)
        self.ss_surf = pygame.Surface(((cx1 - cx0) * self.ss, (cy1 - cy0) * self.ss),
                                      pygame.SRCALPHA)
        self.sub = Painter()
        self.scam = SubCamera(cam, cx0, cy0, self.ss)
        self.depth = depth
        self.active = True
        return self.sub, self.scam

    def __exit__(self, *exc):
        if not self.active:
            return False
        self.sub.flush(self.ss_surf)
        x0, y0, x1, y1 = self.box
        img = pygame.transform.smoothscale(self.ss_surf, (x1 - x0, y1 - y0))
        if self.opacity < 255:
            img.set_alpha(self.opacity)
        depth = self.depth - self.bias
        self.painter.add(depth, lambda s, img=img, x0=x0, y0=y0: s.blit(img, (x0, y0)),
                         self.layer)
        return False


class _Discard:
    """生物完全在画面外时的空 painter: 绘制调用被安静丢弃。"""

    WATER, FX, PAD, BANK, MAIN = 0, 1, 2, 3, 4

    def add(self, *a, **k):
        pass


class _NullCamera:
    """空相机: 所有图元都会因"在近平面之外"而直接返回, 不产生任何绘制。"""

    focal, cx, cy = 1.0, 0.0, 0.0
    NEAR, w, h = 1.0, 0, 0
    pos = V3(0, 0, 0)

    def project(self, p):
        return None

    def view(self, p):
        return (0.0, 0.0, -1.0)

    def project_v(self, v):
        return (0.0, 0.0, 0.0)

    def screen_radius(self, r, depth):
        return 0.0
def clip_near(pts, near):
    """Sutherland–Hodgman: 对近平面(vz >= near)裁剪视空间点列 (vx, vy, vz)。"""
    out = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        a_in = a[2] >= near
        b_in = b[2] >= near
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (near - a[2]) / (b[2] - a[2])
            out.append((a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t, near))
    return out


def offscreen(pts2d, cam):
    """多边形是否整体落在绘制目标之外（可以整面跳过）。

    pygame.draw.polygon 会沿多边形的整个竖向范围逐扫描线求交：远岸地形的外圈
    能伸到画面上方几万像素处，一个这样的空面就要空转几百微秒。
    """
    ss = getattr(cam, "ss", 1.0)
    xs = [p[0] for p in pts2d]
    ys = [p[1] for p in pts2d]
    return (max(xs) < -2.0 or min(xs) > cam.w * ss + 2.0
            or max(ys) < -2.0 or min(ys) > cam.h * ss + 2.0)


def flat_polygon(painter, cam, pts3, color, outline=None, owidth=2, bias=0.0, layer=4,
                 aa=False):
    """水平多边形（世界坐标点列），近平面裁剪后按平均深度排序。

    aa=True 时额外用抗锯齿线沿同一条边描一圈同色——填色本身是硬边的,
    这一圈会把边界像素混合掉, 荷叶/叶缘这类大块轮廓就不再是锯齿状。
    """
    vs = [cam.view(p) for p in pts3]
    vs = clip_near(vs, cam.NEAR)
    if len(vs) < 3:
        return None
    pts2d = [(cam.cx + cam.focal * vx / vz, cam.cy - cam.focal * vy / vz)
             for vx, vy, vz in vs]
    depth = sum(vz for _, _, vz in vs) / len(vs)

    def draw(s, pts=pts2d, c=color, o=outline, w=owidth, aa=aa):
        pygame.draw.polygon(s, c, pts)
        if aa and len(pts) > 2:
            pygame.draw.aalines(s, c, True, pts)
        if o:
            pygame.draw.polygon(s, o, pts, w)

    if not offscreen(pts2d, cam):
        painter.add(depth - bias, draw, layer)
    return depth - bias


def sphere(painter, cam, pos, r, color, bias=0.0, layer=4, sheen=1.0):
    """球体：边缘压暗 + 逐层向光面提亮 + 镜面高光 + 细描边。
    bias>0 = 视觉上前置。sheen<1 可把高光压得更哑(灌木/岩石这类粗糙表面)。"""
    p = cam.project(pos)
    if p is None:
        return
    sx, sy, depth = p
    rs = cam.screen_radius(r, depth)
    if rs < 0.55:
        return
    rad = min(max(1, int(rs)), 4000)
    lx, ly = _screen_light(cam)
    dark = shade(color, EDGE_K)
    lit = add_light(shade(color, LIT_K), 0.06)
    steps = 2 if rad <= 7 else 4                # 小球少画几层, 省时间也够看
    rings = [(max(1, int(rad * (1 - 0.46 * (i + 1) / steps))),
              (lx * 0.34 * rad * (i + 1) / steps, ly * 0.34 * rad * (i + 1) / steps),
              mix(dark, lit, ((i + 1) / steps) ** 0.85)) for i in range(steps)]
    hx, hy = lx * 0.38 * rad, ly * 0.38 * rad
    spec = max(1, int(rad * SPEC_SIZE * sheen))

    def draw(s, sx=sx, sy=sy, rad=rad, dark=dark, rings=rings, hx=hx, hy=hy,
             spec=spec, color=color, sheen=sheen):
        pygame.draw.circle(s, dark, (int(sx), int(sy)), rad)
        for rr, (ox, oy), col in rings:
            pygame.draw.circle(s, col, (int(sx + ox), int(sy + oy)), rr)
        if rad >= 8 and sheen > 0:
            pygame.draw.circle(s, mix(color, WHITE, SPEC_MIX * sheen),
                               (int(sx + hx), int(sy + hy)), spec)
        if rad >= 9 and sheen > 0.5:
            pygame.draw.circle(s, shade(color, OUTLINE_K), (int(sx), int(sy)), rad, 1)

    painter.add(depth - r * 0.01 - bias, draw, layer)


def draw_mesh(painter, cam, verts, faces, layer=4, bias=0.0, cull=True,
              spec=0.20, shininess=18.0, rim=0.10, outline_k=None, snap=True):
    """真正带法线光照的 3D 网格绘制器。

    verts: V3 顶点列表
    faces: [(indices, color), ...] 或 [(indices, color, opts_dict), ...]
           indices 按逆时针(CCW)朝外排列。
    """
    if cam.w <= 0 or not faces:
        return
    vs = [cam.view(v) for v in verts]
    near = cam.NEAR
    cam_pos = cam.pos
    cx, cy, focal = cam.cx, cam.cy, cam.focal

    for f_entry in faces:
        if len(f_entry) == 2:
            idxs, col = f_entry
            opts = None
        else:
            idxs, col, opts = f_entry

        n_idx = len(idxs)
        if n_idx < 3:
            continue
        v0 = verts[idxs[0]]
        v1 = verts[idxs[1]]
        v2 = verts[idxs[2]]
        normal = (v1 - v0).cross(v2 - v0)
        nlen = normal.length()
        if nlen < 1e-7:
            continue
        normal /= nlen

        center = V3(0.0, 0.0, 0.0)
        for idx in idxs:
            center += verts[idx]
        center /= n_idx

        view_vec = cam_pos - center
        vlen = view_vec.length()
        view_dir = view_vec / vlen if vlen > 1e-6 else V3(0.0, 0.0, 1.0)

        f_cull = opts.get("cull", cull) if opts else cull
        if f_cull and normal.dot(view_dir) <= 0.0:
            continue
        if not f_cull and normal.dot(view_dir) < 0.0:
            normal = -normal

        f_vs = [vs[idx] for idx in idxs]
        if any(v[2] < near for v in f_vs):
            f_vs = clip_near(f_vs, near)
            if len(f_vs) < 3:
                continue

        if snap:
            pts2d = [(int(round(cx + focal * vx / vz)), int(round(cy - focal * vy / vz)))
                     for vx, vy, vz in f_vs]
        else:
            pts2d = [(cx + focal * vx / vz, cy - focal * vy / vz)
                     for vx, vy, vz in f_vs]
        if offscreen(pts2d, cam):
            continue

        depth = sum(vz for _, _, vz in f_vs) / len(f_vs)
        f_spec = opts.get("spec", spec) if opts else spec
        f_shin = opts.get("shininess", shininess) if opts else shininess
        f_rim = opts.get("rim", rim) if opts else rim
        f_ao = opts.get("ao", 1.0) if opts else 1.0
        f_bias = opts.get("bias", bias) if opts else bias

        lit_col = shade_surface(col, normal, view_dir, spec=f_spec,
                                shininess=f_shin, rim=f_rim, ao=f_ao)
        out_col = shade(lit_col, outline_k) if outline_k else None

        def draw(s, pts=pts2d, c=lit_col, o=out_col):
            pygame.draw.polygon(s, c, pts)
            if o:
                pygame.draw.polygon(s, o, pts, 1)

        painter.add(depth - f_bias, draw, layer)


def build_tube_mesh(rings, ring_colors, close_start=True, close_end=True,
                    ring_aos=None, specs=None):
    """将多圈 3D 顶点缝合成封闭的管状/躯干网格（CCW 朝外法线）。

    rings: 长度 >= 2 的列表，每圈 M 个 V3 顶点（绕体轴右手定则排列）。
    ring_colors: 与 rings 等长，可以是每圈一个颜色，或长度为 M 的逐顶点/面颜色列表。
    """
    verts = []
    faces = []
    n_rings = len(rings)
    if n_rings < 2:
        return verts, faces
    m = len(rings[0])
    for r in rings:
        verts.extend(r)

    def _face_col(ri, ji):
        rc = ring_colors[ri]
        if isinstance(rc[0], (tuple, list)):
            return rc[ji % len(rc)]
        return rc

    for i in range(n_rings - 1):
        base0 = i * m
        base1 = (i + 1) * m
        for j in range(m):
            j1 = (j + 1) % m
            c0 = _face_col(i, j)
            c1 = _face_col(i + 1, j)
            col = mix(c0, c1, 0.5)
            opts = None
            if ring_aos is not None or specs is not None:
                opts = {}
                if ring_aos is not None:
                    ao0 = ring_aos[i][j] if isinstance(ring_aos[i], (list, tuple)) else ring_aos[i]
                    ao1 = ring_aos[i + 1][j] if isinstance(ring_aos[i + 1], (list, tuple)) else ring_aos[i + 1]
                    opts["ao"] = 0.5 * (ao0 + ao1)
                if specs is not None:
                    sp = specs[i][j] if isinstance(specs[i], (list, tuple)) else specs[i]
                    opts["spec"] = sp
            quad = (base0 + j, base0 + j1, base1 + j1, base1 + j)
            faces.append((quad, col, opts) if opts else (quad, col))

    if close_start:
        c_pos = sum(rings[0], V3(0, 0, 0)) / m
        c_idx = len(verts)
        verts.append(c_pos)
        for j in range(m):
            j1 = (j + 1) % m
            faces.append(((c_idx, j1, j), _face_col(0, j)))

    if close_end:
        c_pos = sum(rings[-1], V3(0, 0, 0)) / m
        c_idx = len(verts)
        verts.append(c_pos)
        base_last = (n_rings - 1) * m
        for j in range(m):
            j1 = (j + 1) % m
            faces.append(((c_idx, base_last + j, base_last + j1), _face_col(-1, j)))

    return verts, faces


def build_rock_mesh(center, rx, ry, rz, seed, base_col, moss_col=None,
                    lat_steps=5, lon_steps=9, flat_bottom=True):
    """构造多面体河石网格：多频变形 + 底部压平 + 顶面青苔自动着色。"""
    cx, cy, cz = center.x, center.y, center.z
    verts = []
    faces = []
    # 极点
    z_bot = cz - rz * (0.35 if flat_bottom else 1.0)
    z_top = cz + rz * (0.95 + 0.14 * math.sin(seed * 1.7))
    bot_idx = 0
    verts.append(V3(cx, cy, z_bot))

    rings_idx = []
    for i in range(1, lat_steps):
        f = i / lat_steps
        phi = -math.pi * 0.42 + math.pi * 0.84 * f
        cphi, sphi = math.cos(phi), math.sin(phi)
        ring = []
        for j in range(lon_steps):
            th = math.tau * j / lon_steps
            cth, sth = math.cos(th), math.sin(th)
            # 确定性多频岩石棱角起伏
            n1 = 0.18 * math.sin(th * 2.0 + seed * 1.3 + phi * 1.7)
            n2 = 0.11 * math.cos(th * 3.0 - seed * 2.1 + phi * 2.4)
            n3 = 0.06 * math.sin(th * 5.0 + seed * 3.7)
            disp = 1.0 + n1 + n2 + n3
            vx = cx + rx * cphi * cth * disp
            vy = cy + ry * cphi * sth * disp
            vz = cz + rz * sphi * (0.95 + 0.15 * math.cos(th * 2.0 + seed))
            if flat_bottom and vz < z_bot:
                vz = z_bot
            ring.append(len(verts))
            verts.append(V3(vx, vy, vz))
        rings_idx.append(ring)

    top_idx = len(verts)
    verts.append(V3(cx + rx * 0.08 * math.cos(seed),
                    cy + ry * 0.08 * math.sin(seed), z_top))

    def _rock_face(idxs):
        v0, v1, v2 = verts[idxs[0]], verts[idxs[1]], verts[idxs[2]]
        n = (v1 - v0).cross(v2 - v0)
        nl = n.length()
        nz = n.z / nl if nl > 1e-6 else 0.0
        fc = sum((verts[k] for k in idxs), V3(0, 0, 0)) / len(idxs)
        h_frac = clamp((fc.z - z_bot) / max(1e-3, z_top - z_bot), 0.0, 1.0)
        col = mix(shade(base_col, 0.72), add_light(base_col, 0.08), h_frac)
        sp = 0.14
        if moss_col is not None and nz > 0.56 and h_frac > 0.45:
            mf = clamp((nz - 0.56) / 0.30, 0.0, 1.0) * clamp((h_frac - 0.45) / 0.30, 0.0, 1.0)
            col = mix(col, moss_col, mf * 0.85)
            sp = 0.06
        faces.append((idxs, col, {"spec": sp, "ao": 0.78 + 0.22 * h_frac}))

    # 底部扇面 (CCW 朝下)
    r0 = rings_idx[0]
    for j in range(lon_steps):
        j1 = (j + 1) % lon_steps
        _rock_face((bot_idx, r0[j1], r0[j]))

    # 中间条带 (CCW 朝外)
    for i in range(len(rings_idx) - 1):
        ra, rb = rings_idx[i], rings_idx[i + 1]
        for j in range(lon_steps):
            j1 = (j + 1) % lon_steps
            _rock_face((ra[j], ra[j1], rb[j1], rb[j]))

    # 顶部扇面 (CCW 朝上)
    rt = rings_idx[-1]
    for j in range(lon_steps):
        j1 = (j + 1) % lon_steps
        _rock_face((top_idx, rt[j], rt[j1]))

    return verts, faces


def ribbon_pts(width_fn, s0, s1, n=22, cap_n=9):
    """把"沿体轴的半宽函数"变成一条圆头的闭合有机轮廓(2D 局部坐标, +x 为前)。

    蛙、虫的身体都不是椭圆——前窄后宽、肩部略收、吻端圆钝。这里只描述
    "每个 s 处有多宽", 两端自动补半圆帽, 得到的就是一条平滑闭合曲线。
    """
    pts = []
    for i in range(n + 1):                       # 右侧: 后 → 前
        s = s0 + (s1 - s0) * i / n
        pts.append((s, max(0.0, width_fn(s))))
    r_cap = max(0.0, width_fn(s1))
    if r_cap > 0.01:                             # 吻端圆帽
        for i in range(1, cap_n):
            a = -math.pi / 2 + math.pi * i / cap_n
            pts.append((s1 + math.cos(a) * r_cap, math.sin(a) * r_cap))
    for i in range(n, -1, -1):                   # 左侧: 前 → 后
        s = s0 + (s1 - s0) * i / n
        pts.append((s, -max(0.0, width_fn(s))))
    r_cap = max(0.0, width_fn(s0))
    if r_cap > 0.01:                             # 尾端圆帽
        for i in range(1, cap_n):
            a = math.pi / 2 + math.pi * i / cap_n
            pts.append((s0 + math.cos(a) * r_cap, math.sin(a) * r_cap))
    return pts


def scaled2d(pts, k, lx=0.0, ly=0.0):
    """2D 点列绕原点缩放并平移(做体块分层/高光内缩用)。"""
    return [(x * k + lx, y * k + ly) for x, y in pts]


def loft(painter, cam, section, c_side, c_top, layers=16, bias=0.0, layer=4,
         edge_k=0.64, light_mix=0.10):
    """把同一条闭合轮廓按高度逐层收拢堆叠成体块(底大顶小) → 连续的曲面明暗。

    section(f) 返回第 f 层(0=底, 1=顶)的世界坐标点列; 层与层之间用极小的色差,
    叠出来是光滑的球面渐变, 而不是"梯田"。用于蛙体、果蝇胸腹这类有厚度的躯干。
    """
    layers = max(3, int(layers))
    for i in range(layers):
        f = i / (layers - 1)
        col = mix(shade(c_side, edge_k), add_light(c_top, light_mix), f ** 0.9)
        flat_polygon(painter, cam, section(f), col, bias=bias + f * 0.03, layer=layer)


def dome(painter, cam, pts3, color, bias=0.0, layer=4, outline=None, owidth=1,
         sheen=0.35, color_top=None, steps=4, spread=0.13):
    """把水平多边形画成受光的穹顶/叶片：边缘压暗, 内缩逐层向光面提亮, 再点一块高光。

    用于青蛙身体、荷叶、石头顶面这类"有厚度、被光照到"的平面物。
    """
    vs = [cam.view(p) for p in pts3]
    vs = clip_near(vs, cam.NEAR)
    if len(vs) < 3:
        return None
    pts2d = [(cam.cx + cam.focal * vx / vz, cam.cy - cam.focal * vy / vz)
             for vx, vy, vz in vs]
    depth = sum(vz for _, _, vz in vs) / len(vs)
    cx = sum(p[0] for p in pts2d) / len(pts2d)
    cy = sum(p[1] for p in pts2d) / len(pts2d)
    span = max(2.0, sum(math.hypot(p[0] - cx, p[1] - cy) for p in pts2d) / len(pts2d))
    lx, ly = _screen_light(cam)
    edge = shade(color, EDGE_K)
    lit = add_light(shade(color_top if color_top is not None else color, LIT_K), 0.04)
    inner = []
    for i in range(1, steps + 1):
        f = i / steps
        k = 1.0 - 0.30 * f
        ox, oy = lx * span * spread * f, ly * span * spread * f
        inner.append(([(cx + (px - cx) * k + ox, cy + (py - cy) * k + oy)
                       for px, py in pts2d], mix(edge, lit, (f ** 0.9) * 0.92)))
    # 高光跟随形状：再叠几层向光侧偏移的小内缩多边形, 比画一颗亮圆点自然得多
    core = mix(edge, lit, 0.92)
    spots = []
    for i, (k, add) in enumerate(((0.52, 0.06), (0.34, 0.11), (0.20, 0.16))):
        ox, oy = lx * span * 0.30, ly * span * 0.24
        pts = [(cx + (px - cx) * k + ox, cy + (py - cy) * k + oy) for px, py in pts2d]
        spots.append((pts, mix(core, WHITE, add * min(1.0, sheen * 1.4))))

    def draw(s, pts2d=pts2d, edge=edge, inner=inner, outline=outline, owidth=owidth,
             spots=spots, sheen=sheen):
        pygame.draw.polygon(s, edge, pts2d)
        for pts, col in inner:
            pygame.draw.polygon(s, col, pts)
        if outline:
            pygame.draw.polygon(s, outline, pts2d, owidth)
        if sheen > 0:
            for pts, col in spots:
                pygame.draw.polygon(s, col, pts)

    painter.add(depth - bias, draw, layer)
    return depth - bias


def blob(painter, cam, cx, cy, z0, rx, ry, height, color, heading=0.0, layers=6,
         bias=0.0, layer=4, taper=0.34, outline=None):
    """椭球体体积：把若干层水平椭圆从下往上叠起来(底层暗而大、顶层亮而小)。

    比单张平面多边形多一整个维度的信息——侧面能看出"厚度", 顶面有受光渐变,
    用来做青蛙的身体/头、果蝇的胸部这类需要立体感的躯干。
    整块体一次提交给 painter, 因此层间顺序永远稳定(不会与自身发生深度排序抖动)。
    """
    layers = max(2, int(layers))
    slices = []
    for i in range(layers):
        f = i / (layers - 1)                      # 0 = 底部, 1 = 顶部
        k = 1.0 - taper * (f ** 1.6)              # 越靠顶越小
        # 层间色差压到很小(约 2~3%/层), 叠出来才是连续曲面而不是"梯田"
        col = mix(shade(color, 0.66), add_light(color, 0.12), f ** 0.85)
        ox = LIGHT_XY[0] * rx * 0.14 * f          # 顶部向光侧偏移
        oy = LIGHT_XY[1] * ry * 0.14 * f
        pts3 = ellipse_pts(cx + ox, cy + oy, z0 + height * f, rx * k, ry * k, heading)
        vs = clip_near([cam.view(p) for p in pts3], cam.NEAR)
        if len(vs) < 3:
            continue
        pts2d = [(cam.cx + cam.focal * vx / vz, cam.cy - cam.focal * vy / vz)
                 for vx, vy, vz in vs]
        slices.append((pts2d, col))
    if not slices:
        return
    p = cam.project(V3(cx, cy, z0 + height * 0.4))
    depth = p[2] if p else 0.0

    def draw(s, slices=slices, outline=outline):
        for pts2d, col in slices:
            pygame.draw.polygon(s, col, pts2d)
        if outline:
            pygame.draw.polygon(s, outline, slices[0][0], 2)

    painter.add(depth - bias, draw, layer)


def segment(painter, cam, a, b, color, width=2, bias=0.0, layer=4):
    """两点间线段。bias>0 = 视觉上前置(与 flat_polygon/blob/sphere 一致)。"""
    va, vb = cam.view(a), cam.view(b)
    near = cam.NEAR
    da, db = va[2] - near, vb[2] - near
    if da < 0 and db < 0:
        return
    if da < 0 or db < 0:                       # 一端在近平面后: 裁剪到近平面
        t = da / (da - db)
        vx = va[0] + (vb[0] - va[0]) * t
        vy = va[1] + (vb[1] - va[1]) * t
        vz = near
        if da < 0:
            va = (vx, vy, vz)
        else:
            vb = (vx, vy, vz)
    pa = cam.project_v(va)
    pb = cam.project_v(vb)
    depth = (pa[2] + pb[2]) / 2

    def draw(s, pa=pa, pb=pb, c=color, w=width):
        pygame.draw.line(s, c, (pa[0], pa[1]), (pb[0], pb[1]), w)

    painter.add(depth - bias, draw, layer)


def translucent_polys(painter, cam, items, alpha=110, bias=0.0, layer=4, lines=None):
    """半透明面片组(翅膀/蹼膜): 先画进独立 SRCALPHA 面, 再整体带 alpha 贴回。

    pygame.draw 直接写像素不做混合, 所以半透明只能靠 "独立面 + blit" 实现。
    同一组面片内部是覆盖关系, 这一组对外是一次混合, 视觉上正是翅膜该有的样子。
    items: [(世界坐标点列, 颜色)]
    lines: 可选 [(p0, p1, 颜色, 线宽)]，在同一个半透明图层内绘制翅脉/纹理。
    """
    polys, box = [], None
    depths = []
    for pts3, color in items:
        pts2 = [cam.project(p) for p in pts3]
        if any(p is None for p in pts2):
            return
        xy = [(p[0], p[1]) for p in pts2]
        polys.append((xy, color))
        depths.append(sum(p[2] for p in pts2) / len(pts2))
        xs = [p[0] for p in xy]
        ys = [p[1] for p in xy]
        b = (min(xs), min(ys), max(xs), max(ys))
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]),
                                     max(box[2], b[2]), max(box[3], b[3]))
    lines2 = []
    if lines:
        for p0, p1, lcol, lw in lines:
            a2 = cam.project(p0)
            b2 = cam.project(p1)
            if a2 is None or b2 is None:
                continue
            lines2.append(((a2[0], a2[1]), (b2[0], b2[1]), lcol, lw))
            b = (min(a2[0], b2[0]), min(a2[1], b2[1]),
                 max(a2[0], b2[0]), max(a2[1], b2[1]))
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]),
                                         max(box[2], b[2]), max(box[3], b[3]))
    if box is None:
        return
    x0, y0 = int(box[0]) - 2, int(box[1]) - 2
    w = max(2, int(box[2]) - x0 + 3)
    h = max(2, int(box[3]) - y0 + 3)
    if w > 3000 or h > 3000:
        return
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    for xy, color in polys:
        pts = [(px - x0, py - y0) for px, py in xy]
        pygame.draw.polygon(surf, color, pts)
        if len(pts) > 2:
            pygame.draw.aalines(surf, color, True, pts)
    for a2, b2, lcol, lw in lines2:
        pa = (a2[0] - x0, a2[1] - y0)
        pb = (b2[0] - x0, b2[1] - y0)
        if lw <= 1:
            pygame.draw.aaline(surf, lcol, pa, pb)
        else:
            pygame.draw.line(surf, lcol, pa, pb, lw)
    surf.set_alpha(alpha)
    depth = sum(depths) / len(depths) if depths else 1.0
    painter.add(depth - bias, lambda s, surf=surf, x0=x0, y0=y0: s.blit(surf, (x0, y0)),
                layer)


def polyline(painter, cam, pts3, color, width=1, layer=4, bias=0.0):
    """折线。层内深度取各点均值，支持 bias 偏移。"""
    pts2 = [cam.project(p) for p in pts3]
    if any(p is None for p in pts2):
        return
    pts2d = [(p[0], p[1]) for p in pts2]
    depth = sum(p[2] for p in pts2) / len(pts2)

    def draw(s, pts=pts2d, c=color, w=width):
        pygame.draw.lines(s, c, False, pts, w)

    painter.add(depth - bias, draw, layer)


def limb(painter, cam, a, b, r0, color, bias=0.0, layer=4, taper=0.62,
         shade_ratio=0.82, cap=False):
    """锥形肢体/茎：近端半径 r0、远端 r0×taper，带三段圆柱明暗与无尖刺外公切胶囊。

    bias>0 = 视觉上前置(与 sphere/flat_polygon 等一致); 细线/胶囊两条路径
    的符号必须一致, 否则肢体在远近之间缩放时前后关系会翻转。
    """
    va, vb = cam.view(a), cam.view(b)
    near = cam.NEAR
    if va[2] < near and vb[2] < near:
        return
    if va[2] < near or vb[2] < near:
        t = (near - va[2]) / (vb[2] - va[2])
        pt = (va[0] + (vb[0] - va[0]) * t,
              va[1] + (vb[1] - va[1]) * t, near)
        if va[2] < near:
            va = pt
        else:
            vb = pt
    pa, pb = cam.project_v(va), cam.project_v(vb)
    depth = (pa[2] + pb[2]) / 2
    ra = cam.screen_radius(r0, pa[2])
    rb = cam.screen_radius(r0 * taper, pb[2])
    if max(ra, rb) < 0.55:
        return
    ax, ay = pa[0], pa[1]
    bx, by = pb[0], pb[1]
    dx, dy = bx - ax, by - ay
    L = math.hypot(dx, dy)
    lx, ly = _screen_light(cam)
    dark = shade(color, shade_ratio)
    core = mix(color, add_light(color, 0.14), 0.55)
    ridge = add_light(color, 0.34)

    if L < 1e-3:
        rad = max(1, int(max(ra, rb)))

        def draw_dot(s, ax=ax, ay=ay, rad=rad, dark=dark, core=core, lx=lx, ly=ly):
            pygame.draw.circle(s, dark, (int(ax), int(ay)), rad)
            pygame.draw.circle(s, core, (int(ax + lx * rad * 0.2), int(ay + ly * rad * 0.2)),
                               max(1, int(rad * 0.65)))

        painter.add(depth - bias, draw_dot, layer)
        return

    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux
    base = math.atan2(ny, nx)

    if max(ra, rb) < 2.2:
        # 远/细肢体: 屏幕上一两个像素宽, 胶囊多边形看不出区别, 直接用线段更快
        a2, b2 = (pa[0], pa[1]), (pb[0], pb[1])

        def draw_thin(s, a2=a2, b2=b2, ra=ra, rb=rb, dark=dark, core=core,
                      lx=lx, ly=ly, cap=cap):
            w = max(ra, rb)
            pygame.draw.line(s, dark, a2, b2, max(2, int(w * 2)))
            ox, oy = lx * w * 0.45, ly * w * 0.45
            pygame.draw.line(s, core, (a2[0] + ox, a2[1] + oy), (b2[0] + ox, b2[1] + oy),
                             max(1, int(w)))
            if cap and ra >= 1.2:
                pygame.draw.circle(s, core, (int(a2[0]), int(a2[1])), max(1, int(ra * 0.8)))

        painter.add(depth - bias, draw_thin, layer)
        return

    cap_steps = 6

    def outline(ra_, rb_, ox=0.0, oy=0.0):
        # 严格外公切线胶囊，避免起点圆帽内折产生尖刺
        if L <= abs(ra_ - rb_) + 0.2:
            cx_, cy_, r_ = (ax, ay, ra_) if ra_ >= rb_ else (bx, by, rb_)
            return [(cx_ + ox + math.cos(math.tau * i / 12) * r_,
                     cy_ + oy + math.sin(math.tau * i / 12) * r_) for i in range(12)]
        alpha = math.asin(clamp((ra_ - rb_) / L, -0.92, 0.92))
        phi1 = base - alpha
        phi2 = base - math.pi + alpha
        pts = [(ax + math.cos(phi1) * ra_ + ox, ay + math.sin(phi1) * ra_ + oy)]
        for i in range(cap_steps + 1):
            ang = phi1 + (phi2 - phi1) * i / cap_steps
            pts.append((bx + math.cos(ang) * rb_ + ox, by + math.sin(ang) * rb_ + oy))
        phi2_a = base + math.pi + alpha
        phi1_a = base - alpha
        for i in range(cap_steps + 1):
            ang = phi2_a + (phi1_a - phi2_a) * i / cap_steps
            pts.append((ax + math.cos(ang) * ra_ + ox, ay + math.sin(ang) * ra_ + oy))
        return pts

    edge_pts = outline(ra, rb)
    hi_pts = outline(max(0.4, ra * 0.66), max(0.4, rb * 0.66),
                     lx * ra * 0.24, ly * ra * 0.24)
    spec_pts = outline(max(0.3, ra * 0.26), max(0.3, rb * 0.26),
                       lx * ra * 0.42, ly * ra * 0.42)

    def draw(s, edge_pts=edge_pts, hi_pts=hi_pts, spec_pts=spec_pts,
             dark=dark, core=core, ridge=ridge,
             ra=ra, rb=rb, ax=ax, ay=ay, bx=bx, by=by, lx=lx, ly=ly, cap=cap):
        pygame.draw.polygon(s, dark, edge_pts)
        pygame.draw.polygon(s, core, hi_pts)
        if max(ra, rb) >= 4.0:
            pygame.draw.polygon(s, ridge, spec_pts)
        if cap and ra >= 2.0:
            pygame.draw.circle(s, core, (int(ax + lx * ra * 0.24),
                                         int(ay + ly * ra * 0.24)), max(1, int(ra * 0.78)))
        if cap and rb >= 2.0:
            pygame.draw.circle(s, core, (int(bx + lx * rb * 0.24),
                                         int(by + ly * rb * 0.24)), max(1, int(rb * 0.78)))

    painter.add(depth - bias, draw, layer)


# ------------------------------------------------------------------ 逐像素解析 3D 软光栅画布
def _norm3(a):
    """(n, 3) 数组逐行模长。比 np.linalg.norm(axis=1) 快近一倍，且对列切片视图不复制。"""
    return np.sqrt(a[:, 0] * a[:, 0] + a[:, 1] * a[:, 1] + a[:, 2] * a[:, 2])


def _ipow(x, n):
    """正整数次幂，用平方-乘实现。NumPy 的 `**` 走逐元素 pow()，比乘法慢一个数量级。"""
    y = None
    e = int(n)
    while e > 0:
        if e & 1:
            y = x if y is None else y * x
        e >>= 1
        if e:
            x = x * x
    return y


class SoftZCanvas:
    """纯 NumPy 逐像素深度缓冲 + 平滑粘土融合 + 物理启发式光照的 3D 雕刻画布。

    把单个生物或景物(青蛙/果蝇/苔岩/灌木)的所有解析椭球与锥形胶囊在局部空间
    精确求交、做可调弧度的平滑融合(blend)，再逐像素计算半球环境光、柔和太阳
    漫反射、次表面散射(SSS)、双叶高光与菲涅尔轮廓光。彻底告别低模多边形棱角。
    """

    def __init__(self, cam, origin_w, axis_x, axis_y, axis_z, scale=1.0,
                 bound_r=50.0, max_res=190, ss_small=1.5):
        self.cam = cam
        self.origin_w = V3(origin_w)
        self.ax = V3(axis_x)
        self.ay = V3(axis_y)
        self.az = V3(axis_z)
        self.scale = float(scale)
        self.active = False
        self.polys = []
        self.segs = []

        p = cam.project(self.origin_w)
        if p is None or cam.w <= 0:
            return
        sx, sy, depth = p
        self.center_depth = depth
        r_scr = cam.screen_radius(bound_r, depth)
        if r_scr < 1.2:
            return

        ss_cam = getattr(cam, "ss", 1.0)
        surf_w = int(cam.w * ss_cam)
        surf_h = int(cam.h * ss_cam)
        x0 = max(0, int(sx - r_scr))
        y0 = max(0, int(sy - r_scr))
        x1 = min(surf_w, int(sx + r_scr) + 1)
        y1 = min(surf_h, int(sy + r_scr) + 1)
        bw, bh = x1 - x0, y1 - y0
        if bw < 2 or bh < 2:
            return
        self.box = (x0, y0, bw, bh)

        dim = max(bw, bh)
        if dim <= 110:
            ratio = min(ss_small, max_res / max(1, dim))
        elif dim > max_res:
            ratio = max_res / dim
        else:
            ratio = 1.0
        rw = max(2, int(round(bw * ratio)))
        rh = max(2, int(round(bh * ratio)))
        self.rw, self.rh = rw, rh

        # 世界空间相机原点与射线方向转换到局部坐标系
        d_cam = cam.pos - self.origin_w
        inv_s = 1.0 / self.scale
        self.ro_l = V3(d_cam.dot(self.ax) * inv_s,
                       d_cam.dot(self.ay) * inv_s,
                       d_cam.dot(self.az) * inv_s)

        ix = (np.arange(rw, dtype=np.float32) + 0.5) * (bw / rw) + x0
        iy = (np.arange(rh, dtype=np.float32) + 0.5) * (bh / rh) + y0
        u = (ix - cam.cx) / cam.focal
        v = -(iy - cam.cy) / cam.focal

        fx, fy, fz = cam.fwd
        rx, ry, rz = cam.right
        ux, uy, uz = cam.up
        dx_w = fx + u[None, :] * rx + v[:, None] * ux
        dy_w = fy + u[None, :] * ry + v[:, None] * uy
        dz_w = fz + u[None, :] * rz + v[:, None] * uz
        inv_l = 1.0 / np.sqrt(dx_w * dx_w + dy_w * dy_w + dz_w * dz_w)
        dx_w *= inv_l
        dy_w *= inv_l
        dz_w *= inv_l

        # 射线方向三通道放在同一块内存里（rdx/rdy/rdz 是它的切片视图），
        # finish() 取视向量时一次 gather 即可
        self.rdir = np.empty((rh, rw, 3), np.float32)
        self.rdx, self.rdy, self.rdz = self.rdir[..., 0], self.rdir[..., 1], self.rdir[..., 2]
        np.copyto(self.rdx, dx_w * self.ax.x + dy_w * self.ax.y + dz_w * self.ax.z)
        np.copyto(self.rdy, dx_w * self.ay.x + dy_w * self.ay.y + dz_w * self.ay.z)
        np.copyto(self.rdz, dx_w * self.az.x + dy_w * self.az.y + dz_w * self.az.z)

        self.sun_l = (SUN_DIR.dot(self.ax), SUN_DIR.dot(self.ay), SUN_DIR.dot(self.az))
        self.up_l = (self.ax.z, self.ay.z, self.az.z)

        self.zbuf = np.full((rh, rw), 1e9, np.float32)
        # 交错 G-Buffer：每像素 [px py pz nx ny nz r g b spec ao] 连续存放。
        # px/py/pz/nx.../spec/ao 都是它的切片视图；finish() 对命中像素只做
        # 一次布尔 gather 就能取回全部通道，而不是十次。
        self.g = np.zeros((rh, rw, 11), np.float32)
        self.px, self.py, self.pz = self.g[..., 0], self.g[..., 1], self.g[..., 2]
        self.nx, self.ny, self.nz = self.g[..., 3], self.g[..., 4], self.g[..., 5]
        self.col = self.g[..., 6:9]
        self.spec, self.ao = self.g[..., 9], self.g[..., 10]
        self.ao[:] = 1.0
        self.mat = np.zeros((rh, rw), np.uint8)
        self.active = True

    def _to_world(self, p_l):
        return self.origin_w + (self.ax * p_l[0] + self.ay * p_l[1] + self.az * p_l[2]) * self.scale

    def _subrect(self, center_l, r_l):
        pw = self._to_world(center_l)
        p = self.cam.project(pw)
        if p is None:
            return None
        rs = self.cam.screen_radius(r_l * self.scale, p[2])
        if rs < 0.25:
            return None
        x0, y0, bw, bh = self.box
        sx0 = (p[0] - rs - x0) * (self.rw / bw) - 2.0
        sy0 = (p[1] - rs - y0) * (self.rh / bh) - 2.0
        sx1 = (p[0] + rs - x0) * (self.rw / bw) + 2.0
        sy1 = (p[1] + rs - y0) * (self.rh / bh) + 2.0
        ix0 = max(0, int(math.floor(sx0)))
        iy0 = max(0, int(math.floor(sy0)))
        ix1 = min(self.rw, int(math.ceil(sx1)))
        iy1 = min(self.rh, int(math.ceil(sy1)))
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        return (slice(iy0, iy1), slice(ix0, ix1))

    def _blend_hit(self, sl, hit, t_hit, p_hit, n_hit, col, spec, mat, blend, ao_crease):
        zb = self.zbuf[sl]
        if blend <= 0.0:
            m = hit & (t_hit < zb)
            if not m.any():
                return
            # np.copyto(..., where=) 一次遍历完成写入；等价的 arr[m] = src[m] 要先物化
            # 索引再 gather+scatter，在这类小切片上每次多出 ~1us，每帧上千次
            np.copyto(zb, t_hit, where=m)
            np.copyto(self.px[sl], p_hit[0], where=m)
            np.copyto(self.py[sl], p_hit[1], where=m)
            np.copyto(self.pz[sl], p_hit[2], where=m)
            np.copyto(self.nx[sl], n_hit[0], where=m)
            np.copyto(self.ny[sl], n_hit[1], where=m)
            np.copyto(self.nz[sl], n_hit[2], where=m)
            np.copyto(self.col[sl], np.array(col, np.float32), where=m[..., None])
            np.copyto(self.spec[sl], spec, where=m)
            self.mat[sl][m] = mat
            return

        m = hit & (t_hit < zb + blend)
        if not m.any():
            return
        empty = zb > 1e8
        h = np.where(empty, 1.0, np.clip(0.5 + 0.5 * (zb - t_hit) / blend, 0.0, 1.0)).astype(np.float32, copy=False)
        z_new = np.where(empty, t_hit, np.minimum(zb, t_hit) - blend * h * (1.0 - h) * 0.26)

        zb[m] = z_new[m]
        hm = h[m]
        om = 1.0 - hm
        self.px[sl][m] = self.px[sl][m] * om + p_hit[0][m] * hm
        self.py[sl][m] = self.py[sl][m] * om + p_hit[1][m] * hm
        self.pz[sl][m] = self.pz[sl][m] * om + p_hit[2][m] * hm
        self.nx[sl][m] = self.nx[sl][m] * om + n_hit[0][m] * hm
        self.ny[sl][m] = self.ny[sl][m] * om + n_hit[1][m] * hm
        self.nz[sl][m] = self.nz[sl][m] * om + n_hit[2][m] * hm
        c_arr = np.array(col, np.float32)
        self.col[sl][m] = self.col[sl][m] * om[:, None] + c_arr * hm[:, None]
        self.spec[sl][m] = self.spec[sl][m] * om + spec * hm
        take_mat = m & (h >= 0.5)
        self.mat[sl][take_mat] = mat
        if ao_crease > 0.0:
            not_empty = m & (~empty)
            if not_empty.any():
                hn = h[not_empty]
                self.ao[sl][not_empty] *= (1.0 - ao_crease * 4.0 * hn * (1.0 - hn))

    def add_ellipsoid(self, center, radii, rot_mat=None, col=(128, 128, 128),
                      spec=0.28, mat=0, blend=0.0, ao_crease=0.0):
        """添加局部空间解析椭球（可选旋转矩阵与平滑粘土融合）。"""
        if not self.active:
            return
        cx, cy, cz = center
        rx, ry, rz = radii
        sl = self._subrect((cx, cy, cz), max(rx, ry, rz) + blend)
        if sl is None:
            return

        rdx, rdy, rdz = self.rdx[sl], self.rdy[sl], self.rdz[sl]
        ox0 = self.ro_l.x - cx
        oy0 = self.ro_l.y - cy
        oz0 = self.ro_l.z - cz

        if rot_mat is None:
            ox, oy, oz = ox0 / rx, oy0 / ry, oz0 / rz
            dx, dy, dz = rdx / rx, rdy / ry, rdz / rz
        else:
            e0, e1, e2 = rot_mat
            ox = (ox0 * e0[0] + oy0 * e0[1] + oz0 * e0[2]) / rx
            oy = (ox0 * e1[0] + oy0 * e1[1] + oz0 * e1[2]) / ry
            oz = (ox0 * e2[0] + oy0 * e2[1] + oz0 * e2[2]) / rz
            dx = (rdx * e0[0] + rdy * e0[1] + rdz * e0[2]) / rx
            dy = (rdx * e1[0] + rdy * e1[1] + rdz * e1[2]) / ry
            dz = (rdx * e2[0] + rdy * e2[1] + rdz * e2[2]) / rz

        a = dx * dx + dy * dy + dz * dz
        b = ox * dx + oy * dy + oz * dz
        c = ox * ox + oy * oy + oz * oz - 1.0
        disc = b * b - a * c
        hit = disc > 0.0
        if not hit.any():
            return
        t_hit = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0.0))) / a, 1e9).astype(np.float32, copy=False)
        hit &= (t_hit > 0.0)
        if not hit.any():
            return

        px = (self.ro_l.x + rdx * t_hit).astype(np.float32, copy=False)
        py = (self.ro_l.y + rdy * t_hit).astype(np.float32, copy=False)
        pz = (self.ro_l.z + rdz * t_hit).astype(np.float32, copy=False)

        nx_e = (ox + dx * t_hit) / rx
        ny_e = (oy + dy * t_hit) / ry
        nz_e = (oz + dz * t_hit) / rz
        if rot_mat is None:
            nx, ny, nz = nx_e, ny_e, nz_e
        else:
            e0, e1, e2 = rot_mat
            nx = nx_e * e0[0] + ny_e * e1[0] + nz_e * e2[0]
            ny = nx_e * e0[1] + ny_e * e1[1] + nz_e * e2[1]
            nz = nx_e * e0[2] + ny_e * e1[2] + nz_e * e2[2]
        inv_n = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
        nx = (nx * inv_n).astype(np.float32, copy=False)
        ny = (ny * inv_n).astype(np.float32, copy=False)
        nz = (nz * inv_n).astype(np.float32, copy=False)

        self._blend_hit(sl, hit, t_hit, (px, py, pz), (nx, ny, nz),
                        col, spec, mat, blend, ao_crease)

    def add_capsule(self, p0, p1, r0, r1, col=(128, 128, 128),
                    spec=0.25, mat=0, blend=0.0, ao_crease=0.0):
        """添加局部空间解析圆锥胶囊(圆端盖 + 精确外公切圆锥面)，支持平顺融合。"""
        if not self.active:
            return
        ax, ay, az = p0
        bx, by, bz = p1
        bax, bay, baz = bx - ax, by - ay, bz - az
        l2 = bax * bax + bay * bay + baz * baz
        if l2 < 1e-6:
            r_m = max(r0, r1)
            self.add_ellipsoid(p0, (r_m, r_m, r_m), col=col, spec=spec, mat=mat,
                               blend=blend, ao_crease=ao_crease)
            return
        L = math.sqrt(l2)
        if abs(r0 - r1) >= L - 1e-3:
            if r0 >= r1:
                self.add_ellipsoid(p0, (r0, r0, r0), col=col, spec=spec, mat=mat,
                                   blend=blend, ao_crease=ao_crease)
            else:
                self.add_ellipsoid(p1, (r1, r1, r1), col=col, spec=spec, mat=mat,
                                   blend=blend, ao_crease=ao_crease)
            return

        mid = (0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * (az + bz))
        bound = 0.5 * L + max(r0, r1) + blend
        sl = self._subrect(mid, bound)
        if sl is None:
            return

        rdx, rdy, rdz = self.rdx[sl], self.rdy[sl], self.rdz[sl]
        oax, oay, oaz = self.ro_l.x - ax, self.ro_l.y - ay, self.ro_l.z - az
        obx, oby, obz = self.ro_l.x - bx, self.ro_l.y - by, self.ro_l.z - bz

        # 端盖球 A
        bA = oax * rdx + oay * rdy + oaz * rdz
        cA = oax * oax + oay * oay + oaz * oaz - r0 * r0
        dA = bA * bA - cA
        hitA = dA > 0.0
        tA = np.where(hitA, -bA - np.sqrt(np.maximum(dA, 0.0)), 1e9).astype(np.float32, copy=False)
        hitA &= (tA > 0.0)

        # 端盖球 B
        bB = obx * rdx + oby * rdy + obz * rdz
        cB = obx * obx + oby * oby + obz * obz - r1 * r1
        dB = bB * bB - cB
        hitB = dB > 0.0
        tB = np.where(hitB, -bB - np.sqrt(np.maximum(dB, 0.0)), 1e9).astype(np.float32, copy=False)
        hitB &= (tB > 0.0)

        # 切圆锥体 / 等半径圆柱快速分支
        rr = r0 - r1
        if abs(rr) < 1e-3:
            ba_rd = bax * rdx + bay * rdy + baz * rdz
            ba_oa = bax * oax + bay * oay + baz * oaz
            oa_oa = oax * oax + oay * oay + oaz * oaz
            Aq = l2 - ba_rd * ba_rd
            Bq = l2 * bA - ba_oa * ba_rd
            Cq = l2 * oa_oa - ba_oa * ba_oa - r0 * r0 * l2
            Dq = Bq * Bq - Aq * Cq
            hitC = (Dq > 0.0) & (Aq > 1e-8)
            tC = np.where(hitC, (-Bq - np.sqrt(np.maximum(Dq, 0.0))) / np.where(hitC, Aq, 1.0), 1e9).astype(np.float32, copy=False)
            yC = ba_oa + tC * ba_rd
            hitC &= (tC > 0.0) & (yC >= 0.0) & (yC <= l2)
        else:
            a2 = l2 - rr * rr
            ba_rd = bax * rdx + bay * rdy + baz * rdz
            ba_oa = bax * oax + bay * oay + baz * oaz
            oa_oa = oax * oax + oay * oay + oaz * oaz
            r_term = r0 * l2 - ba_oa * rr
            ba_rd_rr = ba_rd * rr

            Aq = a2 * (l2 - ba_rd * ba_rd) - ba_rd_rr * ba_rd_rr
            Bq = a2 * (l2 * bA - ba_oa * ba_rd) + r_term * ba_rd_rr
            Cq = a2 * (l2 * oa_oa - ba_oa * ba_oa) - r_term * r_term
            Dq = Bq * Bq - Aq * Cq
            hitC = (Dq > 0.0) & (Aq > 1e-8)
            tC = np.where(hitC, (-Bq - np.sqrt(np.maximum(Dq, 0.0))) / np.where(hitC, Aq, 1.0), 1e9).astype(np.float32, copy=False)
            yC = ba_oa + tC * ba_rd
            hitC &= (tC > 0.0) & (yC >= r0 * rr) & (yC <= l2 + r1 * rr)

        t_hit = np.full_like(tA, 1e9)
        t_hit = np.where(hitA & (tA < t_hit), tA, t_hit)
        t_hit = np.where(hitB & (tB < t_hit), tB, t_hit)
        t_hit = np.where(hitC & (tC < t_hit), tC, t_hit)
        hit = t_hit < 1e8
        if not hit.any():
            return

        px = (self.ro_l.x + rdx * t_hit).astype(np.float32, copy=False)
        py = (self.ro_l.y + rdy * t_hit).astype(np.float32, copy=False)
        pz = (self.ro_l.z + rdz * t_hit).astype(np.float32, copy=False)

        winC = hitC & (t_hit == tC)
        winB = (~winC) & hitB & (t_hit == tB)

        # 默认 A 球法线
        nx = (px - ax) / max(r0, 1e-5)
        ny = (py - ay) / max(r0, 1e-5)
        nz = (pz - az) / max(r0, 1e-5)
        if winB.any():
            nx = np.where(winB, (px - bx) / max(r1, 1e-5), nx)
            ny = np.where(winB, (py - by) / max(r1, 1e-5), ny)
            nz = np.where(winB, (pz - bz) / max(r1, 1e-5), nz)
        if winC.any():
            qx, qy, qz = px - ax, py - ay, pz - az
            q_ba = qx * bax + qy * bay + qz * baz
            if abs(rr) < 1e-3:
                gnx = l2 * qx - q_ba * bax
                gny = l2 * qy - q_ba * bay
                gnz = l2 * qz - q_ba * baz
            else:
                c_fac = (r0 * l2 - q_ba * rr) * rr
                gnx = a2 * (l2 * qx - q_ba * bax) + c_fac * bax
                gny = a2 * (l2 * qy - q_ba * bay) + c_fac * bay
                gnz = a2 * (l2 * qz - q_ba * baz) + c_fac * baz
            nx = np.where(winC, gnx, nx)
            ny = np.where(winC, gny, ny)
            nz = np.where(winC, gnz, nz)

        inv_n = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
        nx = (nx * inv_n).astype(np.float32, copy=False)
        ny = (ny * inv_n).astype(np.float32, copy=False)
        nz = (nz * inv_n).astype(np.float32, copy=False)

        self._blend_hit(sl, hit, t_hit, (px, py, pz), (nx, ny, nz),
                        col, spec, mat, blend, ao_crease)

    def add_translucent_poly(self, pts_local, color, alpha, lines=None, z_bias=0.1):
        """登记半透明 3D 面片(翅膀/蹼膜)与纹理线，在着色后按像素做精确深度遮挡合成。"""
        if self.active and len(pts_local) >= 3:
            self.polys.append((pts_local, color, alpha, lines, z_bias))

    def add_segment(self, p0, p1, color, width=1, z_bias=0.3):
        """登记 3D 线段(刚毛/触角芒)，在着色后按深度缓冲遮挡绘制。"""
        if self.active:
            self.segs.append((p0, p1, color, width, z_bias))

    def finish(self, painter, layer=4, bias=0.0, shade_fn=None,
               sss=0.12, rim=0.14, shininess=28.0):
        """完成逐像素 PBR-Lite 着色、Z 遮挡合成半透明层并提交给 painter。"""
        if not self.active:
            return
        rw, rh = self.rw, self.rh
        rgba = np.zeros((rh, rw, 4), np.uint8)
        hit = self.zbuf < 1e8

        if hit.any():
            # 一次布尔 gather 取回全部命中像素的 (n, 11) G-Buffer 行，再按列切片
            g_hit = self.g[hit]
            p_hit = g_hit[:, 0:3]
            n_hit = g_hit[:, 3:6]
            col_hit = g_hit[:, 6:9]
            spec_hit = g_hit[:, 9]
            ao_hit = g_hit[:, 10]
            mat_hit = self.mat[hit]
            n_hit /= np.maximum(_norm3(n_hit), 1e-6)[:, None]

            if shade_fn is not None:
                shade_fn(p_hit, n_hit, mat_hit, col_hit, spec_hit, ao_hit)
                n_hit /= np.maximum(_norm3(n_hit), 1e-6)[:, None]

            sun = np.array(self.sun_l, np.float32)
            up = np.array(self.up_l, np.float32)
            vdir = -self.rdir[hit]

            hemi = np.clip(0.5 + 0.5 * (n_hit @ up), 0.0, 1.0)
            amb = (np.array(_GROUND_AMBIENT, np.float32) * (1.0 - hemi[:, None])
                   + np.array(_SKY_AMBIENT, np.float32) * hemi[:, None]) / 255.0

            ndotl_raw = n_hit @ sun
            ndotl = np.clip((ndotl_raw + 0.25) / 1.25, 0.0, 1.0)
            # 柔和次表面散射(皮肤/翅基微透暖光)
            wrap_d = np.clip(1.0 - np.abs(ndotl_raw - 0.1), 0.0, 1.0)
            wrap = wrap_d * wrap_d * sss
            sun_c = np.array(_SUN_COLOR, np.float32) / 255.0

            lit_rgb = col_hit * (amb * 0.42 + sun_c * (0.44 + 0.66 * ndotl)[:, None]) * ao_hit[:, None]
            lit_rgb += col_hit * np.array((1.05, 0.90, 0.62), np.float32) * wrap[:, None]

            # 双叶高光: 柔光绸缎层 + 湿润清漆层
            # （指数取整到最近整数：高光瓣宽差异 <0.5/255，却省掉逐元素 pow()）
            hvec = sun[None, :] + vdir
            hvec /= np.maximum(_norm3(hvec), 1e-6)[:, None]
            ndoth = np.clip(np.sum(n_hit * hvec, axis=1), 0.0, 1.0)
            sp_broad = _ipow(ndoth, round(max(4.0, shininess * 0.38))) * (spec_hit * 0.48)
            sp_sharp = _ipow(ndoth, round(shininess * 2.4)) * (spec_hit * 0.95)
            lit_rgb += np.array(_SUN_COLOR, np.float32) * (sp_broad + sp_sharp)[:, None]

            # 菲涅尔轮廓天光
            ndotv = np.clip(np.sum(n_hit * vdir, axis=1), 0.0, 1.0)
            fres = _ipow(1.0 - ndotv, 3) * rim
            lit_rgb += np.array(_SKY_AMBIENT, np.float32) * fres[:, None]

            rgba_hit = np.empty((p_hit.shape[0], 4), np.uint8)
            rgba_hit[:, :3] = np.clip(lit_rgb, 0, 255).astype(np.uint8)
            rgba_hit[:, 3] = 255
            rgba[hit] = rgba_hit

        x0, y0, bw, bh = self.box
        sx_scale = rw / bw
        sy_scale = rh / bh

        def _proj_local(pt):
            pw = self._to_world(pt)
            pr = self.cam.project(pw)
            if pr is None:
                return None
            return ((pr[0] - x0) * sx_scale, (pr[1] - y0) * sy_scale)

        # Z 遮挡合成半透明面片(按与相机距离从远到近)
        if self.polys:
            ordered = []
            for pts_l, col_p, al, lines_l, zb_p in self.polys:
                ctr = sum((V3(p) for p in pts_l), V3(0, 0, 0)) / len(pts_l)
                ordered.append(((ctr - self.ro_l).length_squared(), pts_l, col_p, al, lines_l, zb_p))
            ordered.sort(key=lambda item: -item[0])

            psurf = pygame.Surface((rw, rh), pygame.SRCALPHA)
            for _, pts_l, col_p, al, lines_l, zb_p in ordered:
                xy = [_proj_local(p) for p in pts_l]
                if any(q is None for q in xy):
                    continue
                psurf.fill((0, 0, 0, 0))
                pygame.draw.polygon(psurf, (*col_p, 255), xy)
                if len(xy) > 2:
                    pygame.draw.aalines(psurf, (*col_p, 255), True, xy)
                if lines_l:
                    for a_l, b_l, lcol, lw in lines_l:
                        pa = _proj_local(a_l)
                        pb = _proj_local(b_l)
                        if pa is not None and pb is not None:
                            if lw <= 1:
                                pygame.draw.aaline(psurf, (*lcol, 255), pa, pb)
                            else:
                                pygame.draw.line(psurf, (*lcol, 255), pa, pb, lw)

                # 一次 tobytes 同时取回 alpha 与 RGB（surfarray 要各拷一遍，是 finish 的大头）
                arr = np.frombuffer(pygame.image.tobytes(psurf, "RGBA"), np.uint8).reshape(rh, rw, 4)
                arr_a = arr[..., 3]
                pmask = arr_a > 12
                if not pmask.any():
                    continue
                arr_rgb = arr[..., :3]

                # 计算面片平面与每条像素射线的交点深度 t_poly
                p0 = V3(pts_l[0])
                p1 = V3(pts_l[1])
                p2 = V3(pts_l[2])
                np_l = (p1 - p0).cross(p2 - p0)
                if np_l.length_squared() > 1e-8:
                    np_l.normalize_ip()
                    num = (p0 - self.ro_l).dot(np_l)
                    denom = (self.rdx[pmask] * np_l.x + self.rdy[pmask] * np_l.y
                             + self.rdz[pmask] * np_l.z)
                    t_verts = [(V3(q) - self.ro_l).length() for q in pts_l]
                    t_lo, t_hi = min(t_verts) - 0.8, max(t_verts) + 0.8
                    denom_safe = np.where(np.abs(denom) > 1e-3, denom,
                                          np.where(denom >= 0, 1e-3, -1e-3))
                    t_poly = np.clip(num / denom_safe, t_lo, t_hi)
                else:
                    t_poly = np.full(int(pmask.sum()), (p0 - self.ro_l).length(), np.float32)

                vis = t_poly - zb_p < self.zbuf[pmask]
                if not vis.any():
                    continue
                ys, xs = np.nonzero(pmask)
                ys, xs = ys[vis], xs[vis]
                src_rgb = arr_rgb[ys, xs].astype(np.float32, copy=False)
                src_a = (arr_a[ys, xs].astype(np.float32, copy=False) / 255.0) * (al / 255.0)
                dst = rgba[ys, xs].astype(np.float32, copy=False)
                dst_a = dst[:, 3] / 255.0
                out_a = src_a + dst_a * (1.0 - src_a)
                safe_a = np.maximum(out_a, 1e-5)
                out_rgb = (src_rgb * src_a[:, None] + dst[:, :3] * (dst_a * (1.0 - src_a))[:, None]) / safe_a[:, None]
                rgba[ys, xs, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
                rgba[ys, xs, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

        # Z 遮挡绘制 3D 刚毛/触角线段（纯 NumPy 矢量采样，零 Surface 分配）
        if self.segs:
            for p0_l, p1_l, scol, _sw, zb_s in self.segs:
                a2 = _proj_local(p0_l)
                b2 = _proj_local(p1_l)
                if a2 is None or b2 is None:
                    continue
                n_pts = max(2, int(math.hypot(b2[0] - a2[0], b2[1] - a2[1]) * 1.4) + 2)
                u_s = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
                xs = np.round(a2[0] + (b2[0] - a2[0]) * u_s).astype(np.int32)
                ys = np.round(a2[1] + (b2[1] - a2[1]) * u_s).astype(np.int32)
                inb = (xs >= 0) & (xs < rw) & (ys >= 0) & (ys < rh)
                if not inb.any():
                    continue
                xs, ys, u_s = xs[inb], ys[inb], u_s[inb]
                d0 = (V3(p0_l) - self.ro_l).length()
                d1 = (V3(p1_l) - self.ro_l).length()
                t_seg = d0 + (d1 - d0) * u_s
                vis = t_seg - zb_s < self.zbuf[ys, xs]
                if vis.any():
                    rgba[ys[vis], xs[vis], :3] = scol
                    rgba[ys[vis], xs[vis], 3] = 255

        img = pygame.image.frombuffer(rgba.tobytes(), (rw, rh), "RGBA")
        if (rw, rh) != (bw, bh):
            img = pygame.transform.smoothscale(img, (bw, bh))
        # frombuffer 得到的是 RGBA 字节序表面，与显示格式不一致时贴回屏幕会退化为
        # 逐像素慢速混合（实测慢 6~15 倍）；转成显示格式后走 SIMD 路径
        if pygame.display.get_init():
            try:
                img = img.convert_alpha()
            except pygame.error:          # 没有可用窗口格式时（极少数无头场景）保持原样
                pass
        painter.add(self.center_depth - bias,
                    lambda s, img=img, x0=x0, y0=y0: s.blit(img, (x0, y0)),
                    layer)
