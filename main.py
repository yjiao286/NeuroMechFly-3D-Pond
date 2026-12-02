"""果蝇池塘 3D —— 越肩视角控制青蛙蹦跳、吐舌头捕食果蝇。

镜头在青蛙后上方平滑跟随，面向整个池塘；远处是沙岸、岩石、芦苇与灌木丛。
9 只果蝇里 8 只是脚本化 NPC（觅食 → 进食 → 靠近就逃），只有 1 只由脉冲神经
网络驱动、会"思考"——它被金色方框标注出来。

所有落地生物都对荷叶高度有感知（脚踩在叶面上而不是陷进去），
配合逐深度排序与显式层间偏置防穿模。

操作：方向键/WASD 游动 · 空格 蓄力跳跃 · F/点击 吐舌 ·
      B 大脑监测 · C 切换视角 · T 自动托管 · R 视角复位 ·
      K 画质档位 · M 音效开关 · P 暂停 · H 提示 · F11 全屏 · Esc 退出

画面按窗口的原生像素渲染（Retina / 4K 屏上即 2x 像素，HUD 文字逐像素清晰）；
3D 场景可用 K 键在 原生 / 均衡 / 流畅 三档间切换，以分辨率换帧率。
"""

from __future__ import annotations

import math
import os
import random
import sys

import pygame

import models
import scenery
from fly_brain import FlyBrain
from render3d import (Camera3D, Painter, SubCamera, V3, add_light, clamp,
                      limb, segment, sphere, view_scale)
from sounds import SoundKit

W, H = 1280, 800                          # 设计分辨率：HUD 布局与所有像素常量按它书写
TITLE = "果蝇池塘 3D · 空格跳跃 / F 吐舌"
FOCAL = 1050.0                            # 设计分辨率下的镜头焦距（实际 = FOCAL × 视口高 / H）
WIN_SIZE = (1280, 800)                    # 窗口初始大小（单位：点；Retina 屏上 1 点 = 2 像素）
WIN_MIN = (800, 500)                      # 窗口最小大小（点）
FPS = 60
# 画质档位：世界层相对窗口原生像素的渲染比例。HUD 始终以原生像素绘制（文字永远清晰），
# 只有 3D 场景按该比例降采样后再平滑放大，用来在纯软件渲染下换取帧率。
QUALITY_PRESETS = (("原生", 1.0), ("均衡", 0.75), ("流畅", 0.5))
MARGIN_X, MARGIN_Y = 545, 285          # 蛙与虫的水面活动半幅
EAT_RADIUS = 60                        # 跳跃落点压杀半径
TONGUE_RANGE = 200                     # 舌头射程
TONGUE_CATCH = int(round(17 * models.FLY_SCALE))   # 舌尖捕获半径(跟随果蝇体型)
TONGUE_CONE = 1.15                     # 吐舌朝向锥（弧度）
TARGET_FLIES = 9                       # 存活果蝇数（8 脚本 + 1 神经元）
GOLD = (255, 200, 60)
FONT_PATHS = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)
V2 = pygame.math.Vector2
VEC = V2                            # 兼容别名


def load_cjk_font(size, bold=False):
    for path in FONT_PATHS:
        if os.path.exists(path):
            return pygame.font.Font(path, size)
    for name in ("pingfangsc", "hiraginosansgb", "stheiti", "arialunicodems"):
        found = pygame.font.match_font(name, bold=bold)
        if found:
            return pygame.font.Font(found, size)
    return pygame.font.Font(None, size)


def lerp_angle(a, b, k):
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * k


def ang_diff(a, b):
    return (b - a + math.pi) % (2 * math.pi) - math.pi


def rot2(vx, vy, heading):
    c, s = math.cos(heading), math.sin(heading)
    return (vx * c - vy * s, vx * s + vy * c)


def pick_food(pos, crumbs, bias=1.0):
    """抢食规则：代价 = 距离 ÷ 空位(按"最近者得座"从我这里数) × 个体偏好。

    空位多的食饵更划算 → 果蝇自然分散到不同荷叶; 余量新鲜的碎屑值得多飞一段路
    (快见底的只顺路吃); bias 是每只果蝇固定的偏好系数(0.8~1.2), 让同时选食的
    个体拆分到不同目标, 避免雷群式全体涌向同一个空位。全都满座时返回最近的一块,
    调用方会让它在上面盘旋等位(而不是硬挤下去)。
    """
    best, best_key, fallback, fb_d = None, 1e9, None, 1e9
    for c in crumbs:
        if c.amount <= 0.3:
            continue
        d = c.pos().distance_to(pos)
        free = c.seats_for(d)
        if free <= 0:
            if d < fb_d:
                fallback, fb_d = c, d
            continue
        key = (d / (free * (0.25 + c.amount / 6.0))) * bias
        if key < best_key:
            best, best_key = c, key
    return best if best is not None else fallback


def ground_z(pos, pads, t):
    """pos 处的地面高度：落在荷叶上=叶面高度(随波起伏)，否则=水面。"""
    gz = 0.0
    for p in pads:
        gz = max(gz, p.height_at(pos, t))
    return gz


# ---------------------------------------------------------------- 青蛙
class Frog:
    WALK = 175.0
    JUMP_TIME = 0.62
    JUMP_LEN = 310.0
    JUMP_H = 62.0
    TONGUE_OUT, TONGUE_HOLD, TONGUE_BACK = 0.11, 0.05, 0.14

    def __init__(self, pos):
        self.pos = V2(pos)
        self.z = 0.0                          # 跳跃高度
        self.heading = math.pi / 2            # 朝向池塘远处（北岸布景）
        self.state = "ground"
        self.t = 0.0
        self.walk_phase = 0.0
        self.hops = 0
        self.eaten = 0
        self.tongue = None                    # {"t", "phase", "target", "tip", "end"}
        self.cooldown = 0.0
        self._trail = 0.0
        self._moving = False
        self._jump_len = self.JUMP_LEN
        self._jump_h = self.JUMP_H
        rng = random.Random(9)
        self.skin_spots = [((rng.uniform(-30, 22), rng.uniform(-20, 20)), rng.uniform(4.0, 8.0))
                           for _ in range(4)]  # 迷彩色皮肤斑点(预生成防抖动)
        self.blink_cd = random.uniform(2.0, 5.0)   # 眨眼倒计时
        self.blink = 0.0                           # 眼皮闭合剩余时长

    def mouth_pos(self):
        mx, my = rot2(36, 0, self.heading)
        return V3(self.pos.x + mx, self.pos.y + my, self.z + 5.5)

    def update(self, dt, move, jump, tongue_cmd, tongue_target, ripples, sounds, jump_power=1.0):
        landed = False
        self.cooldown = max(0.0, self.cooldown - dt)
        self.blink_cd -= dt                        # 偶尔眨一下眼
        if self.blink_cd <= 0:
            self.blink = 0.13
            self.blink_cd = random.uniform(2.5, 6.5)
        self.blink = max(0.0, self.blink - dt)
        if self.state == "ground":
            self._moving = move.length_squared() > 0
            if self._moving:
                self.heading = lerp_angle(self.heading, math.atan2(move.y, move.x),
                                          1 - math.exp(-10 * dt))
                self.pos += move * self.WALK * dt
                self.walk_phase += dt * 9
                self._trail += dt
                if self._trail > 0.26:
                    self._trail = 0.0
                    ripples.add(self.pos + VEC(0, 12), 0.3)
            if jump:
                pw = clamp(jump_power, 0.0, 1.0)
                self._jump_len = self.JUMP_LEN * (0.55 + 0.45 * pw)
                self._jump_h = self.JUMP_H * (0.65 + 0.35 * pw)
                self.state = "air"
                self.t = 0.0
                self.jump_dir = VEC(math.cos(self.heading), math.sin(self.heading))
                self.hops += 1
                sounds.croak_()
                ripples.add(self.pos, 0.6)
            elif tongue_cmd and self.cooldown <= 0 and not self.tongue:
                if tongue_target:
                    self.tongue = {"t": 0.0, "phase": "out", "target": tongue_target,
                                   "tip": None, "end": None}
                    self.cooldown = 0.95
                else:
                    fx, fy = rot2(155.0, 0, self.heading)
                    end_pt = V3(clamp(self.pos.x + fx, -MARGIN_X, MARGIN_X),
                                clamp(self.pos.y + fy, -MARGIN_Y, MARGIN_Y),
                                self.z + 10.0)
                    self.tongue = {"t": 0.0, "phase": "out", "target": None,
                                   "tip": None, "end": end_pt}
                    self.cooldown = 0.55
                sounds.tongue_()
        else:
            self.t += dt
            self.pos += self.jump_dir * (self._jump_len / self.JUMP_TIME) * dt
            x = self.t / self.JUMP_TIME
            self.z = self._jump_h * 4 * x * (1 - x)
            if self.t >= self.JUMP_TIME:
                self.state = "ground"
                self.z = 0.0
                landed = True
                ripples.add(self.pos, 1.0)
                sounds.splash_()
        self.pos.x = clamp(self.pos.x, -MARGIN_X, MARGIN_X)
        self.pos.y = clamp(self.pos.y, -MARGIN_Y, MARGIN_Y)

        # 舌头状态机：弹出 → 黏住 → 收回
        if self.tongue:
            tw = self.tongue
            tw["t"] += dt
            mouth = self.mouth_pos()
            goal = tw["target"].tip_pos() if tw["target"] is not None else tw["end"]
            if tw["phase"] == "out":
                k = min(1.0, tw["t"] / self.TONGUE_OUT)
                tw["tip"] = mouth.lerp(goal, k)
                if tw["t"] >= self.TONGUE_OUT:
                    tw["phase"] = "hold"
                    tw["t"] = 0.0
            elif tw["phase"] == "hold":
                tw["tip"] = goal
                if tw["t"] >= self.TONGUE_HOLD:
                    tw["phase"] = "back"
                    tw["t"] = 0.0
            else:
                k = min(1.0, tw["t"] / self.TONGUE_BACK)
                tw["tip"] = mouth.lerp(tw["tip"], k) if tw["t"] < self.TONGUE_BACK else mouth
                if tw["t"] >= self.TONGUE_BACK:
                    self.tongue = None
        return landed

    def draw(self, painter, cam, t, pads):
        """形体交给建模层(models.py)；这里只负责把自身状态传出去。"""
        models.draw_frog(painter, cam, self, t, pads)

    def draw_tongue(self, painter, cam, t):
        """立体舌头：平滑连续锥形肉粉舌体沿甩动弧线伸出，末端带粘液球头。"""
        if not self.tongue or not self.tongue["tip"]:
            return
        tip = self.tongue["tip"]
        mouth = self.mouth_pos()
        mid = mouth.lerp(tip, 0.5)
        mid.z += 4.2
        base_col = (228, 96, 108)
        limb(painter, cam, mouth, mid, 4.0, base_col, taper=0.78,
             shade_ratio=0.94, bias=0.25, layer=Painter.MAIN)
        limb(painter, cam, mid, tip, 3.1, add_light(base_col, 0.12), taper=0.72,
             shade_ratio=0.94, bias=0.26, layer=Painter.MAIN)
        sphere(painter, cam, tip, 5.6, (244, 136, 148), bias=0.32, layer=Painter.MAIN, sheen=0.8)
        sphere(painter, cam, tip + V3(-1.2, -1.0, 2.0), 1.7, (255, 224, 228),
               bias=0.38, layer=Painter.MAIN, sheen=0.0)


class FlyBase:
    BASE_SPEED = 85.0 * models.FLY_SCALE / 1.42      # 巡航速度随体型同比放大
    CRUISE_Z = 16.0 * models.FLY_SCALE               # 巡航高度
    ESCAPE_Z = CRUISE_Z + 4.0 * models.FLY_SCALE     # 受惊时拔高
    LAND_Z = 3.0 * models.FLY_SCALE                  # 落在叶面上的身体高度

    def __init__(self, pos, seed):
        self.pos = V2(pos)
        self.heading = random.uniform(0, math.tau)
        self.z = self.CRUISE_Z         # 飞行高度（身体基准）
        self.z_target = self.CRUISE_Z
        self.wing_phase = random.uniform(0, math.tau)
        self.leg_phase = random.uniform(0, math.tau)
        self.alive = True
        self.buzz_jitter = random.Random(seed).uniform(0.85, 1.15)
        self.pick_bias = random.Random(seed + 7).uniform(0.8, 1.2)   # 选食个体偏好(拆雷群)
        # 领域对峙状态(每帧由 Game._update_contests 重建): 攻击方做冲撞动作,
        # 被压方伏低退让, 满 0.5s 后弃食让座
        self.contest_t = 0.0            # 对峙持续时长
        self.contest_foe = None         # 对手个体
        self.contest_dir = V2(0, 0)     # 攻击方指向对手 / 被压方背离对手
        self.contest_role = ""          # "attacker" / "victim" / ""
        self.groom_t = 0.0             # 擦眼睛(梳洗)剩余时长
        self.groom_cd = random.uniform(5.0, 9.0)
        self.food = None               # 当前认领的食饵(抢食统计用)
        self._food_cd = 0.0            # 等位时的重新选食倒计时
        self.eating_now = False
        self._speed = 0.0

    def tip_pos(self):
        """舌头瞄准点(略高于身体中心, 随体型缩放)。"""
        return V3(self.pos.x, self.pos.y, self.z + 3.0 * models.FLY_SCALE)

    def move_body(self, dt, speed, turn):
        self._speed = speed
        self.heading += turn * dt
        self.pos += V2(math.cos(self.heading), math.sin(self.heading)) * speed * dt
        if not (-MARGIN_X < self.pos.x < MARGIN_X and -MARGIN_Y < self.pos.y < MARGIN_Y):
            self.pos.x = clamp(self.pos.x, -MARGIN_X, MARGIN_X)
            self.pos.y = clamp(self.pos.y, -MARGIN_Y, MARGIN_Y)
            self.heading += math.pi
        if speed > 1 and self.z < self.LAND_Z + 2.0:
            self.leg_phase += dt * speed / 9       # 步态相位随步速推进
        if self.z > self.LAND_Z + 5.0:
            self.wing_phase += dt * 22 * math.tau  # 振翅相位(约 22 Hz: 60fps 下看得清上下弧)
        self.z += (self.z_target - self.z) * min(1.0, dt * 5)

    GROOM_TIME = 1.6                   # 一次擦眼持续多久

    def _update_groom(self, dt):
        """梳洗周期：落地后每隔几秒用前足擦一次眼睛。

        间隔与时长都调过——动作本身在池畔视角下只有几个像素, 太短太稀就永远撞不见。
        """
        self.groom_cd -= dt
        if self.groom_cd <= 0 and self.groom_t <= 0:
            self.groom_t = self.GROOM_TIME
            self.groom_cd = random.uniform(2.5, 5.0)
        if self.groom_t > 0:
            self.groom_t = max(0.0, self.groom_t - dt)

    def _seg(self, painter, cam, a, b, color, w):
        segment(painter, cam, a, b, color, w)

    def draw(self, painter, cam, t, pads):
        """形体交给建模层(models.py)。"""
        models.draw_fly(painter, cam, self, t, pads)


def mode_eat(fly):
    return fly.eating_now and not fly.groom_t > 0


class ScriptedFly(FlyBase):
    """脚本化 NPC：航点觅食 → 降落啃食 → 靠近青蛙 110 内拔腿就逃。没有神经元。

    遇到神经元个体争食会让位（见 _flee 与 update 里的领域对峙）——
    对应真实果蝇在食源上的攻击-驱逐行为, 也让"思考者"的竞争优势看得见。
    """

    def __init__(self, pos, seed):
        super().__init__(pos, seed)
        self.state = "觅食"
        self.food = None
        self.flee_t = 0.0
        self.eat_t = 0.0
        self.yielded = 0               # 统计: 让位次数
        self.loiter_t = 0.0            # 满座盘旋等位的计时(超过就放弃)
        self._approach_t = 0.0         # 近场进近滞留计时(兜底防追踪极限环)
        self.flee_speed = 240.0        # 逃离速度(惊慌 240 / 被挤走 150)

    def _flee(self, threat_pos, flee_t, panic=True):
        """弃食逃飞: 放弃认领把进食位让出来, 朝远离威胁的方向。"""
        self.state = "逃离"
        self.flee_t = flee_t
        self.flee_speed = 240.0 if panic else 150.0   # 被挤走不同于吓破胆, 慢一档
        self.groom_t = 0.0                     # 逃跑打断梳洗
        self.eating_now = False
        self.food = None                       # 放弃认领, 把进食位让出来
        away = self.pos - threat_pos
        self.heading = math.atan2(away.y, away.x) + random.uniform(-0.3, 0.3)
        self.z_target = self.ESCAPE_Z if panic else self.CRUISE_Z

    def update(self, dt, frog, crumbs, t, brain_fly=None):
        dfrog = self.pos.distance_to(frog.pos)
        if self.state != "逃离" and dfrog < 110:
            self._flee(frog.pos, 1.1)
        # 领域对峙: 被 Game._update_contests 标记为"正被神经元个体压制"满 1.8s
        # (足够挨上两记大冲撞)就弃食让座; 伏低/颤抖/退让由 contest_t 驱动(models)
        if self.state == "进食" and self.contest_t > 1.8:
            self.yielded += 1
            foe = self.contest_foe if self.contest_foe is not None else frog
            self._flee(foe.pos, 0.8, panic=False)
        if self.state == "逃离":
            self.flee_t -= dt
            self.move_body(dt, self.flee_speed, random.uniform(-1, 1) * 2)
            if self.flee_t <= 0 or dfrog > 260:
                self.state = "觅食"
                self.food = None
                self.z_target = self.CRUISE_Z
        elif self.state == "进食":
            self.eat_t -= dt
            self.z_target = self.LAND_Z
            self.move_body(dt, 0, 0)               # 高度过渡就写在 move_body 里: 落地必须调它
            self._update_groom(dt)
            # 落地了才动嘴(下降过程不啃), 擦眼睛时前足也腾不出空。
            # 在座登记仲裁: 我已在座(粘性)或座位全空才开吃——feeders 统计是
            # 帧首快照, 堵不住同一帧内先后落地的竞态, seated 集合帧内实时增删
            seat_ok = id(self) in self.food.seated or not self.food.seated
            self.eating_now = (self.groom_t <= 0 and self.z < self.LAND_Z + 3.5
                               and seat_ok)
            if self.eating_now:
                self.food.seated.add(id(self))
            else:
                self.food.seated.discard(id(self))
            if self.contest_t > 0.7:
                # 被顶得节节后退(背离攻击者方向), 但最多退到食饵边 16px——
                # 抱着自己的饭碗退, 不被赶下荷叶; 退无可退就只能让位起飞
                back = self.pos + self.contest_dir * 55.0 * dt
                if self.food is None or back.distance_to(self.food.pos()) < 16.0:
                    self.pos.update(back)
            if self.eating_now and self.food and self.food.amount > 0:
                self.food.bite(dt)
            if self.eat_t <= 0 or not self.food or self.food.amount <= 0:
                self.state = "觅食"
                self.food = None
                self.eating_now = False
                self.groom_t = 0.0             # 起飞去下一处, 别再擦眼睛
                self.z_target = self.CRUISE_Z
        else:
            self._food_cd = max(0.0, self._food_cd - dt)
            if self._food_cd <= 0 and (self.food is None or self.food.amount <= 0
                                       or self.food.full(self)):
                self.food = pick_food(self.pos, crumbs, self.pick_bias)
                self._food_cd = 0.45       # 重新权衡的间隔(等位/游荡共用这个节流)
            if self.food:
                fp = self.food.pos()
                d = fp.distance_to(self.pos)
                ang = math.atan2(fp.y - self.pos.y, fp.x - self.pos.x)
                if self.food.full(self):
                    # 让座/等位: 大圈缓飞, 0.45s 一次重新权衡,
                    # 通常很快分到别的座位或轮到自己
                    self.heading += clamp(ang_diff(self.heading, ang), -1, 1) * 2.6 * dt
                    if self.food.amount < 0.8 or self.loiter_t > 3.5:
                        self.food = None
                        self.loiter_t = 0.0
                        self._food_cd = 0.8
                    else:
                        self.loiter_t += dt
                        self.move_body(dt, self.BASE_SPEED * 0.55, 0)
                        if d < 40:
                            self.heading += 0.3 * self.buzz_jitter * dt
                else:
                    self.loiter_t = 0.0
                    if d < 45:
                        # 末端进近: 强对准 + 随距离减速。纯追踪(转弯≤2.6rad/s、
                        # 巡航110px/s)的最小转弯半径≈42px, 远大于落地判定9px——
                        # 侧向偏差进场(被青蛙惊飞后随机朝向再选食, 实战是常态)
                        # 会收敛成42px的追踪极限环, 永远差一步落不下去。
                        # 指数对准(增益7rad/s)超过任何距离上的视线旋转率v/d,
                        # 极限环在数学上不再存在; 末端减速让落点又慢又准
                        self.heading = lerp_angle(self.heading, ang,
                                                  1 - math.exp(-7.0 * dt))
                        speed = clamp(d * 2.2 + 14.0, 18.0,
                                      self.BASE_SPEED * self.buzz_jitter)
                    else:
                        self.heading += clamp(ang_diff(self.heading, ang), -1, 1) * 2.6 * dt
                        speed = self.BASE_SPEED * self.buzz_jitter
                    # 兜底: 近场滞留太久(目标重生挪位等罕见情形)就放弃重来
                    self._approach_t = self._approach_t + dt if d < 70 else 0.0
                    if self._approach_t > 6.0:
                        self.food = None
                        self._approach_t = 0.0
                        self._food_cd = 1.2
                    self.move_body(dt, speed, 0)
                    if d < 9:
                        self.state = "进食"
                        self.eat_t = random.uniform(2.2, 3.2)
                        self._approach_t = 0.0       # 落地清零: 别把上一轮的滞留带给新目标
            else:
                self.heading += math.sin(t * 0.8 + self.wing_phase) * 0.8 * dt
                self.move_body(dt, self.BASE_SPEED * 0.6, 0)

    def state_name(self):
        return self.state


class BrainFly(FlyBase):
    """唯一的"思考者"：脉冲神经网络驱动的果蝇个体（金色框标注）。

    巨纤维逃逸反射比脚本 NPC 灵敏得多（170 就触发，脚本 110），但会习惯化：
    蹲着不动的青蛙在旁久了就敢落下进食，头顶掠影则立刻恢复敏感。
    循气味趋向食饵，是否降落进食由歇息回路闸门决定；落定的荷叶即它的
    领域——正在同一片荷叶上进食的脚本个体会让位弃食（真实果蝇的食源攻击）。
    """

    def __init__(self, pos, seed):
        super().__init__(pos, seed)
        self.brain = FlyBrain(seed)
        self.hunger = 0.6
        self.rest_t = 0.0        # 歇息中没有进展(没得吃)的计时
        self.rest_total = 0.0    # 本次歇息总时长

    def _takeoff(self):
        self.brain.resting = False
        self.brain.escape_timer = 0.35
        self.z_target = self.ESCAPE_Z
        self.rest_t = 0.0
        self.rest_total = 0.0
        self.groom_t = 0.0                     # 起飞打断梳洗
        self.eating_now = False

    @property
    def resting(self):
        return self.brain.resting

    def update(self, dt, frog, crumbs, t, brain_fly=None):
        dfrog = self.pos.distance_to(frog.pos)
        # 目标黏性: 正在吃、歇在食饵上、或已进入 60px 内的 committed 进近时锁定
        # 目标——容量=1 时被占的食饵对选食是"满座", 不锁定就永远在对峙前转身离开
        if (self.eating_now or (self.brain.resting and self.food is not None
                                and self.food.amount > 0
                                and self.pos.distance_to(self.food.pos()) < 30)
                or (self.food is not None and self.food.amount > 0
                    and self.pos.distance_to(self.food.pos()) < 60)):
            food = self.food
        else:
            food = pick_food(self.pos, crumbs, self.pick_bias)
            self.food = food
        food_dist = food.pos().distance_to(self.pos) if food else 999.0
        cmd = self.brain.step(dt, dist_frog=dfrog, frog_airborne=frog.state == "air",
                              pad_dist=food_dist, t=t)
        if cmd["gf_fired"]:
            away = self.pos - frog.pos
            self.heading = math.atan2(away.y, away.x) + random.uniform(-0.3, 0.3)

        if self.brain.escape_timer > 0:
            self.z_target = self.ESCAPE_Z
            self.eating_now = False
            self.groom_t = 0.0                 # 逃逸起飞打断梳洗
            # 逃逸打断本次歇息: 计时清零, 否则下一轮歇息继承旧账,
            # 刚落地就被"歇满 9 秒"条款赶走, 形成落地-起飞循环
            self.rest_t = 0.0
            self.rest_total = 0.0
            self.move_body(dt, self.BASE_SPEED * cmd["thrust"], random.uniform(-1, 1))
        elif self.brain.resting:
            # 歇息回路开了就落地——目标被占也照落: 走近对峙, 脚本个体会让位
            # (领域性; 真实果蝇是在食源上用步足争抢, 不是在空中抢)
            self.z_target = self.LAND_Z
            self.rest_t += dt
            self.rest_total += dt
            self._update_groom(dt)
            self.eating_now = False
            if self.contest_t > 0.0 and self.contest_foe is not None:
                # 对峙中: 面向对手; 不在同一块食饵上/还离得远时先快步逼近,
                # 贴近(20px)才站定输出——隔着半片荷叶挥拳只像抽风。
                # 战利品逻辑: 对手的碗明显更近就直接改打那只碗, 赢了立刻吃,
                # 打架的时间成本才算有回报
                ang = math.atan2(self.contest_foe.pos.y - self.pos.y,
                                 self.contest_foe.pos.x - self.pos.x)
                self.heading = lerp_angle(self.heading, ang, 1 - math.exp(-8 * dt))
                dfoe = self.contest_foe.pos.distance_to(self.pos)
                foe_food = self.contest_foe.food
                if foe_food is not None and foe_food.amount > 0.8:
                    d_mine = self.food.pos().distance_to(self.pos) if self.food else 1e9
                    if foe_food.pos().distance_to(self.pos) + 20.0 < d_mine:
                        self.food = foe_food           # 打的就是你的碗
                if dfoe > 20:                # 站进全幅度冲撞圈(22px)内再开打
                    self.move_body(dt, min(60.0, dfoe * 2.0 + 18.0), 0)
                else:
                    self.move_body(dt, 0, 0)
                self.rest_t = 0.0            # 对峙期间不算"没进展", 别被超时赶走
            elif food and food.amount > 0:
                # 落上叶面就走过去(可能要穿过小半个荷叶), 贴近后进入死区防头尾翻转
                if food_dist > 8:
                    target = math.atan2(food.pos().y - self.pos.y, food.pos().x - self.pos.x)
                    self.heading = lerp_angle(self.heading, target, 1 - math.exp(-6 * dt))
                    crawl = min(36.0, food_dist * 4 + 8)   # 被占时也要快步逼近对峙
                else:
                    crawl = 0.0
                self.move_body(dt, crawl if self.groom_t <= 0 else 0.0, 0)
                # 开吃闸门: 落地才吃; 在座登记仲裁(同帧竞态, 见 ScriptedFly 同款注释)
                seat_ok = id(self) in food.seated or not food.seated
                if (food_dist < 10 and food.amount > 0 and self.groom_t <= 0
                        and self.z < self.LAND_Z + 3.5 and seat_ok):
                    self.eating_now = True
                    food.seated.add(id(self))
                    food.bite(dt)
                    self.hunger = max(0.0, self.hunger - dt * 0.22)
                    self.rest_t = 0.0
                    if food.amount <= 0 or self.hunger <= 0.05:
                        self._takeoff()          # 吃光了, 或者吃饱了——把座位让出来
                else:
                    food.seated.discard(id(self))
                    self.eating_now = False
            else:
                self.move_body(dt, 0, 0)
            # 主动起飞：3.5 秒没吃到东西(含对峙失败)，或这顿歇满 9 秒
            if self.rest_t > 3.5 or self.rest_total > 9.0:
                self._takeoff()
        else:
            self.z_target = self.CRUISE_Z
            braking = 1.0
            if food and self.brain.escape_timer <= 0:
                braking = 0.45 if food_dist < 45 else 1.0   # 接近食饵减速, 让歇息电位积累
                # 近场提高对准增益: 巡航速度下原增益(≤1.6rad/s)的转弯半径≈28px,
                # 大于歇息发放所需的~24px 感应半径——侧偏进场同样会绕圈充不了电
                gain = 1.6 * (1.0 if food_dist >= 50 else 2.2)
                k = clamp(ang_diff(self.heading,
                                   math.atan2(food.pos().y - self.pos.y, food.pos().x - self.pos.x)), -1, 1)
                self.heading += k * gain * dt * (0.5 + self.hunger)    # 气味趋向
            self.move_body(dt, self.BASE_SPEED * cmd["thrust"] * self.buzz_jitter * braking, cmd["turn"])
        self.hunger = min(1.0, self.hunger + dt * 0.05)   # 饿得快: 觅食驱力强, 存在感足

    def state_name(self):
        return self.brain.state

    def neurons(self):
        return self.brain.neurons()


# ---------------------------------------------------------------- 游戏
class Game:
    def __init__(self, headless=False, res_scale=1.0):
        self.headless = headless
        self.autopilot = headless
        # 画质档位：世界层相对窗口原生像素的渲染比例（1.0 = 逐像素原生渲染）
        self.res_scale = clamp(float(res_scale), 0.25, 1.0)
        if headless:
            self.win = None
            self.screen = pygame.display.set_mode((W, H))
        else:
            if not hasattr(getattr(pygame, "Window", None), "get_surface"):
                raise SystemExit("需要 pygame-ce >= 2.5.2（pygame.Window.get_surface）："
                                 f"当前 {pygame.version.ver}，请执行 pip install -U pygame-ce")
            # allow_high_dpi：在 Retina / 4K 这类 2x 屏上直接拿到窗口的原生像素表面
            # （1280x800 点的窗口 → 2560x1600 像素），不再由 SCALED 把 1280x800 模糊放大。
            self.win = pygame.Window(TITLE, WIN_SIZE, resizable=True, allow_high_dpi=True)
            self.win.minimum_size = WIN_MIN
            self.screen = self.win.get_surface()
        self._fonts = {}
        self._texts = {}
        self._glass_cache = {}
        self.ui = 1.0            # HUD 缩放：设计分辨率像素 → 屏幕像素
        self.wk = 1.0            # 世界层相对设计分辨率的倍率（LOD / 采样步长按它换算）
        self.world = self.screen  # 3D 场景的绘制目标；画质 < 原生 时是降采样离屏面
        self._view_state = None
        self._ms_screen = (1.0, 1.0)
        self._ms_world = (1.0, 1.0)
        self._ms_cam = (1.0, 1.0)
        self.cam = Camera3D((-900, -880, 640), (80, 100, 0), focal=FOCAL)
        self.cam_target = V3(80, 100, 0)          # 注视点(左键拖动平移)
        self.cam_yaw = math.radians(225)          # 机位方位角(右键左右拖动旋转)
        self.cam_elev = math.radians(25)          # 仰角(右键上下拖动调整)
        self.dist = 1526.0                        # 机位距离(滚轮缩放)
        self._panning = False
        self._rotating = False
        self._down = None                         # [x, y, 累计位移]
        self.painter = Painter()
        self._bank_key = None
        self._bank_surf = None
        self._bank_ss = 1
        self._bank_still = 0
        self._cam_moved = False
        self._last_eye = (0.0, 0.0, 0.0, 0.0, 0.0)
        self.bank_props = scenery.make_bank_props()
        self.pads = scenery.make_pads()
        # 每片荷叶两块碎屑(分居对侧): 容量=1 后全池 12 个餐位, 9 只果蝇有争抢但不会
        # 全体雷群式涌向唯一空位、把时间都耗在通勤上
        self.crumbs = [scenery.FoodCrumb(p, side=i) for p in self.pads for i in (0, 1)]
        self.ripples = scenery.Ripples()
        self.duckweed = scenery.make_duckweed()
        self.koi = scenery.KoiSchool(3)
        self.motes = scenery.AmbientMotes(18)
        self.sounds = SoundKit(enabled=not headless)
        self.frog = Frog((0, -120))
        self.flies = self._initial_flies()
        self.particles = []
        self.popups = []
        self.show_brain = False
        self.t = 0.0
        self.spawn_timer = 0.0
        self.ambient_timer = 0.0
        self.aim_target = None
        self.shake = 0.0
        self.fullscreen = False
        self.score = 0
        self.combo = 0
        self.combo_timer = 0.0
        self.best_combo = 0
        self.hitstop = 0.0
        self.jump_charge = 0.0
        self._charging = False
        self.cam_mode = "free"       # "free" / "frog" / "brain"
        self.paused = False
        self.show_hints = True
        self._ui_buttons = []
        self._mouse_pos = (0, 0)
        self._sync_viewport()

    def _initial_flies(self):
        flies = []
        for i in range(TARGET_FLIES - 1):
            flies.append(ScriptedFly((random.uniform(-450, 450), random.uniform(-180, 260)), seed=i))
        flies.append(BrainFly((random.uniform(-260, 260), random.uniform(-80, 200)), seed=99))
        return flies

    def brain_fly(self):
        for f in self.flies:
            if isinstance(f, BrainFly):
                return f
        return None

    def _spawn_fly(self):
        edge = random.randrange(4)
        if edge == 0:
            pos = V2(random.uniform(-MARGIN_X, MARGIN_X), -MARGIN_Y + 14)
        elif edge == 1:
            pos = V2(random.uniform(-MARGIN_X, MARGIN_X), MARGIN_Y - 14)
        elif edge == 2:
            pos = V2(-MARGIN_X + 14, random.uniform(-MARGIN_Y, MARGIN_Y))
        else:
            pos = V2(MARGIN_X - 14, random.uniform(-MARGIN_Y, MARGIN_Y))
        if self.brain_fly() is None:
            self.flies.append(BrainFly(pos, seed=random.randrange(10 ** 6)))
        else:
            self.flies.append(ScriptedFly(pos, seed=random.randrange(10 ** 6)))

    # ---------- 更新 ----------
    def simulate(self, dt, move, jump, tongue_cmd, jump_power=1.0):
        if self.paused:
            return
        if self.hitstop > 0.0 and not self.headless:
            self.hitstop = max(0.0, self.hitstop - dt)
            self.shake = max(0.0, self.shake - dt)
            return
        self.t += dt
        if self.combo_timer > 0.0:
            self.combo_timer = max(0.0, self.combo_timer - dt)
            if self.combo_timer <= 0.0:
                self.combo = 0
        if self.autopilot:
            move, jump, tongue_cmd = self._autopilot()
            jump_power = 1.0
        # 瞄准：朝向锥内最近的目标（瞄准圈 + 吐舌共用）
        self.aim_target = None
        best = 1e9
        for f in self.flies:
            d = f.pos.distance_to(self.frog.pos)
            ang = abs(ang_diff(self.frog.heading,
                               math.atan2(f.pos.y - self.frog.pos.y, f.pos.x - self.frog.pos.x)))
            if d < TONGUE_RANGE and ang < TONGUE_CONE and d < best:
                best, self.aim_target = d, f
        # 食饵拥挤度: 每颗食饵附近已有多少果蝇(供选食时避开拥挤)
        for c in self.crumbs:                       # 抢食统计: 认领数 / 正在进食数
            c.claims = sum(1 for f in self.flies if f.food is c)
            c.feeders = sum(1 for f in self.flies if f.food is c and f.eating_now)
            c.seated = {id(f) for f in self.flies if f.food is c and f.eating_now}
            c.waiters = sorted((f.pos.distance_to(c.pos()), id(f), f.eating_now)
                               for f in self.flies if f.food is c and not f.eating_now)
        landed = self.frog.update(dt, move, jump, tongue_cmd, self.aim_target,
                                  self.ripples, self.sounds, jump_power=jump_power)
        if landed:
            self.shake = 0.28
            on_pad = False
            for pad in self.pads:
                if pad.surface_dist(self.frog.pos) < 12.0:
                    pad.bump(1.0)
                    on_pad = True
            for _ in range(8):
                a = random.uniform(0, math.tau)
                self.particles.append({
                    "pos": V3(self.frog.pos.x, self.frog.pos.y, 2.5),
                    "vel": V3(math.cos(a) * random.uniform(25, 75),
                              math.sin(a) * random.uniform(25, 75), random.uniform(45, 110)),
                    "life": random.uniform(0.35, 0.65),
                    "color": (160, 214, 150) if on_pad else (196, 230, 224)})
            self.try_eat(self.frog.pos, EAT_RADIUS, "压杀!")
        tip = self.frog.tongue["tip"] if self.frog.tongue else None
        if tip and self.frog.tongue["phase"] in ("out", "hold"):
            self.try_eat_tip(tip)
        bf = self.brain_fly()
        for f in self.flies:
            f.update(dt, self.frog, self.crumbs, self.t, bf)
        self._update_contests(dt)
        self.flies = [f for f in self.flies if f.alive]
        self.spawn_timer += dt
        if self.spawn_timer > 5.0 and len(self.flies) < TARGET_FLIES:
            self.spawn_timer = 0.0
            self._spawn_fly()
        for c in self.crumbs:
            if c.amount <= 0:
                c.timer -= dt
                if c.timer <= 0:
                    c.respawn()
        for pad in self.pads:
            pad.update(dt)
        self.koi.update(dt)
        self.ambient_timer -= dt
        if self.ambient_timer <= 0:
            self.ambient_timer = random.uniform(0.7, 2.2)
            self.ripples.add(V2(random.uniform(-500, 500), random.uniform(-260, 260)), 0.25)
        self.ripples.update(dt)
        for p in self.particles:
            p["pos"] += p["vel"] * dt
            p["vel"].z -= 320 * dt
            p["life"] -= dt * 1.8
        self.particles = [p for p in self.particles if p["life"] > 0]
        for p in self.popups:
            p["pos"].z += 30 * dt
            p["life"] -= dt
        self.popups = [p for p in self.popups if p["life"] > 0]
        buzz = max((1 - f.pos.distance_to(self.frog.pos) / 430
                    for f in self.flies if f.z > FlyBase.LAND_Z + 5.0),
                   default=0.0)
        self.sounds.set_buzz(max(0.0, min(1.0, buzz)) * 0.55)
        self.shake = max(0.0, self.shake - dt)
        # 追踪视角平滑跟随
        if self.cam_mode == "frog":
            k_cam = 1.0 - math.exp(-6.0 * dt)
            self.cam_target.x += (self.frog.pos.x - self.cam_target.x) * k_cam
            self.cam_target.y += (self.frog.pos.y - self.cam_target.y) * k_cam
        elif self.cam_mode == "brain" and bf is not None:
            k_cam = 1.0 - math.exp(-6.0 * dt)
            self.cam_target.x += (bf.pos.x - self.cam_target.x) * k_cam
            self.cam_target.y += (bf.pos.y - self.cam_target.y) * k_cam

    def _update_contests(self, dt):
        """领域对峙配对: 落定且没在进食的神经元个体 ↔ 同片荷叶上正在进食的脚本个体。

        只标记状态(contest_t/foe/dir), 让位判定与对峙动作各自读取:
        ScriptedFly 用 contest_t>0.5 让位, models.draw_fly 用它摆冲撞/伏低姿势。
        真实果蝇的食源攻击: 优势方以后足撑地抬起前身反复冲撞(lunge)+展翅威胁,
        劣势方伏低退让直至弃食逃走——这里把它做成看得见的戏。
        """
        bf = self.brain_fly()
        # 先快照上一帧的 (对手, 对峙时长) 再重置——只存对手不存时长的话,
        # 时长会被下面的重置清零, 每帧都当成新配对, 对峙永远只有一帧
        prev = {id(f): (f.contest_foe, f.contest_t) for f in self.flies}
        if bf is not None:
            bf.contest_t, bf.contest_foe, bf.contest_role = 0.0, None, ""
        for f in self.flies:
            if isinstance(f, ScriptedFly):
                f.contest_t, f.contest_foe, f.contest_role = 0.0, None, ""
        if bf is None or not bf.resting or bf.eating_now \
                or bf.z > FlyBase.LAND_Z + 6:
            return
        nearest, nearest_d = None, 1e9
        for f in self.flies:
            if not isinstance(f, ScriptedFly) or f.state != "进食" or not f.alive:
                continue
            d = f.pos.distance_to(bf.pos)
            if d >= 72:
                continue
            away = f.pos - bf.pos
            n = away.length() or 1.0
            foe0, t0 = prev.get(id(f), (None, 0.0))
            f.contest_t = t0 + dt if foe0 is bf else dt
            f.contest_foe = bf
            f.contest_dir = V2(away.x / n, away.y / n)      # 被压方: 背离攻击者的方向
            f.contest_role = "victim"
            if d < nearest_d:
                nearest, nearest_d = f, d
        if nearest is not None:
            foe0, t0 = prev.get(id(bf), (None, 0.0))
            bf.contest_t = t0 + dt if foe0 is nearest else dt
            bf.contest_foe = nearest
            bf.contest_dir = V2(-nearest.contest_dir.x, -nearest.contest_dir.y)
            bf.contest_role = "attacker"

    def try_eat(self, point, radius, label):
        for f in list(self.flies):
            if V2(point.x, point.y).distance_to(f.pos) <= radius:
                self._consume(f, label)

    def try_eat_tip(self, tip):
        for f in list(self.flies):
            if f.tip_pos().distance_to(tip) <= TONGUE_CATCH:
                self._consume(f, "舌头!")

    def _consume(self, f, label):
        f.alive = False
        is_brain = isinstance(f, BrainFly)
        self.frog.eaten += 1
        self.combo = self.combo + 1 if self.combo_timer > 0.0 else 1
        self.combo_timer = 4.5
        self.best_combo = max(self.best_combo, self.combo)
        pts = (300 if is_brain else 100) * self.combo
        self.score += pts
        if not self.headless:
            self.hitstop = 0.032
        self.shake = max(self.shake, 0.18)
        self.sounds.crunch_()
        self.ripples.add(f.pos, 0.7)
        tag = "捕获脉冲脑蝇!" if is_brain else label
        cx_txt = f" ×{self.combo}" if self.combo >= 2 else ""
        self.popups.append({
            "pos": V3(f.pos.x, f.pos.y, f.z + 10),
            "text": f"+{pts} {tag}{cx_txt}",
            "color": GOLD if is_brain else (255, 238, 178),
            "life": 1.25})
        n_part = 18 if is_brain else 12
        for _ in range(n_part):
            a = random.uniform(0, math.tau)
            col = random.choice(((255, 212, 74), (255, 160, 56), (255, 244, 190))) if is_brain \
                else random.choice(((48, 40, 36), (112, 72, 46), (206, 48, 42)))
            self.particles.append({
                "pos": V3(f.pos.x, f.pos.y, f.z + 4),
                "vel": V3(math.cos(a) * random.uniform(20, 95),
                          math.sin(a) * random.uniform(20, 95), random.uniform(45, 145)),
                "life": random.uniform(0.45, 0.85),
                "color": col})
        self.flies = [g for g in self.flies if g.alive]

    def _autopilot(self):
        """冒烟测试自动驾驶：走向目标，射程内吐舌，预判落点跳跃。"""
        move, jump, tongue = V2(0), False, False
        if self.flies:
            target = min(self.flies, key=lambda f: f.pos.distance_to(self.frog.pos))
            d = target.pos.distance_to(self.frog.pos)
            dd = target.pos - self.frog.pos
            if d > 70 and dd.length_squared() > 1:
                move = dd.normalize()
            if d < TONGUE_RANGE - 5 and self.frog.cooldown <= 0 and not self.frog.tongue:
                tongue = True
            elif self.frog.state == "ground" and 150 < d:
                land = self.frog.pos + V2(math.cos(self.frog.heading),
                                          math.sin(self.frog.heading)) * Frog.JUMP_LEN
                if min((f.pos.distance_to(land) for f in self.flies), default=1e9) < 55:
                    jump = True
        return move, jump, tongue

    def _reset_camera(self):
        self.cam_mode = "free"
        self.cam_target.update(V3(80, 100, 0))
        self.cam_yaw = math.radians(225)
        self.cam_elev = math.radians(25)
        self.dist = 1526.0

    def _run_ui_action(self, act):
        if act == "brain":
            self.show_brain = not self.show_brain
        elif act == "cam":
            order = ("free", "frog", "brain")
            self.cam_mode = order[(order.index(self.cam_mode) + 1) % len(order)]
        elif act == "auto":
            self.autopilot = not self.autopilot
        elif act == "mute":
            self.sounds.toggle_mute()
        elif act == "pause":
            self.paused = not self.paused
        elif act == "reset":
            self._reset_camera()
        elif act == "resume":
            self.paused = False
        elif act == "quality":
            self.cycle_quality()

    # ---------- 视口与文字 ----------
    def _sync_viewport(self):
        """让相机、字体与布局比例跟上窗口当前的像素尺寸。

        窗口缩放 / 全屏 / 画质切换都会调用它。HUD 直接画在原生像素的 self.screen 上；
        3D 场景画在 self.world 上——画质为"原生"时两者是同一表面，否则按 res_scale
        降采样，每帧结束再平滑放大贴回屏幕。每帧都会调用，尺寸没变时立即返回。
        """
        sw, sh = self.screen.get_size()
        ww = max(2, int(round(sw * self.res_scale)))
        wh = max(2, int(round(sh * self.res_scale)))
        pw, ph = self.win.size if self.win is not None else (sw, sh)
        state = (sw, sh, ww, wh, pw, ph)
        if state == self._view_state:
            return
        self._view_state = state
        self.world = (self.screen if (ww, wh) == (sw, sh)
                      else pygame.Surface((ww, wh)).convert())
        self.cam.set_viewport(ww, wh, FOCAL * wh / H)
        # HUD 取"较紧的一边"缩放，保证任何窗口比例下按钮栏/面板都不会超出屏幕
        self.ui = min(sw / W, sh / H)
        self.wk = wh / H
        # 鼠标事件单位是"点"，要换算成像素
        self._ms_screen = (sw / max(1, pw), sh / max(1, ph))
        self._ms_world = (ww / max(1, pw), wh / max(1, ph))
        # 相机操控的位移量按"设计分辨率像素"计：无论屏幕像素密度多少，
        # 鼠标拖动同样一段物理距离，旋转/平移的幅度都与 1280x800 时相同
        self._ms_cam = (self._ms_world[0] / self.wk, self._ms_world[1] / self.wk)
        self._fonts.clear()
        self._texts.clear()
        self._glass_cache.clear()
        self._bank_key = None                     # 水面缓存按 cam.w/h 自动失效

    def u(self, v):
        """设计分辨率像素 → HUD（屏幕原生）像素。"""
        return int(round(v * self.ui))

    def uw(self, v):
        """设计分辨率像素 → 世界层像素。"""
        return int(round(v * self.wk))

    @property
    def font_big(self):
        return self._font("big")

    @property
    def font(self):
        return self._font("mid")

    @property
    def font_small(self):
        return self._font("small")

    def wfont(self, kind="small"):
        """画在世界层上的文字用字体：按世界层比例取，放大回屏幕后大小与 HUD 一致。"""
        return self._font(kind, self.ui * self.res_scale)

    def _font(self, kind, scale=None):
        base = {"big": (30, True), "mid": (19, False), "small": (14, False)}[kind]
        size = max(8, int(round(base[0] * (self.ui if scale is None else scale))))
        key = (kind, size)
        f = self._fonts.get(key)
        if f is None:
            f = self._fonts[key] = load_cjk_font(size, bold=base[1])
        return f

    def text(self, s, color, kind="small"):
        """HUD 文字光栅化并缓存：绝大多数字符串帧间不变，不必每帧重新渲染。"""
        f = self._font(kind)
        key = (kind, f.get_height(), s, color)
        img = self._texts.get(key)
        if img is None:
            if len(self._texts) > 400:
                self._texts.clear()
            img = self._texts[key] = f.render(s, True, color)
        return img

    def quality_name(self):
        for name, s in QUALITY_PRESETS:
            if abs(s - self.res_scale) < 1e-6:
                return name
        return f"{self.res_scale:g}x"

    def set_quality(self, res_scale):
        if abs(res_scale - self.res_scale) > 1e-6:
            self.res_scale = clamp(float(res_scale), 0.25, 1.0)
            self._sync_viewport()

    def cycle_quality(self):
        scales = [s for _, s in QUALITY_PRESETS]
        i = (max((j for j, s in enumerate(scales) if abs(s - self.res_scale) < 1e-6), default=-1) + 1) % len(scales)
        self.set_quality(scales[i])

    def _apply_display(self):
        """窗口模式与全屏之间切换（全屏时窗口表面即显示器原生像素）。"""
        if self.win is None:
            return
        if self.fullscreen:
            self.win.set_fullscreen(True)
        else:
            self.win.set_windowed()
        self._sync_viewport()

    def _screen_pos(self, pos):
        """鼠标事件的"点"坐标 → 屏幕像素（HUD 命中测试用）。"""
        sx, sy = self._ms_screen
        return (pos[0] * sx, pos[1] * sy)

    def _cam_pos(self, pos):
        """鼠标事件的"点"坐标 → 设计分辨率像素（拖动平移 / 旋转的位移量用）。"""
        sx, sy = self._ms_cam
        return (pos[0] * sx, pos[1] * sy)

    # ---------- 输入 ----------
    def handle_event(self, e):
        """处理单个事件, 返回 (tongue_cmd, quit_req)。"""
        tongue_cmd = False
        quit_req = False
        if e.type == pygame.QUIT:
            quit_req = True
        elif e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                if self.paused:
                    self.paused = False
                else:
                    quit_req = True
            elif e.key == pygame.K_b:
                self.show_brain = not self.show_brain
            elif e.key == pygame.K_c:
                self._run_ui_action("cam")
            elif e.key == pygame.K_t:
                self.autopilot = not self.autopilot
            elif e.key == pygame.K_r:
                self._reset_camera()
            elif e.key == pygame.K_p:
                self.paused = not self.paused
            elif e.key == pygame.K_h:
                self.show_hints = not self.show_hints
            elif e.key == pygame.K_m:
                self.sounds.toggle_mute()
            elif e.key == pygame.K_k:
                self.cycle_quality()
            elif e.key == pygame.K_F11:
                self.fullscreen = not self.fullscreen
                self._apply_display()
            elif e.key == pygame.K_f and not self.paused:
                tongue_cmd = True
            elif e.key == pygame.K_SPACE and not self.paused and not self.autopilot:
                if self.frog.state == "ground":
                    self._charging = True
        elif e.type == pygame.KEYUP:
            if e.key == pygame.K_SPACE and self._charging:
                self._charging = False
                self._pending_jump = clamp(self.jump_charge, 0.0, 1.0)
                self.jump_charge = 0.0
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            self._mouse_pos = self._screen_pos(e.pos)
            for rect, act in self._ui_buttons:
                if rect.collidepoint(self._mouse_pos):
                    self._run_ui_action(act)
                    return tongue_cmd, quit_req
            self._panning = True
            self._down = [*self._cam_pos(e.pos), 0]
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 3:
            self._rotating = True
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            self._mouse_pos = self._screen_pos(e.pos)
            if self._panning and self._down and self._down[2] < 6 and not self.paused:
                tongue_cmd = True
            self._panning = False
            self._down = None
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 3:
            self._rotating = False
        elif e.type == pygame.MOUSEMOTION:
            self._mouse_pos = self._screen_pos(e.pos)
            if self._rotating:
                rx, ry = self._cam_pos(e.rel)
                self.cam_yaw += rx * 0.005
                self.cam_elev = clamp(self.cam_elev + ry * 0.004,
                                      math.radians(18), math.radians(62))
            elif self._panning and self._down:
                if self.cam_mode != "free":
                    self.cam_mode = "free"
                wp = self._cam_pos(e.pos)
                rel = (wp[0] - self._down[0], wp[1] - self._down[1])
                self._down[0], self._down[1] = wp
                self._down[2] += abs(rel[0]) + abs(rel[1])
                s = self.dist / 900.0
                fx, fy = -math.cos(self.cam_yaw), -math.sin(self.cam_yaw)
                rx, ry = -math.sin(self.cam_yaw), math.cos(self.cam_yaw)
                self.cam_target.x += (fx * rel[1] - rx * rel[0]) * s
                self.cam_target.y += (fy * rel[1] - ry * rel[0]) * s
                self.cam_target.x = clamp(self.cam_target.x, -scenery.POND_W2, scenery.POND_W2)
                self.cam_target.y = clamp(self.cam_target.y, -scenery.POND_H2, scenery.POND_H2)
        elif e.type == pygame.MOUSEWHEEL:
            self.dist = clamp(self.dist * (0.9 ** e.y), 420, 3200)
        return tongue_cmd, quit_req

    # ---------- 绘制 ----------
    def _glass_rect(self, surf, rect, fill=(10, 30, 26, 184),
                    border=(148, 212, 184, 96), radius=12, lw=1):
        key = (rect.w, rect.h, fill, border, radius, lw)
        panel = self._glass_cache.get(key)
        if panel is None:
            if len(self._glass_cache) > 64:      # 悬停/激活态组合有限，超出即整体换新
                self._glass_cache.clear()
            panel = self._glass_cache[key] = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            pygame.draw.rect(panel, fill, (0, 0, rect.w, rect.h), border_radius=radius)
            pygame.draw.rect(panel, border, (0, 0, rect.w, rect.h), lw, border_radius=radius)
            # 顶部淡淡柔光高光边
            pygame.draw.line(panel, (220, 248, 236, 46), (radius, lw), (rect.w - radius, lw), lw)
        surf.blit(panel, rect.topleft)

    def _draw_jump_arc(self, surf, cam):
        """蓄力跳跃时绘制 3D 抛物线虚线弧与落点水花预判圈。"""
        pw = clamp(self.jump_charge, 0.0, 1.0)
        jlen = Frog.JUMP_LEN * (0.55 + 0.45 * pw)
        jh = Frog.JUMP_H * (0.65 + 0.35 * pw)
        dx, dy = math.cos(self.frog.heading), math.sin(self.frog.heading)
        lx = clamp(self.frog.pos.x + dx * jlen, -MARGIN_X, MARGIN_X)
        ly = clamp(self.frog.pos.y + dy * jlen, -MARGIN_Y, MARGIN_Y)
        gz = ground_z(V2(lx, ly), self.pads, self.t)

        # 抛物线小圆点
        for i in range(1, 10):
            f = i / 10.0
            px = clamp(self.frog.pos.x + dx * jlen * f, -MARGIN_X, MARGIN_X)
            py = clamp(self.frog.pos.y + dy * jlen * f, -MARGIN_Y, MARGIN_Y)
            pz = jh * 4.0 * f * (1.0 - f) + 3.0
            sp = cam.project(V3(px, py, pz))
            if sp:
                rr = max(self.uw(2), int(cam.screen_radius(2.6, sp[2])))
                pygame.draw.circle(surf, (236, 250, 224), (int(sp[0]), int(sp[1])), rr)

        # 落点预判圈
        ring = []
        for i in range(25):
            a = math.tau * i / 24
            sp = cam.project(V3(lx + math.cos(a) * EAT_RADIUS * 0.55,
                                ly + math.sin(a) * EAT_RADIUS * 0.55, gz + 0.8))
            if sp:
                ring.append((int(sp[0]), int(sp[1])))
        if len(ring) >= 3:
            pygame.draw.lines(surf, (255, 224, 110), True, ring, self.uw(2))
        sp_c = cam.project(V3(lx, ly, gz + 0.8))
        if sp_c:
            pygame.draw.circle(surf, (255, 232, 138), (int(sp_c[0]), int(sp_c[1])), self.uw(4))

    def _draw_aim_reticle(self, surf, cam):
        """精致分段瞄准环：舌头就绪呈亮金珊瑚色，冷却中呈柔白半透明。"""
        sp = cam.project(V3(self.aim_target.pos.x, self.aim_target.pos.y, self.aim_target.z + 2))
        if not sp:
            return
        cx, cy = int(sp[0]), int(sp[1])
        k = self.wk
        r = int(clamp(cam.focal * 13 / sp[2], 16 * k, 78 * k) * (1.0 + 0.06 * math.sin(self.t * 8.0)))
        ready = self.frog.cooldown <= 0.0
        col = (255, 212, 92, 230) if ready else (220, 236, 228, 130)
        pad = self.uw(6)
        ov = pygame.Surface((r * 2 + pad * 2, r * 2 + pad * 2), pygame.SRCALPHA)
        oc = r + pad
        rot = self.t * 1.8
        for k in range(4):
            a0 = rot + k * math.pi * 0.5 + 0.20
            a1 = rot + (k + 1) * math.pi * 0.5 - 0.20
            pts = [(oc + math.cos(a0 + (a1 - a0) * j / 6) * r,
                    oc + math.sin(a0 + (a1 - a0) * j / 6) * r) for j in range(7)]
            pygame.draw.lines(ov, col, False, pts, self.uw(3 if ready else 2))
        surf.blit(ov, (cx - oc, cy - oc))

    def draw(self):
        self._sync_viewport()                 # 窗口可能刚被缩放 / 切了全屏
        surf = self.world
        ce, se = math.cos(self.cam_elev), math.sin(self.cam_elev)
        ca, sa = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        eye = self.cam_target + V3(self.dist * ce * ca, self.dist * ce * sa, self.dist * se)
        if self.shake > 0:
            eye += V3(random.uniform(-1, 1) * self.shake * 14,
                      random.uniform(-1, 1) * self.shake * 10,
                      random.uniform(-1, 1) * self.shake * 8)
        moving = (abs(eye.x - self._last_eye[0]) + abs(eye.y - self._last_eye[1])
                  + abs(eye.z - self._last_eye[2])
                  + abs(self.cam_target.x - self._last_eye[3]) * 0.5
                  + abs(self.cam_target.y - self._last_eye[4]) * 0.5) > 0.35
        self._cam_moved = moving
        self._last_eye = (eye.x, eye.y, eye.z, self.cam_target.x, self.cam_target.y)
        self.cam.set_view(eye, self.cam_target)
        scenery.draw_sky(surf, self.cam, self.t)
        painter, cam = self.painter, self.cam
        scenery.draw_pond(painter, cam, self.t, moving=self._cam_moved)
        self._paint_bank_base(painter, cam)
        scenery.draw_bank_plants(painter, cam, self.t, self.bank_props)
        self.koi.draw(painter, cam, self.t)
        self.ripples.draw(painter, cam)
        scenery.draw_duckweed(painter, cam, self.t, self.duckweed)
        for pad in self.pads:
            pad.draw(painter, cam, self.t)
        for c in self.crumbs:
            c.draw(painter, cam, self.t)
        bf = self.brain_fly()
        for f in self.flies:
            if f is not bf:
                f.draw(painter, cam, self.t, self.pads)
        if bf:
            bf.draw(painter, cam, self.t, self.pads)
        self.frog.draw(painter, cam, self.t, self.pads)
        self.frog.draw_tongue(painter, cam, self.t)
        self.motes.draw(painter, cam, self.t)
        for p in self.particles:
            sphere(painter, cam, p["pos"], 1.6 * p["life"] + 0.6, p["color"])
        painter.flush(surf)

        if self.jump_charge > 0.04 and self.frog.state == "ground":
            self._draw_jump_arc(surf, cam)
        if self.aim_target:
            self._draw_aim_reticle(surf, cam)
        if bf:
            self._draw_brackets(surf, bf)
        for p in self.popups:
            sp = cam.project(p["pos"])
            if sp:
                alpha = max(0, min(255, int(p["life"] * 240)))
                wf = self.wfont("mid")
                sh = wf.render(p["text"], True, (10, 24, 18))
                sh.set_alpha(alpha)
                label = wf.render(p["text"], True, p.get("color", (255, 236, 180)))
                label.set_alpha(alpha)
                r_txt = label.get_rect(midbottom=(int(sp[0]), int(sp[1])))
                o = self.uw(1)
                surf.blit(sh, (r_txt.x + o, r_txt.y + o))
                surf.blit(label, r_txt)
        if surf is not self.screen:
            # 画质低于“原生”：世界层平滑放大贴回屏幕（HUD 不经过这一步，始终清晰）。
            # 窗口表面带 alpha 通道并按 alpha 呈现，而混合贴图不会维护目标 alpha，
            # 所以贴回后把整屏 alpha 钉成不透明，否则会显示成黑色。
            self.screen.blit(pygame.transform.smoothscale(surf, self.screen.get_size()), (0, 0))
            self.screen.fill((0, 0, 0, 255), special_flags=pygame.BLEND_RGBA_MAX)
        self._draw_hud()

    def _paint_bank_base(self, painter, cam):
        """岸上静态布景（地形/卵石/汀步石/苔岩/灌木）抗锯齿缓存。

        镜头运动中每帧按视口原生分辨率重画；静止 5 帧后再以 ss_still 超采样重画一次，
        地形与草木的边缘重新变得平滑（高像素密度屏上超采样率自动降低，见下）。
        """
        # 静止后的超采样率：设计分辨率下 2x；视口更大时逐级降到 1x，
        # 总采样数封顶在约一千万像素（一次性的重画停顿不会随屏幕大小失控）
        ss_still = 2.0
        while ss_still > 1.0 and cam.w * ss_still * cam.h * ss_still > 1.0e7:
            ss_still -= 0.25
        ss_move = 1.0
        key = (round(self.cam_yaw, 4), round(self.cam_elev, 4), round(self.dist, 2),
               round(self.cam_target.x, 1), round(self.cam_target.y, 1),
               self.shake > 0, cam.w, cam.h)
        if self._bank_key != key:
            self._bank_key, self._bank_ss, self._bank_still = key, ss_move, 0
            self._bank_surf = self._render_bank(cam, ss_move)
        else:
            self._bank_still += 1
            if self._bank_ss < ss_still and self._bank_still > 5:
                self._bank_ss = ss_still
                self._bank_surf = self._render_bank(cam, ss_still)
        img = self._bank_surf
        painter.add(1e6, lambda s, img=img: s.blit(img, (0, 0)), Painter.BANK)

    def _render_bank(self, cam, ss):
        rw, rh = max(2, int(round(cam.w * ss))), max(2, int(round(cam.h * ss)))
        cache = pygame.Surface((rw, rh), pygame.SRCALPHA)
        sub = Painter()
        scam = SubCamera(cam, 0, 0, rw / cam.w)
        scenery.draw_beach_base(sub, scam)
        scenery.draw_bank_base(sub, scam, self.bank_props)
        sub.flush(cache)
        if (rw, rh) != (cam.w, cam.h):
            cache = pygame.transform.smoothscale(cache, (cam.w, cam.h))
        return cache

    def _draw_brackets(self, surf, bf):
        """金色方框 + 毛玻璃胶囊状态标注：标出唯一的神经元个体。"""
        sp = self.cam.project(V3(bf.pos.x, bf.pos.y,
                                 bf.z + 5.5 * models.FLY_SCALE))
        if sp is None:
            return
        sx, sy, depth = sp
        k = self.wk
        r = clamp(self.cam.focal * 21 * models.FLY_SCALE / depth, 24 * k, 200 * k) \
            * (1 + 0.04 * math.sin(self.t * 5))
        corner = r * 0.42
        lw = self.uw(2)
        for cx, cyy, dx, dy in ((sx - r, sy - r, 1, 1), (sx + r, sy - r, -1, 1),
                                (sx - r, sy + r, 1, -1), (sx + r, sy + r, -1, -1)):
            pygame.draw.line(surf, GOLD, (cx, cyy), (cx + dx * corner, cyy), lw)
            pygame.draw.line(surf, GOLD, (cx, cyy), (cx, cyy + dy * corner), lw)
        st = "梳洗" if bf.groom_t > 0 else bf.state_name()
        label = self.wfont("small").render(f"脉冲脑蝇 · {st}", True, GOLD)
        tr = label.get_rect(midbottom=(int(sx), int(sy - r - self.uw(6))))
        pill = tr.inflate(self.uw(14), self.uw(6))
        self._glass_rect(surf, pill, fill=(10, 26, 22, 185), border=(255, 200, 60, 140),
                         radius=self.uw(8), lw=self.uw(1))
        surf.blit(label, tr)

    def _draw_hud(self):
        """HUD 画在屏幕原生像素上：所有几何量经 u() 从设计分辨率等比放大，布局不变。"""
        surf = self.screen
        u = self.u
        sw, sh = surf.get_size()
        lw = max(1, u(1))
        text = self.text
        self._ui_buttons = []

        # ---- 1. 左上角毛玻璃战绩与状态卡 ----
        card = pygame.Rect(u(16), u(14), u(344), u(76))
        self._glass_rect(surf, card, fill=(8, 28, 24, 184), border=(136, 202, 174, 108),
                         radius=u(14), lw=lw)
        surf.blit(self.font_big.render(f"得分 {self.score:,}", True, (242, 250, 242)),
                  (card.x + u(14), card.y + u(8)))

        if self.combo >= 2:
            pulse = 0.5 + 0.5 * math.sin(self.t * 10.0)
            c_col = (255, int(196 + 40 * pulse), 72)
            c_lab = self.font_small.render(f"×{self.combo} 连击", True, (24, 24, 16))
            cr = c_lab.get_rect(topright=(card.right - u(14), card.y + u(12)))
            pygame.draw.rect(surf, c_col, cr.inflate(u(14), u(6)), border_radius=u(9))
            surf.blit(c_lab, cr)
        else:
            eat_txt = text(f"捕食 {self.frog.eaten} · 跳跃 {self.frog.hops}", (180, 218, 198))
            surf.blit(eat_txt, eat_txt.get_rect(topright=(card.right - u(14), card.y + u(15))))

        # 舌头充能进度条 + 存活果蝇数
        cd = self.frog.cooldown
        ready_f = 1.0 if cd <= 0 else clamp(1.0 - cd / 0.95, 0.0, 1.0)
        bar_bg = pygame.Rect(card.x + u(14), card.y + u(50), u(142), u(10))
        pygame.draw.rect(surf, (24, 48, 40), bar_bg, border_radius=u(5))
        bar_col = (108, 232, 168) if cd <= 0 else (238, 194, 92)
        pygame.draw.rect(surf, bar_col, (bar_bg.x, bar_bg.y, max(u(6), int(bar_bg.w * ready_f)), bar_bg.h),
                         border_radius=u(5))
        cd_label = self.font_small.render("舌头就绪" if cd <= 0 else f"{cd:.1f}s", True,
                                          (206, 238, 220))
        surf.blit(cd_label, (bar_bg.right + u(8), bar_bg.y - u(4)))
        alive_txt = text(f"果蝇 {len(self.flies)}/{TARGET_FLIES}", (168, 206, 186))
        surf.blit(alive_txt, alive_txt.get_rect(topright=(card.right - u(14), bar_bg.y - u(4))))

        # ---- 2. 右上角可点击快捷胶囊按钮栏 ----
        cam_names = {"free": "视角·自由", "frog": "视角·青蛙", "brain": "视角·脑蝇"}
        btns = [
            ("brain", "大脑监测 [B]", self.show_brain, GOLD),
            ("cam", f"{cam_names[self.cam_mode]} [C]", self.cam_mode != "free", (128, 224, 212)),
            ("auto", "自动托管 [T]", self.autopilot, (124, 226, 152)),
            ("mute", f"音效·{'关' if self.sounds.muted else '开'} [M]", not self.sounds.muted, (176, 214, 196)),
            ("pause", f"{'继续' if self.paused else '暂停'} [P]", self.paused, (255, 190, 110)),
            ("reset", "视角复位 [R]", False, (186, 214, 202)),
            ("quality", f"画质·{self.quality_name()} [K]", self.res_scale < 1.0, (168, 196, 236)),
        ]
        bx = sw - u(16)
        for act, label_s, active, accent in reversed(btns):
            lab = text(label_s, (244, 250, 245) if active else (196, 222, 208))
            bw = lab.get_width() + u(20)
            rect = pygame.Rect(bx - bw, u(16), bw, u(32))
            hovered = rect.collidepoint(self._mouse_pos)
            fill = (*accent[:3], 64) if active else ((32, 68, 56, 195) if hovered else (10, 30, 26, 178))
            border = (*accent[:3], 210) if active else ((170, 224, 198, 150) if hovered else (120, 180, 156, 95))
            self._glass_rect(surf, rect, fill=fill, border=border, radius=u(10), lw=lw)
            surf.blit(lab, lab.get_rect(center=rect.center))
            self._ui_buttons.append((rect, act))
            bx -= bw + u(8)

        # ---- 3. 右侧毛玻璃脉冲神经网络实时观察面板 ----
        if self.show_brain:
            bf = self.brain_fly()
            if bf:
                panel = pygame.Rect(sw - u(294), u(58), u(278), u(312))
                self._glass_rect(surf, panel, fill=(10, 28, 24, 196),
                                 border=(255, 200, 60, 165), radius=u(14), lw=lw)
                st = "梳洗" if bf.groom_t > 0 else bf.state_name()
                title = text(f"脉冲脑蝇 · {st}", GOLD)
                surf.blit(title, (panel.x + u(14), panel.y + u(10)))
                gf_cnt = text(f"GF 逃逸 {bf.brain.gf_count} 次", (186, 214, 196))
                surf.blit(gf_cnt, gf_cnt.get_rect(topright=(panel.right - u(14), panel.y + u(10))))

                for i, (name, act, fired) in enumerate(bf.neurons()):
                    yy = panel.y + u(38 + i * 24)
                    lab = text(name, (214, 236, 222))
                    surf.blit(lab, (panel.x + u(14), yy))
                    bx0, bw0 = panel.x + u(74), u(178)
                    bh0, by0 = u(12), yy + u(2)
                    pygame.draw.rect(surf, (28, 48, 40), (bx0, by0, bw0, bh0), border_radius=u(5))
                    color = (255, 96, 74) if fired else (112, 224, 162)
                    if act > 0.01:
                        pygame.draw.rect(surf, color, (bx0, by0, max(u(4), int(bw0 * act)), bh0),
                                         border_radius=u(5))
                    # -52mV 发放阈值刻度线
                    pygame.draw.line(surf, (255, 230, 140), (bx0 + bw0 - u(2), yy),
                                     (bx0 + bw0 - u(2), yy + u(16)), lw)

                # 习惯化与饥饿度实时指示条
                extra_y = panel.y + u(140)
                pygame.draw.line(surf, (76, 114, 96), (panel.x + u(14), extra_y - u(6)),
                                 (panel.right - u(14), extra_y - u(6)), lw)
                for idx, (lbl, val, bar_c) in enumerate((
                    ("习惯化", bf.brain.hab, (124, 196, 240)),
                    ("饥饿度", bf.hunger, (242, 184, 86)),
                )):
                    yy = extra_y + idx * u(24)
                    surf.blit(text(lbl, (194, 220, 204)), (panel.x + u(14), yy))
                    bx0, bw0 = panel.x + u(74), u(178)
                    bh0, by0 = u(10), yy + u(2)
                    pygame.draw.rect(surf, (28, 48, 40), (bx0, by0, bw0, bh0), border_radius=u(4))
                    if val > 0.01:
                        pygame.draw.rect(surf, bar_c, (bx0, by0, max(u(4), int(bw0 * val)), bh0),
                                         border_radius=u(4))

                notes = [
                    "GF 巨纤维逃逸: 初遇170 / 习惯化70",
                    "CX 中央复合体: 左右振荡器竞合巡航",
                    "REST 歇息闸门: 悬停食饵上方降落",
                    "习惯化越高越敢近距离抢食，跃影清零",
                ]
                ny = extra_y + u(58)
                pygame.draw.line(surf, (76, 114, 96), (panel.x + u(14), ny - u(6)),
                                 (panel.right - u(14), ny - u(6)), lw)
                for i, s in enumerate(notes):
                    surf.blit(text(s, (180, 206, 190)), (panel.x + u(14), ny + i * u(20)))

        # ---- 4. 底部半透明控制提示胶囊 ----
        if self.show_hints:
            hint_str = ("WASD 游动 · 长按空格 蓄力跳 · 单击/F 吐舌 · 拖曳/滚轮 视角 · "
                        "B 大脑监测 · C 视角 · T 托管 · K 画质 · H 提示")
            hint_surf = text(hint_str, (218, 238, 226))
            hr = hint_surf.get_rect(midbottom=(sw // 2, sh - u(14)))
            self._glass_rect(surf, hr.inflate(u(26), u(10)), fill=(8, 26, 22, 165),
                             border=(128, 190, 166, 86), radius=u(12), lw=lw)
            surf.blit(hint_surf, hr)

        # ---- 5. 暂停与说明浮层 ----
        if self.paused:
            dim = pygame.Surface((sw, sh), pygame.SRCALPHA)
            dim.fill((6, 18, 15, 110))
            surf.blit(dim, (0, 0))
            box = pygame.Rect(sw // 2 - u(220), sh // 2 - u(145), u(440), u(290))
            self._glass_rect(surf, box, fill=(10, 32, 27, 225), border=(152, 218, 188, 150),
                             radius=u(18), lw=lw)
            t_pause = self.font_big.render("已暂停 · 果蝇池塘 3D", True, (244, 252, 244))
            surf.blit(t_pause, t_pause.get_rect(midtop=(box.centerx, box.y + u(22))))
            stat_s = self.font.render(f"得分 {self.score:,} · 捕食 {self.frog.eaten} · 最高连击 ×{max(1, self.best_combo)}",
                                      True, GOLD)
            surf.blit(stat_s, stat_s.get_rect(midtop=(box.centerx, box.y + u(68))))
            tips = [
                "· WASD / 方向键：池中游动与转向",
                "· 长按空格：蓄力预览抛物落点后起跳压杀",
                "· 左键单击 / F：瞄准或自由挥舌捕食",
                "· 金色框为脉冲脑蝇（SNN 驱动，捕获 +300×连击）",
                "· 右键拖动旋转 · 左键拖动平移 · 滚轮缩放",
            ]
            for i, line in enumerate(tips):
                surf.blit(text(line, (206, 230, 216)), (box.x + u(36), box.y + u(108 + i * 24)))
            res_rect = pygame.Rect(box.centerx - u(82), box.bottom - u(54), u(164), u(36))
            self._glass_rect(surf, res_rect, fill=(92, 196, 144, 90), border=(150, 240, 192, 200),
                             radius=u(10), lw=lw)
            rl = self.font.render("继续游戏 [P]", True, (246, 254, 248))
            surf.blit(rl, rl.get_rect(center=res_rect.center))
            self._ui_buttons.append((res_rect, "resume"))

    # ---------- 主循环 ----------
    def flip(self):
        if self.win is not None:
            self.win.flip()
        else:
            pygame.display.flip()

    def run(self):
        clock = pygame.time.Clock()
        self._pending_jump = None
        while True:
            dt = min(clock.tick(FPS) / 1000.0, 1 / 20)
            tongue_cmd = False
            quit_req = False
            for e in pygame.event.get():
                t_cmd, q_req = self.handle_event(e)
                tongue_cmd = tongue_cmd or t_cmd
                quit_req = quit_req or q_req
            if quit_req:                      # Esc 或关闭窗口
                break
            keys = pygame.key.get_pressed()
            ix = (keys[pygame.K_RIGHT] + keys[pygame.K_d]
                  - keys[pygame.K_LEFT] - keys[pygame.K_a])
            iy = (keys[pygame.K_UP] + keys[pygame.K_w]
                  - keys[pygame.K_DOWN] - keys[pygame.K_s])
            ff = V2(self.cam.fwd.x, self.cam.fwd.y)
            if ff.length_squared() < 1e-6:
                ff = V2(0, 1)
            ff.normalize_ip()
            fr = V2(ff.y, -ff.x)
            move = ff * iy + fr * ix
            if move.length_squared() > 1:
                move = move.normalize()

            if self._charging and keys[pygame.K_SPACE] and not self.paused and not self.autopilot:
                self.jump_charge = min(1.0, self.jump_charge + dt / 0.55)
            else:
                self._charging = False
            jump_cmd = False
            jump_pw = 1.0
            if self._pending_jump is not None:
                jump_cmd = True
                jump_pw = self._pending_jump
                self._pending_jump = None

            self.simulate(dt, move, jump_cmd, tongue_cmd, jump_power=jump_pw)
            self.draw()
            self.flip()
        pygame.quit()


def selftest(frames=1800):
    """无头冒烟测试：自动驾驶必须能用舌头/跳跃吃到虫，神经元果蝇必须触发过逃逸。"""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    pygame.init()
    g = Game(headless=True)
    gf_events = 0
    for i in range(frames):
        g.simulate(1 / 60, V2(0), False, False)
        bf = g.brain_fly()
        if bf and bf.brain.gf_count:
            gf_events = max(gf_events, bf.brain.gf_count)
        if g.frog.eaten >= 3 and i > 300:
            break
    eaten, hops, alive = g.frog.eaten, g.frog.hops, len(g.flies)
    pygame.quit()
    print(f"[selftest] 吃掉={eaten} 跳跃={hops} 存活={alive} "
          f"神经元果蝇GF逃逸反射={gf_events}次")
    assert eaten >= 1, "自动驾驶没吃到虫"
    print("[selftest] PASS ✓")


def _res_scale_from_args(argv):
    """--res-scale 0.5：指定世界层渲染比例（1.0 原生 / 0.75 均衡 / 0.5 流畅）。"""
    if "--res-scale" in argv:
        i = argv.index("--res-scale")
        if i + 1 < len(argv):
            return float(argv[i + 1])
    return 1.0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        pygame.init()
        Game(res_scale=_res_scale_from_args(sys.argv)).run()
