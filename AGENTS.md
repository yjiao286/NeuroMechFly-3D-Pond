# AGENTS.md

Repository guide for coding agents working in **NeuroMechFly-3D-Pond** — a 3D pond frog-vs-fruit-fly interactive simulation built with `pygame-ce` and `numpy` (zero OpenGL dependency), pairing 8 scripted NPC flies with 1 spiking-neural-network (SNN) *Drosophila* individual.

---

## Repository Map

| File / Directory | Responsibility |
| --- | --- |
| `main.py` | Game loop, `Frog`, `ScriptedFly`, `BrainFly`, `Game` simulation/camera/input/HUD, and `--selftest`. |
| `fly_brain.py` | Biologically inspired LIF SNN (`FlyBrain`: Giant Fiber escape + habituation, Central Complex oscillators, REST gating). |
| `render3d.py` | Pure-software 3D projection (`Camera3D`, `SubCamera`), layered `Painter`, `SoftZCanvas` per-pixel analytic Z-buffered ray-renderer, and mesh/capsule/shading primitives (`shade_surface`, `draw_mesh`, `build_tube_mesh`, `limb`, `sphere`, etc.). |
| `models.py` | Sculpted 3D Frog (`draw_frog`) and Fruit Fly (`draw_fly`) built on `SoftZCanvas` with `Body` local coordinate frame, `SKIN`, `FLY_SKIN`, and `FLY_SCALE`. |
| `scenery.py` | 3D pond diorama: sky/hills/clouds, pixel-shader water (`_water_plane`, `draw_pond`), organic terrain (`_shore_base`, `draw_beach_base`, `draw_bank_base`), `SoftZCanvas` mossy rocks & bushes, dynamic reeds/cattails/irises, `LilyPad3D` + 3D lotus, `FoodCrumb`, `Ripples`, duckweed, koi, and pollen motes. |
| `sounds.py` | Procedural `SoundKit` audio synthesis (croaks, splashes, tongue flick, crunch, fly buzz). |
| `real_fly_demo.py` | Optional offline FlyGym / NeuroMechFly MuJoCo reference render script (`requirements-flygym.txt`). |
| `start_pond.command` | macOS double-clickable Finder launcher script; auto-uses `.venv` or bootstraps dependencies. |
| `docs/RULES.md`, `docs/RULES.zh-CN.md` | Full behavioral & physics rulebook (English and Chinese). |
| `tools/` | Visual model turntable (`preview.py`) and headless behavioral/stress probes (`soak_test.py`, `orbit_probe.py`, `contest_probe.py`, `feed_probe.py`, `threat_probe.py`, `state_dump.py`, `debug_*.py`). |

---

## Architecture & Key Invariants

### 1. Rendering Layers (`render3d.Painter`)
- `Painter.WATER = 0`: pixel water surface + submerged sandy shore lip.
- `Painter.FX = 1`: ripples, duckweed, underwater koi.
- `Painter.PAD = 2`: reserved pad base layer.
- `Painter.BANK = 3`: static cached bank terrain/boulders/bushes (at `depth=1e6`), dynamic reeds/grass, frog shadow, `LilyPad3D` + lotus flowers.
- `Painter.MAIN = 4`: `FoodCrumb`, flies, frog, tongue, particles, ambient motes.
- **Invariant**: `FoodCrumb` and creatures MUST draw on `Painter.MAIN` (layer 4) while `LilyPad3D` draws on `Painter.BANK` (layer 3) so crumbs and perched flies on the far side of a lily pad are never occluded by the pad polygon's average depth.
- **Bias sign convention**: Across all primitives (`sphere`, `flat_polygon`, `loft`, `limb`, `draw_mesh`, `SoftZCanvas`), positive `bias > 0` pulls an item visually closer to the camera (`depth - bias`). Both thin and capsule branches of `limb()` must keep the exact same sign.

### 2. Static Bank & Water Caching
- `Game._paint_bank_base()` caches `scenery.draw_beach_base` + `scenery.draw_bank_base` per camera pose (`1x` while moving, `2x` supersampled once stationary for >5 frames). Heavy static `SoftZCanvas` boulders/bushes inside `draw_bank_base()` therefore incur zero per-frame cost during steady play.
- Note `SubCamera` carries `ss`: screen-bounds clamping in `SoftZCanvas` uses `cam.w * getattr(cam, "ss", 1.0)` so `2x` bank renders are never clipped to `1x` bounds.
- `_water_plane()` caches pixel-shader ray intersections and organic shore-distance shallows per camera pose; `draw_pond()` updates animated caustics every 4 frames.

### 3. Shared Gameplay & Geometry Constants
Do not break these cross-module contracts when editing models or scenery:
- `scenery.POND_W2 = 620`, `scenery.POND_H2 = 350`, `scenery.PAD_TOP = 2.2`, `scenery.BANK_H = 18`.
- `main.MARGIN_X = 545`, `main.MARGIN_Y = 285` — the entire playable arena `[±MARGIN_X, ±MARGIN_Y]` must remain strictly inside `scenery._shore_base()` (`inside_shore(x, y) == True`).
- `models.FLY_SCALE = 1.85` — scaled into `main.TONGUE_CATCH`, `FlyBase.BASE_SPEED`, `CRUISE_Z`, `LAND_Z`, and neural bracket size.
- `LilyPad3D.surface_dist(pos)` and `LilyPad3D.height_at(pos, t)` drive landing heights for both frog and flies.
- `FoodCrumb.CAPACITY = 1` with `seated` set arbitration resolves same-frame landing races cleanly.

### 4. `SoftZCanvas` Guidelines
- `SoftZCanvas` matches `Camera3D` / `SubCamera` perspective rays in object-local coordinates.
- Elevated grooming/lunge fly forelegs and Z-tested wings/bristles rely on true Z-buffering (`zbuf`) and small positive `z_bias` (`0.2..0.35`).
- Keep `lod_close` gating (`max(bw, bh) >= 80` for flies, `>= 120` for frog) so close-ups get full anatomical detail while gameplay distance stays fast.

### 5. Behavioral & SNN Invariants
- `Game` maintains 1 `BrainFly` (gold-bracketed) and 8 `ScriptedFly` instances (`TARGET_FLIES = 9`).
- `BrainFly` Giant Fiber (`GF`) habituates to a stationary nearby frog (`hab`) and resets `hab = 0` on an overhead jump shadow (`frog_airborne=True`).
- On `Game(headless=True)`, keep `hitstop = 0.0` and keep `Frog.update(..., jump=True)` immediate so deterministic probes and `--selftest` stay fast and consistent.

---

## Commands & Verification Workflow

Always use the project virtual environment `.venv/bin/python`:

```bash
# Double-click in Finder or run interactive 3D pond simulation via launcher
./start_pond.command

# Run interactive 3D pond simulation
.venv/bin/python main.py

# Render multi-angle 3D inspection sheets to /tmp/pond-views/
.venv/bin/python tools/preview.py frog close fly pond wide

# Fast headless gameplay & SNN smoke test
.venv/bin/python main.py --selftest

# Stress & behavioral probes (all headless)
.venv/bin/python tools/soak_test.py 60
.venv/bin/python tools/orbit_probe.py 60
.venv/bin/python tools/contest_probe.py
.venv/bin/python tools/feed_probe.py
.venv/bin/python tools/threat_probe.py
```

**Visual verification rule**: Whenever modifying `render3d.py`, `models.py`, `scenery.py`, or HUD drawing in `main.py`, regenerate `.venv/bin/python tools/preview.py frog close fly pond wide` and inspect the PNG outputs in `/tmp/pond-views/` before finalizing.

**Git remote note**: Global git config may rewrite HTTPS to SSH (`git@github.com:`). If SSH port 22 is blocked in the current environment, pull via HTTPS using:
```bash
GIT_CONFIG_GLOBAL=/dev/null git pull --ff-only https://github.com/yjiao286/NeuroMechFly-3D-Pond.git main
```
