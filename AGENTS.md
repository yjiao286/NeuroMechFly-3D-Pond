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
- `Game._paint_bank_base()` caches `scenery.draw_beach_base` + `scenery.draw_bank_base` per camera pose: native viewport resolution (`ss = 1`) while moving, then one supersampled re-render (`ss_still`) once stationary for >5 frames. `ss_still` starts at `2x` and steps down (`0.25` at a time, floor `1x`) until `cam.w * ss * cam.h * ss <= 1e7` samples, so the one-off hitch stays bounded on 4K/Retina viewports. Heavy static `SoftZCanvas` boulders/bushes inside `draw_bank_base()` therefore incur zero per-frame cost during steady play.
- Note `SubCamera` carries `ss`: screen-bounds clamping in `SoftZCanvas` uses `cam.w * getattr(cam, "ss", 1.0)` so supersampled bank renders are never clipped to `1x` bounds. `ss` may be fractional; `_render_bank()` smoothscales the cache back to the viewport size.
- `scenery._water_plane()` samples the water shader in **design-resolution pixels**: `q = WATER_Q * view_scale(cam)`, so the sample count (and the cost of this heaviest per-pixel pass) is identical on a 1280x800 and on a 2560x1600 viewport. Per-pose tables (sample indices, sin/cos phases) are cached in `_WATER_CACHE`; `_water_frame()` only adds the time-varying phase.
- `render3d.offscreen()` culls polygons whose bounding box misses the target surface. The far terrain rings project tens of thousands of pixels above the frame; without the cull `pygame.draw.polygon` burns ~25 ms per bank render on invisible scanlines.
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
- Keep `lod_close` gating (`max(bw, bh) >= 80 * view_scale(cam)` for flies, `>= 120 * view_scale(cam)` for frog) so close-ups get full anatomical detail while gameplay distance stays fast. The threshold is in design-resolution pixels: a Retina 2x viewport shows detail at the same on-screen size as 1280x800 instead of putting every fly in high-detail mode.
- Surfaces built with `pygame.image.frombuffer(..., "RGBA")` (SoftZCanvas output, water) **must** be `convert_alpha()`-ed before they are blitted to the screen. An RGBA-byte-order source falls back to pygame's generic per-pixel blend (6–15x slower than the display-format SIMD path).
- SoftZCanvas keeps its G-buffer interleaved (`g[..., 0:11]` = px py pz nx ny nz rgb spec ao; `px/py/...` are views). `finish()` gathers hit pixels once; keep it that way. Use `_ipow()` for integer powers — NumPy's `**` calls per-element `pow()`.

### 5. Display, Resolution & Quality
- `main.W, H = 1280, 800` is the **design resolution**: every HUD pixel constant, font size and layout anchor is written against it and scaled through `Game.u()` (HUD → screen pixels) / `Game.uw()` (→ world-layer pixels). Never use `W`/`H` as the actual surface size — read `Game.world.get_size()` / `self.cam.w/h`.
- Windowed mode creates a `pygame.Window(WIN_SIZE, resizable=True, allow_high_dpi=True)` and draws into `win.get_surface()`, which is the window's **native pixel** surface on HiDPI displays (1280x800 pt window → 2560x1600 px on Retina). No `SCALED` upscaling. `Game(headless=True)` still uses `pygame.display.set_mode((W, H))` under the dummy driver, so tools/probes are unchanged.
- `Game._sync_viewport()` (called at the top of `draw()`, no-op when sizes are unchanged) derives everything from the current surface size: world-layer size, `cam.set_viewport(w, h, FOCAL * h / H)` (vertical FOV fixed; other aspect ratios just show more/less at the sides), HUD scale `ui = min(sw / W, sh / H)` (tightest axis so the button bar/panels always fit), fonts, and mouse mapping. `view_scale(cam) = cam.h / H` is the factor every screen-pixel threshold must be multiplied by.
- Quality presets (`QUALITY_PRESETS`: 原生 1.0 / 均衡 0.75 / 流畅 0.5, cycled with `K` or the top-right button, or `main.py --res-scale 0.5`): the 3D world is rendered into `Game.world` at that fraction of the native pixels and smoothscaled onto the screen; the HUD is always drawn at native resolution afterwards. The window surface carries an alpha channel and is presented with blending — after the upscale `draw()` pins the screen alpha to 255 (`BLEND_RGBA_MAX`), otherwise the frame shows black.
- Mouse events arrive in points (not pixels). Use `Game._screen_pos()` for HUD hit-testing, `Game._cam_pos()` (design pixels) for camera drag deltas so orbit/pan sensitivity is independent of pixel density.
- `Game.run()` must `break` on the `quit_req` returned by `handle_event()` (Esc / window close). With a `pygame.Window` the surface is gone once the window is destroyed, so a loop that ignores it hangs.

### 6. Behavioral & SNN Invariants
- `Game` maintains 1 `BrainFly` (gold-bracketed) and 8 `ScriptedFly` instances (`TARGET_FLIES = 9`).
- `BrainFly` Giant Fiber (`GF`) habituates to a stationary nearby frog (`hab`) and resets `hab = 0` on an overhead jump shadow (`frog_airborne=True`).
- On `Game(headless=True)`, keep `hitstop = 0.0` and keep `Frog.update(..., jump=True)` immediate so deterministic probes and `--selftest` stay fast and consistent.

---

## Commands & Verification Workflow

Always use the project virtual environment `.venv/bin/python`:

```bash
# Double-click in Finder or run interactive 3D pond simulation via launcher
./start_pond.command

# Run interactive 3D pond simulation (window renders at native pixel size; K cycles quality)
.venv/bin/python main.py
.venv/bin/python main.py --res-scale 0.5      # 世界层按原生像素的 50% 渲染（HUD 仍为原生）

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
