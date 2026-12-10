# Broadcast VFX & Live Stats Board — Visual Design Spec

## 1. Intent & Why

Turn the 2×2 broadcast output ([broadcast_2min.mp4](file:///home/hasan/Documents/Resources/Soccer_Analyzer/outputs/modal_a100_broadcast_2min/broadcast_2min.mp4)) from a utilitarian OpenCV engineering demo into a **LinkedIn-stopping broadcast & kinetic VFX showcase** that communicates two things simultaneously:

1. **Real 3D Computer Vision depth:** Calibrated 3D goal-plane intersection (`X, Y, Z`), frame-accurate telemetry (`MM:SS.ff  F:xxxx`), speed vectors, and perspective-projected ground graphics prove this is real 3D geometry + IMM-UKF physics, not fake overlays.
2. **Cinema / anime-infused payoff:** Quiet, razor-sharp precision during normal build-up play, erupting into kinetic flame/spark trails, 3D goal-plane flashes, and a sliding **`GOOOL!`** broadcast banner when a high-speed shot or goal lands.

### Goals, Non-Goals & Anti-Goals
- **Goals:** Crisp TrueType typography (zero `cv2.putText` on the stats board & pills), smooth spring-eased stat bars, anime-style fiery ball trail + spark particles on shots/goals, 3D calibrated goal-mouth CV flash on goals, kinetic sliding `GOOOL!` / `VAR OFFSIDE` banners, and fast local re-rendering (`< 60 s` on cached `broadcast_match_data.json` without re-running GPU tracking).
- **Non-Goals:** Adding a web UI, changing tracking/detection algorithms, or adding heavy browser/Chromium dependencies.
- **Anti-Goals:** Cluttering normal play with constant fireworks (destroys readability), patchy grass color fills (already removed), generic ALL-CAPS SaaS-card boxes, or slow frame-by-frame headless browser rendering.

---

## 2. Approaches Considered

| Approach | How It Works | Trade-Off | Decision |
|---|---|---|---|
| **1. Pillow (RGBA + TTF) + NumPy Additive Bloom & Particle Engine** | TrueType fonts (`Barlow Condensed` + `Inter` + `JetBrains Mono`), RGBA rounded/gradient compositing, Gaussian bloom + physics spark particles, rendered directly in Python. | Zero new dependencies (already in local `super_saha` & Modal image), renders 3,000 frames in ~30–45 s locally, full pixel control over 3D flame trails. | **Selected** |
| **2. Headless Chromium / Playwright (HTML/CSS/SVG)** | Render stats board & banners in browser, pipe PNGs to FFmpeg. | High CSS flexibility, but adds Chromium to Modal image and slows 3,000-frame rendering by 4–6×. | Rejected |
| **3. Manim / MoviePy** | Scene-based offline video composition. | Poor fit for 25 fps frame-locked live telemetry. | Rejected |

---

## 3. Design Token System (`frontend-design` Pass)

### Palette (Night Stadium Telemetry × Kinetic Ignition)
| Token | Hex | Role |
|---|---|---|
| `night_ink` | `#0D1321` | Deep stadium twilight base for the Stats Board & Tactical surround |
| `floodlight_slate` | `#162033` | Scorebar & event stage surface (separated by crisp `1px` `#273652` hairlines, no heavy borders) |
| `electric_sky` | `#38BDF8` | Team Blue rings, bars, pass chains, possession pulse |
| `signal_vermilion` | `#FB4D3D` | Team Red rings, bars, pass chains, VAR offside alert |
| `ignition_amber` | `#FF9F1C` → `#FFF3B0` | Reserved strictly for Goalkeeper ring accent, anime shot/goal flame core, and `GOOOL!` kinetic sweep |

### Typography (2 Distinct Families + Telemetry Mono)
- **Display & Score Numerals:** `Barlow Condensed` (Bold / ExtraBold) — European broadcast sports grotesk for score (`1 – 0`), team names (`Blue` / `Red`), `GOOOL!` sweep, and bold stat numbers.
- **Stat Labels & Feed:** `Inter` (Medium / SemiBold, **sentence case** — no ALL-CAPS label spam) for clean scannability (`Possession`, `Pass accuracy`, `Shots on target`, `Top shot speed`).
- **CV Telemetry:** `JetBrains Mono` strictly for numeric precision (`00:29.48  F:0737`, `64.1 km/h`, `X 42.12m  Z 0.00m`).
*(Bundled locally under `assets/fonts/` with clean fallback to system DejaVu/Liberation Sans if offline.)*

### Self-Critique Against Generic Defaults
- Avoided `#0B0B0B` + acid-green neon, avoided ALL-CAPS eyebrow spam, avoided middle-dot metadata strings, avoided uniform rounded SaaS cards.
- **Restraint rule:** Boldness is spent in **one orchestrated signature moment** (the fiery 3D shot/goal ignition + 3D goal-plane CV flash + sliding `GOOOL!` sweep). Everything else stays calm, disciplined, and legible.

---

## 4. Layout & Kinetic Choreography

### Bottom-Right `960×540` Redesigned Live Stats Board
```
┌──────────────────────────────────────────────────────────┐
│ ▌ Blue  ●          1  –  0                    Red      ▐ │  <- Barlow Condensed score
│                 00:29.48  F:0737                         │  <- JetBrains Mono telemetry
├──────────────────────────────────────────────────────────┤
│  56%                 Possession                     44%  │  <- Smooth spring-eased
│  [████████████░░░░░░░|░░░░░░░░░█████████]                │     gradient bars (10f)
│  11 (85%)           Pass accuracy              7 (58%)   │
│  1 (1)             Shots on target               2 (1)   │
│  5 / 2           Interceptions / Lost            2 / 5   │
│  0                 VAR offside alerts                1   │
│  0.91 km · 1       Distance & sprints       1.07 km · 0  │
│  64.1 km/h (#3)    ⚡ Shot power gauge   54.1 km/h (#1)  │  <- High-Striker segmented
│  [▪▪▪▪▪▪▪▪▪▪▪▪▪▪▫▫|▫▫▫▫▫▪▪▪▪▪▪▪▪▪▪▪]                     │     0-100 km/h LED gauge!
├──────────────────────────────────────────────────────────┤
│  ╔════════════════════════════════════════════════════╗  │  <- Normal: last 2 events
│  ║  >>>  GOOOL!  #3 Blue  ·  64.1 km/h                ║  │  <- Goal (2.8s): kinetic
│  ║       3D Goal Plane Crossed  X 42.12m  Z 0.00m     ║  │     gold-crimson sweep!
│  ╚════════════════════════════════════════════════════╝  │
└──────────────────────────────────────────────────────────┘
```

### Signature Animated Moments (Camera + 3D Board + Stats Board)
1. **Anime Fiery Ball Trail & Sparks (`ball_speed >= 45 km/h` or within `[-0.3 s, +1.2 s]` of shot/goal):**
   - Multi-pass additive bloom ribbon along the 3D ball trajectory: outer crimson aura (`#FB4D3D`) → mid flame (`#FF9F1C`) → white-hot core (`#FFF3B0`).
   - **30 physics-driven spark particles** emitted backward from the ball with upward thermal drift and alpha decay — rendered on `CAM1`, `CAM2`, and mirrored as a glowing comet on the `3D Tactical View`.
2. **3D Calibrated Goal-Plane CV Flash (on `goal` crossing, `0.9 s` pulse):**
   - Projects the exact calibrated 3D goal mouth (`goal:K01..K08`) as a glowing wireframe + pulsing impact crosshair right on `CAM1`/`CAM2`, displaying `GOAL PLANE  X 42.12m  Z 0.00m  64.1 km/h` — visually proving real 3D computer vision detection.
3. **Reactive Stat Bar Shimmer & Possession Breathing:**
   - Whenever `passes`, `shots`, `interceptions`, or `offsides` increments for a team, a **0.65 s luminous shimmer wave** sweeps across that team's smoothly spring-expanding bar while the counter briefly flares bright.
   - The active possession team's bar carries a subtle live breathing glow on its leading edge.
4. **Arcade High-Striker Shot Power Gauge (`0 → 100 km/h`):**
   - Replaces the flat `Top shot speed` row with a **16-segment mirrored LED power gauge** (`#38BDF8 → #22C55E → #FF9F1C → #FB4D3D → #FFF3B0`).
   - On every shot, the active gauge slams upward from `0` with **spring overshoot (`easeOutBack`)** like an arcade hammer strike, flashes its peak LEDs + glow halo at the shot speed (`64.1 km/h • #3`), and locks the peak marker.
5. **Pass Kinetic Signature (on every completed pass, `0.65 s`):**
   - **Cameras (`CAM1`/`CAM2`):** Glowing curved ground pass arc from passer to receiver + expanding lock-on ripple ring under the receiver's feet + subtle fading distance tag (`9.3 m`) at the midpoint.
   - **Stats Board:** Luminous shimmer sweep across the pass bar + subtle floating `+1` delta tick fading upward beside the team's pass counter.
   - **3D Tactical View:** Fading head-to-tail comet pass line instead of a static arrow.
6. **Kinetic `GOOOL!` Sweep Banner (on Stats Board, `2.8 s`):**
   - Ease-out cubic slide-in from left → hold with subtle gold edge sheen + scorer `#3` + `64.1 km/h` + CV plane coordinates → smooth slide-out back to the live event feed.
   - Score numeral (`0 → 1`) briefly pulses/scales (`1.0 → 1.25 → 1.0`) on increment.
6. **Crisp Anti-Aliased Player Rings & Pills (Normal Play):**
   - Smooth Pillow/AA ground ellipses (`Z = 0`), rounded `#3` / `GK #5` pills in `Barlow Condensed` (zero blocky OpenCV text), natural untouched turf.
7. **VAR SAOT Offside Kinetic Banner:**
   - Smooth top slide-in decision bar (`VAR SAOT · OFFSIDE +0.38 m`) paired with calibrated curved blue/red 3D ground lines.

---

## 5. Architecture & Builder Scope

- **[NEW] `src/soccer_analyzer/ar/vfx_engine.py`:** `FlameParticleSystem` (deterministic seeded 3D/2D spark particles + additive bloom ribbon), `GoalPlaneFlash` (projects calibrated `goal:K01..K08` wireframe + crossing crosshair), and `KineticEaser` (smooth 10-frame bar interpolation & cubic ease-out banner slide state).
- **[MODIFY] `src/soccer_analyzer/ar/broadcast_ar.py`:** Upgrade `render_stats_panel`, `draw_broadcast_ar_camera`, and `draw_tactical_3d_panel` to use Pillow TTF typography + `vfx_engine` layers while preserving all existing public function signatures and 167 unit tests.
- **[NEW] `tools/render/render_broadcast_local.py`:** Fast local re-renderer (~35–45 s on local CPU/GPU) reading `outputs/modal_a100_broadcast_2min/broadcast_match_data.json` + local `cam1.mp4`/`cam2.mp4` so we can iterate visually in seconds without waiting for Modal!
- **Unit tests:** Extend `tests/test_broadcast_ar.py` to test `FlameParticleSystem`, `GoalPlaneFlash`, `KineticEaser`, and the upgraded Pillow stats board.
