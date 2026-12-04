# Chill Void
First-person sandbox: an empty grid void. You ARE Peter (you see his arms), with three items that each give a different "feel".

## Build (Windows / Linux / macOS)
    cmake -B build
    cmake --build build --config Release
    ./build/chillvoid          (Windows: build\Release\chillvoid.exe)
Needs a C++17 compiler + CMake. Linux also needs the usual X11/GL dev packages
(Debian/Ubuntu: `sudo apt install build-essential cmake libgl1-mesa-dev libx11-dev libxrandr-dev libxi-dev libxcursor-dev libxinerama-dev`).
The game looks for `assets/` next to the exe or in the project folder.

## Controls
WASD move, Shift sprint, mouse look, E pick up (the cart pedestal always has a fresh cart), 1 2 3 equip, Q holster,
hold LEFT MOUSE to inhale/sip and release to finish, R sober up, F1 help, ESC pause (Q there quits).

## The feels (all tunable at the top of `main()` and in the two post shaders)
| Item     | Onset   | Lasts   | Look                                              | Movement                 |
|----------|---------|---------|---------------------------------------------------|--------------------------|
| Cart     | creeps  | long    | trails, breathing zoom, glow, saturated, red edges | slow, floaty, laggy look |
| Whiskey  | medium  | long    | double vision, sway, amber, heavy eyelids          | stumbling drift          |
| Nic vape | instant | ~25 s   | crisp, glare + tunnel + tremor head-rush, heartbeat | snappy, a bit faster     |

## Cart oil
The cart is built in code: glass tank, visible oil, wick. Every pull drains the oil; when it's dry the pulls do nothing
until you swap for a fresh one (3 flavours cycle: Mango, Blue Dream, Lime). Tune `0.11f` (oil per pull) in main.cpp.

## Assets
`assets/` was generated from your originals by two scripts (need Python + numpy):
- `tools/prep_assets.py <originals> <assets>` : whiskey + nic vape (flattened, raylib-friendly)
- `tools/prep_fp.py <originals> <assets>`     : Peter's first-person torso/arms + 7 baked arm poses (IK, fingers curled around each item)
The fat joint model wasn't used.
