# ICARUS: autonomous search-and-land UAV

ICARUS is a lightweight autonomous drone system built with Python, OpenCV and MAVLink on a Raspberry Pi 5. It takes a seed image, sweeps an arena marked with yellow tape, searches for that target and lands on a marker.

PC-side ORB matching and LightGlue verification are in [`DAEDALUS-offload/`](DAEDALUS-offload/README.md).

> **Project status:** under development. The boundary animations below are simulations, not flight footage. Hardware configuration and software capability should not be read as proof of completed autonomous flight testing.

## How it works

```mermaid
flowchart TD
    A[Seed image] --> B[Take off]
    B --> C[Survey the arena]
    C --> D[Template + ORB matching]
    D --> E{Locked?}
    E -- No --> C
    E -- Yes --> F[Slow down and capture]
    D -.->|PC offload| G[LightGlue verification]
```

The Raspberry Pi runs the onboard mission controller and vision pipeline. The PC-side DAEDALUS component is an optional verification/offload path; it is not the same thing as the onboard flight controller.

## How it sees the boundary

Synthetic scenes run through `boundary_core.py`.

### HSV mask
![HSV mask](media/1_hsv.gif)

Hue picks yellow; saturation and value floors reject washed-out and dark pixels.

### Debounce
![Debounce](media/3_debounce.gif)

5 sightings lock a side, unconfirmed counts decay, and a locked side survives brief dropouts.

### Clutter rejection
![Clutter rejection](media/4_clutter.gif)

Morphology, then angle and length filters.

## Design

- **Cheap first.** An HSV threshold, three small morphology steps and a probabilistic Hough transform. No neural network for boundary detection.
- **Skips work.** `PROCESS_EVERY_N = 3` processes one frame in three, and `DETECT_SCALE` can shrink frames before detection.
- **Measured.** Mask plus Hough on a 1280×720 synthetic frame took about 32 ms at full scale and 10 ms at `DETECT_SCALE = 0.5` (single-core test machine, not a Pi).
- **Remembers.** A side locks after 5 sightings and survives 45 missed processed frames.
- **Stays bounded.** Only the longest 6 horizontal and 6 vertical lines are kept.

These measurements describe the synthetic boundary-processing test, not end-to-end camera-to-control latency.

## Mission

### Ascent — `autopilot.py`

The mission controller switches to GUIDED, records the current heading, commands takeoff to **0.9 m**, and waits for the measured altitude to come within **5 cm** of the target. It then settles for **3 seconds** and corrects heading drift if the error exceeds **3°**.

Altitude telemetry prefers the rangefinder and falls back to relative altitude from `GLOBAL_POSITION_INT` when rangefinder data is unavailable. The controller also reads optical-flow quality, EKF status flags, attitude and heartbeat state for its dashboard/status display.

### Survey and target acquisition

The active `_ap_mission()` path commands forward survey motion at **0.1 m/s**. When the ORB result reports `slow_down`, the commanded speed drops to **0.05 m/s**; it returns to 0.1 m/s when that condition clears.

The controller reads `/tmp/orb_result.json` through `ORBReader`. When the ORB result reports a centred, confirmed target, the mission stops, waits briefly, and saves `/tmp/orb_snapshot.jpg` into `acquired_targets/` with a timestamped filename before continuing the survey.

The serpentine transition is triggered by a rising TOP-boundary event while the detector reports the frame centre inside the arena. The mission alternates RIGHT and LEFT turns on successive passes. Each transition is:

1. Turn 90°.
2. Shift laterally by one calculated lane.
3. Turn another 90° in the same direction.

Lane width is calculated from live altitude and the camera's configured horizontal field of view:

$$\text{shift} = 2h\tan(22.5^\circ)\times 0.8 \approx 0.60\text{ m at } h = 0.9\text{ m}$$

Here, `h` is the measured altitude, 45° is the configured horizontal FOV, and 0.80 is the coverage factor. If the reported altitude is below 0.2 m, the helper uses 0.9 m as its fallback altitude. The lane-shift motion is timed using a nominal 0.3 m/s command.

### Boundary-control modes

The REPL exposes two boundary modes:

- `boundary sim` starts boundary detection with `sim=True`; it is intended for observing detection without issuing flight-controller movement commands.
- `boundary real` starts the real boundary-control path.

The autonomous mission currently starts its boundary thread in simulation mode. Therefore, boundary detection and the mission's serpentine logic should not be described as a fully closed-loop boundary-following controller without further integration/testing.

### QR landing — `qrland.py`

QR landing is a separate, explicitly triggered operation (`qrland`), not an automatic final step after target acquisition. The controller loads the configured seed image (default `seedqr.jpeg`) and starts the QR worker. The worker reports marker detection and centring; when the marker is not centred, the controller issues small velocity corrections.

**Important implementation distinction:** the README's original landing description specified a 25 px centring tolerance held for 10 updates. In the inspected `autopilot.py`, the integration currently defines `QR_CENTRE_THRESH = 30` and `_run_qr_land()` waits up to 30 seconds for the worker's `centred` flag before issuing LAND. The lower-level `qr_land.py` implementation is separate, so its internal matching/control details should be verified in that file before being documented as current behaviour.

## Flight-control and telemetry interface

`autopilot.py` uses `pymavlink` to communicate with the flight controller. The default serial connection is `/dev/ttyACM0` at 57600 baud.

The controller sends local-NED velocity setpoints. Body-relative movement commands are transformed using the latest yaw estimate:

$$v_N=(d_x\cos\psi-d_y\sin\psi)v$$

$$v_E=(d_x\sin\psi+d_y\cos\psi)v$$

The telemetry loop consumes `RANGEFINDER`, `GLOBAL_POSITION_INT`, `OPTICAL_FLOW`, `EKF_STATUS_REPORT`, `HEARTBEAT` and `ATTITUDE` messages. Optical-flow quality is labelled GOOD (≥100), OK (≥50), WEAK (1–49) or NONE (0). These are telemetry/status indicators; their presence alone does not establish that visual-inertial odometry or autonomous position estimation is complete.

## Dashboard and REPL

The unified dashboard is served on **port 5760** and exposes live telemetry through server-sent events. The code configures separate stream ports:

| Stream | Port |
|---|---:|
| Raw camera | 8081 |
| ORB annotated stream | 8082 |
| QR landing stream | 8083 |
| Boundary stream | 8084 |
| Dashboard | 5760 |

The current dashboard HTML maps the `raw`, `orb` and `qr` main-stream URLs to port **8081**, despite the separate ORB and QR ports being configured as 8082 and 8083. This is a stream-routing issue to fix; it is not evidence that the ORB/QR stream servers themselves are unavailable.

Useful REPL commands include:

| Command | Purpose |
|---|---|
| `start` | Start the autonomous survey mission |
| `abort` | Cancel the mission, stop/hold, then command LAND |
| `qrland` | Trigger QR landing |
| `setqr <path>` | Select a QR seed image |
| `boundary sim` / `boundary real` / `boundary stop` | Start or stop boundary processing |
| `center` / `center stop` / `center status` | Control ORB-based centring |
| `arm`, `takeoff <m>`, `land`, `rtl`, `disarm` | Flight-controller commands |
| `move`, `turn`, `goto`, `mode` | Manual movement/mode commands |
| `status`, `monitor`, `tune`, `help` | Diagnostics and configuration |

## Roadmap

- Visual odometry and IMU fusion
- Optical flow and monocular navigation
- Automatic return to base after target capture
- Resolve dashboard stream routing
- Integrate and validate boundary feedback in the autonomous mission
- Test and validate the complete system on real flight hardware

## Status

Under development. The boundary animations are simulations, not flight footage. The mission, vision, QR landing and flight-control components should be validated independently and then together in a controlled test environment before operational use.
