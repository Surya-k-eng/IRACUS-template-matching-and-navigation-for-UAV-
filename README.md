# ICARUS: autonomous search-and-land UAV

ICARUS is a lightweight autonomous drone system built with Python, OpenCV and MAVLink on a Raspberry Pi 5. It takes a seed image, sweeps an arena marked with yellow tape, searches for that target and lands on a marker.

PC-side ORB matching and LightGlue verification are in [`DAEDALUS-offload/`](DAEDALUS-offload/README.md).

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

## Mission

**Ascent** (`autopilot.py`): switch to GUIDED, save the home heading, climb to 0.9 m, wait until within 5 cm, settle for 3 s, then correct any heading drift over 3°.

**Survey:** fly forward at 0.1 m/s, slow to 0.05 m/s on an ORB lock, and when TOP is locked with at least one other side and the frame centre is inside, turn 90°, shift one lane, turn 90° again. Lane width comes from live altitude and camera field of view:

$$\text{shift} = 2h\tan(22.5^\circ)\times 0.8 \approx 0.60\text{ m at } h = 0.9\text{ m}$$

**Landing** (`qrland.py`, standalone): `SEARCH → YAW → CENTRE → LAND`. PID control centres the marker, speed drops as the marker grows in frame, and it must stay within 25 px for 10 control updates before the land command is sent.

## Roadmap

- Visual odometry and IMU fusion
- Optical flow and monocular navigation
- Automatic return to base after target capture
- Testing on real flight hardware

## Status

Under development. The animations are simulations, not flight footage.