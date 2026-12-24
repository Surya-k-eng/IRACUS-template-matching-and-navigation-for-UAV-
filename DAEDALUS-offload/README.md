# DAEDALUS offload

PC-side processing for [ICARUS](../README.md). The Pi streams camera frames to the PC, the PC runs ORB matching against seed images and sends results back, and LightGlue gives locked frames a second check.

```
Pi (camera)  -- JPEG frames over TCP -->  PC (ORB + LightGlue)
Pi           <-- JSON result -----------  PC
```

## Files

| File | Role |
|---|---|
| `orb_offload_client.py` | Main PC process: discovery, TCP server, ORB, run logging |
| `orb_core.py` | ORB locking pipeline and seed management |
| `lightglue_verifier.py` | SuperPoint + LightGlue verifier thread |
| `validate.py` | Post-mission match visualisation and summary |
| `ascend_dashboard.py` | Desktop dashboard for the autopilot's video and status |
| `orb_main.py` | Pi camera streaming (`offload`) or local ORB (`bench-live`) |
| `orb.yaml` | Detection settings |

## Setup

Run these inside `DAEDALUS-offload/`:

```bash
pip install opencv-python numpy pyyaml torch matplotlib PyQt5
pip install git+https://github.com/cvg/LightGlue.git
```

`lightglue_verifier.py` also needs a `NanoSlam.py` file in this folder. It holds optional seed coordinates, for example `seed1 = (3.30, 1.80, 0)`.

## Run

Put seed images in `seeds/`. The PC and Pi must be on the same network.

On the PC:

```bash
python orb_offload_client.py --ref seeds/ --config orb.yaml --show
```

Then on the Pi, within the PC's 120 s wait:

```bash
python3 orb_main.py --mode offload --cam 0
```

The PC copies the seeds to `/home/admin/icarusreborn/seeds` on the Pi.

| Option | Default | Meaning |
|---|---|---|
| `--lg-threshold` | 0.35 | Minimum LightGlue quality; 0 disables it |
| `--port` | 5700 | TCP port |
| `--discovery-port` | 5701 | UDP discovery port |
| `--runs-root` | `runs` | Where run logs are saved |

## Output

| Path | Contents |
|---|---|
| `runs/<run_id>/` | Surviving locked frames and `run_log.jsonl` |
| `seed_frames/<seed>/` | Locked frames and `best.jpg` |
| `evaluation_output/` | Match images and `validation_summary.json` |

`validate.py` runs automatically when a session ends. To run it by hand:

```bash
python validate.py --seeds seeds/ --frame-root seed_frames/
```

## Dashboard

```bash
python ascend_dashboard.py
```

Enter the Pi's IP and click **Connect**. It reads video from ports 8081 to 8084 and status from port 5760.

## Known limitations

- With several seeds, LightGlue verifies against the first seed only.
- Per-frame LightGlue scores in `run_log.jsonl` can be attached to the wrong frame.
