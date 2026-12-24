"""
orb_offload_client.py
═════════════════════
PC-side ORB offload client with LightGlue verifier side-loop.

Architecture (persistent TCP, Pi-initiates)
────────────────────────────────────────────
  PC  broadcasts UDP beacon → Pi discovers PC IP automatically
  PC  listens on TCP :5700
  Pi  connects to PC (after receiving beacon + Pi IP from UDP)
  Single persistent connection for the whole session

When ORB reaches LOCKED state:
  1.  The BGR frame is written to  runs/<run_id>/frames/  as JPEG.
  2.  The frame is pushed to LightGlueVerifier for quality scoring.
  3.  LightGlue scores accumulate; pairs below the current best quality
      are culled (quality-ladder: only frames that beat the running best
      survive into the final run log).
  4.  On session end, runs/<run_id>/run_log.jsonl  holds one line per
      surviving frame with ORB + LightGlue metadata.

LightGlue replaces SuperGlue — no manual weight file paths needed.
"""

import argparse
import json
import logging
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import subprocess


import cv2
import numpy as np
import yaml

from orb_core import ORBLocker, SeedManager
from lightglue_verifier import LightGlueVerifier   # LightGlue drop-in

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("offload_client")

# ── protocol ──────────────────────────────────────────────────────────────────
MSG_FRAME      = 0x01
MSG_RESULT     = 0x02
MSG_PING       = 0x03
MSG_PONG       = 0x04
MSG_SEED_START = 0x05
MSG_SEED_FILE  = 0x06
MSG_SEED_DONE  = 0x07

PI_SEEDS_DIR   = '/home/admin/icarusreborn/seeds'
SEED_EXTS      = {'.jpg', '.jpeg', '.png', '.bmp'}

DEFAULT_TCP_PORT       = 5700
DEFAULT_DISCOVERY_PORT = 5701
DISCOVERY_MAGIC        = b'ORB_OFFLOAD_HERE'
DISCOVERY_ACK          = b'ORB_PI_ACK'
BEACON_INTERVAL        = 1.0

# ── config ────────────────────────────────────────────────────────────────────
DEFAULT_DET_CFG = {
    "roi_pad": 120, "lost_expand": 6, "canny_low": 40, "canny_high": 120,
    "phase_min_resp": 0.005, "pyramid_levels": 2, "template_threshold": 0.25,
    "phase_refresh_frames": 15, "orb_ratio_test": 0.75, "orb_features": 1000,
    "orb_scale": 1.15, "orb_levels": 10, "orb_min_matches": 5,
    "orb_min_inliers": 4, "solid_frames": 3, "tmpl_thresh": 0.25,
    "centred_threshold": 20, "scales": [1.0], "match_128_threshold": 0.25,
}

def load_config(path: str) -> dict:
    if not Path(path).is_file():
        log.error(f"Config not found: {path}"); sys.exit(1)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    det = cfg.setdefault('detection', {})
    for k, v in DEFAULT_DET_CFG.items():
        det.setdefault(k, v)
    return cfg

# ── TCP framing ───────────────────────────────────────────────────────────────
def recv_all(sock: socket.socket, n: int) -> bytes:
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError("connection closed by peer")
        buf += chunk
    return buf

def recv_msg(sock: socket.socket):
    hdr = recv_all(sock, 5)
    msg_type, length = struct.unpack('!BI', hdr)
    payload = recv_all(sock, length) if length else b''
    return msg_type, payload

def send_msg(sock: socket.socket, msg_type: int, payload: bytes = b''):
    sock.sendall(struct.pack('!BI', msg_type, len(payload)) + payload)


# ── seed pusher ───────────────────────────────────────────────────────────────
def push_seeds_to_pi(sock: socket.socket, ref: str):
    src = Path(ref)
    if src.is_dir():
        seed_files = sorted(p for p in src.iterdir() if p.suffix.lower() in SEED_EXTS)
    elif src.is_file():
        seed_files = [src]
    else:
        log.warning(f"[SeedPush] ref not found: {ref}"); return

    if not seed_files:
        log.warning("[SeedPush] no seed files found"); return

    log.info(f"[SeedPush] pushing {len(seed_files)} seed(s) to Pi seeds/ ...")
    send_msg(sock, MSG_SEED_START,
             json.dumps({'count': len(seed_files), 'seed_dir': PI_SEEDS_DIR}).encode())

    for i, sp in enumerate(seed_files):
        raw = sp.read_bytes()
        header = json.dumps({'filename': sp.name, 'size': len(raw), 'index': i}).encode() + b'\n'
        send_msg(sock, MSG_SEED_FILE, header + raw)
        log.info(f"[SeedPush]   [{i+1}/{len(seed_files)}] {sp.name} ({len(raw)//1024}KB)")

    send_msg(sock, MSG_SEED_DONE, b'')
    log.info(f"[SeedPush] done — {len(seed_files)} seeds sent to Pi")


# ── Beacon broadcaster ────────────────────────────────────────────────────────
class BeaconBroadcaster:
    def __init__(self, discovery_port: int = DEFAULT_DISCOVERY_PORT):
        self._port   = discovery_port
        self._pi_ip  = None
        self._found  = threading.Event()
        self._stop   = threading.Event()
        self._thread = threading.Thread(target=self._run, name='beacon', daemon=True)
        self._thread.start()

    def wait_for_pi(self, timeout: float = 120.0) -> Optional[str]:
        return self._pi_ip if self._found.wait(timeout=timeout) else None

    def stop(self):
        self._stop.set(); self._thread.join()

    def _run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('', self._port))
        sock.settimeout(0.5)
        log.info(f"[Beacon] broadcasting on UDP :{self._port} every {BEACON_INTERVAL}s ...")
        last_broadcast = 0.0
        while not self._stop.is_set() and not self._found.is_set():
            now = time.perf_counter()
            if now - last_broadcast >= BEACON_INTERVAL:
                sock.sendto(DISCOVERY_MAGIC, ('255.255.255.255', self._port))
                last_broadcast = now
            try:
                data, addr = sock.recvfrom(256)
                if data == DISCOVERY_ACK:
                    self._pi_ip = addr[0]
                    log.info(f"[Beacon] Pi ACK from {self._pi_ip}")
                    self._found.set()
            except socket.timeout:
                continue
        sock.close()


# ── Parallel multi-seed processor ─────────────────────────────────────────────
class ParallelORBProcessor:
    STATE_PRIORITY = {'LOCKED': 3, 'LOST': 2, 'SEARCHING': 1}

    def __init__(self, cfg: dict, seed_paths: list):
        self._lockers = []
        for sp in seed_paths:
            locker = ORBLocker(cfg, seed_manager=SeedManager([sp]))
            self._lockers.append((Path(sp).stem, locker))
        log.info(f"[ParallelORB] {len(self._lockers)} seeds: {[n for n,_ in self._lockers]}")
        self._lock = threading.Lock()
        self._fc   = 0

    def process_frame(self, gray: np.ndarray) -> dict:
        results = [None] * len(self._lockers)

        def _worker(idx, name, locker):
            try:
                r = locker.process_frame(gray.copy())
                r['_seed_name'] = name
                results[idx] = r
            except Exception as e:
                log.warning(f"[ParallelORB] {name} error: {e}")

        threads = [threading.Thread(target=_worker, args=(i, n, lk))
                   for i, (n, lk) in enumerate(self._lockers)]
        for t in threads: t.start()
        for t in threads: t.join()

        best = None
        for r in results:
            if r is None: continue
            if best is None:
                best = r; continue
            bp = self.STATE_PRIORITY.get(best['state'].name, 0)
            rp = self.STATE_PRIORITY.get(r['state'].name, 0)
            if rp > bp or (rp == bp and r.get('best_score', 0) > best.get('best_score', 0)):
                best = r

        if best is None:
            from orb_core import TrackState, MissionState
            best = {
                'state': TrackState.SEARCHING, 'mission_state': MissionState.SEARCHING,
                'confirmed': False, 'lock_box': None, 'centre_err': None,
                'centred': False, 'best_score': 0.0, 'orb_matches': 0,
                'orb_inliers': 0, 'search_mode': 'FULL', 'phase_used': False,
                'tmpl_score': 0.0, 'state_changed': False,
                'active_seed': None, 'seeds_remaining': 0, 'seeds_acquired': 0,
                't_ms': 0.0, 'reject_reason': None, '_seed_name': 'none',
            }

        self._fc += 1
        if self._fc % 30 == 0:
            summary = '  '.join(
                f"{n}:{r['state'].name[:3] if r else '?'}({r.get('best_score',0):.2f})"
                for (n,_), r in zip(self._lockers, results) if r
            )
            log.info(f"[ParallelORB] {summary}  → best={best.get('_seed_name','?')}")

        return best

    def draw_annotated(self, frame_bgr, result, ref_display_width=120):
        name = result.get('_seed_name')
        for n, locker in self._lockers:
            if n == name:
                return locker.draw_annotated(frame_bgr, result, ref_display_width)
        return frame_bgr


# ── Run storage ───────────────────────────────────────────────────────────────
@dataclass
class LockedFrame:
    frame_idx:   int
    timestamp:   float
    orb_score:   float
    orb_matches: int
    orb_inliers: int
    lock_box:    Optional[list]
    seed_name:   str
    lg_quality:  float   = 0.0
    lg_matches:  int     = 0
    frame_path:  str     = ''   # relative path inside run dir

class RunStore:
    """
    Writes LOCKED frames to  runs/<run_id>/frames/  as JPEGs.
    Maintains a quality ladder: a frame only survives if its LightGlue
    score strictly beats the current best.  On session end, surviving
    frames + metadata are flushed to  run_log.jsonl.

    Thread-safe.  update_lg() is called asynchronously from the verifier
    poll loop; commit() is called from the main loop at session end.
    """

    def __init__(self, run_id: str, runs_root: str = 'runs'):
        self._run_dir = Path(runs_root) / run_id
        self._frames_dir = self._run_dir / 'frames'
        self._frames_dir.mkdir(parents=True, exist_ok=True)
        self._lock       = threading.Lock()
        self._entries: dict[int, LockedFrame] = {}   # frame_idx → entry
        self._best_lg    = 0.0   # quality ladder high-water mark
        self._culled     = 0
        self._kept       = 0
        log.info(f"[RunStore] run dir: {self._run_dir}")

    # ── called from main loop when ORB hits LOCKED ───────────────────────
    def add_frame(self, frame_idx: int, bgr: np.ndarray, result: dict):
        rel = f"frames/f{frame_idx:06d}.jpg"
        abs_path = self._run_dir / rel
        cv2.imwrite(str(abs_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])

        lock_box = result.get('lock_box')
        entry = LockedFrame(
            frame_idx   = frame_idx,
            timestamp   = time.time(),
            orb_score   = float(result.get('best_score', 0.0)),
            orb_matches = int(result.get('orb_matches', 0)),
            orb_inliers = int(result.get('orb_inliers', 0)),
            lock_box    = [int(v) for v in lock_box] if lock_box else None,
            seed_name   = result.get('_seed_name', result.get('active_seed', '?')),
            frame_path  = rel,
        )
        with self._lock:
            self._entries[frame_idx] = entry

    # ── called from verifier poll — updates LG scores + applies quality ladder ─
    def update_lg(self, frame_idx: int, lg_quality: float, lg_matches: int):
        """
        Attach LightGlue score to an entry.
        Then cull all entries whose lg_quality < current best.
        Entries without an LG score yet are left alive (scored lazily).
        """
        with self._lock:
            entry = self._entries.get(frame_idx)
            if entry is None:
                return   # frame already culled or not yet added
            entry.lg_quality = lg_quality
            entry.lg_matches = lg_matches

            if lg_quality > self._best_lg:
                # New ladder rung — cull everything below
                self._best_lg = lg_quality
                to_cull = [
                    idx for idx, e in self._entries.items()
                    if e.lg_quality > 0 and e.lg_quality < lg_quality and idx != frame_idx
                ]
                for idx in to_cull:
                    e = self._entries.pop(idx)
                    # delete the JPEG to free disk
                    jp = self._run_dir / e.frame_path
                    try: jp.unlink()
                    except FileNotFoundError: pass
                    self._culled += 1
                self._kept += 1
                log.info(
                    f"[RunStore] new best LG={lg_quality:.3f} "
                    f"frame={frame_idx}  culled={len(to_cull)}  "
                    f"surviving={len(self._entries)}"
                )
            else:
                # Below or equal ladder — cull this entry immediately
                self._entries.pop(frame_idx, None)
                jp = self._run_dir / entry.frame_path
                try: jp.unlink()
                except FileNotFoundError: pass
                self._culled += 1

    def commit(self):
        """Write run_log.jsonl for all surviving entries."""
        log_path = self._run_dir / 'run_log.jsonl'
        with self._lock:
            entries = sorted(self._entries.values(), key=lambda e: e.frame_idx)
        with open(log_path, 'w') as f:
            for e in entries:
                f.write(json.dumps(asdict(e)) + '\n')
        log.info(
            f"[RunStore] committed {len(entries)} frames  "
            f"culled={self._culled}  log={log_path}"
        )
        return log_path

    @property
    def surviving(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def best_lg(self) -> float:
        with self._lock:
            return self._best_lg


# ── result serialisation ──────────────────────────────────────────────────────
def _serialise(result: dict, frame_idx: int, lg_info: dict = None) -> bytes:
    lock_box   = result.get('lock_box')
    centre_err = result.get('centre_err')
    d = {
        'frame_idx'    : frame_idx,
        'state'        : result['state'].name,
        'mission_state': result['mission_state'].name,
        'confirmed'    : bool(result.get('confirmed', False)),
        'lock_box'     : [int(v) for v in lock_box]   if lock_box   else None,
        'centre_err'   : [int(v) for v in centre_err] if centre_err else None,
        'centred'      : bool(result.get('centred', False)),
        'best_score'   : float(result.get('best_score', 0.0)),
        'orb_matches'  : int(result['orb_matches']),
        'orb_inliers'  : int(result.get('orb_inliers', 0)),
        'search_mode'  : result['search_mode'],
        'tmpl_score'   : float(result.get('tmpl_score', 0.0)),
        't_ms'         : float(result.get('t_ms', 0.0)),
        'active_seed'  : result.get('active_seed'),
        'slow_down'    : result['state'].name == 'LOCKED',
    }
    if lg_info:
        d.update(lg_info)
    return json.dumps(d).encode()


# ── main client loop ──────────────────────────────────────────────────────────
def run_client(tcp_port: int, discovery_port: int,
               ref: str, config: str, show: bool = False,
               lg_threshold: float = 0.35,
               runs_root: str = 'runs'):

    cfg = load_config(config)

    # Build seed list
    src = Path(ref)
    if src.is_dir():
        seed_files = sorted(str(p) for p in src.iterdir()
                            if p.suffix.lower() in SEED_EXTS)
        if not seed_files:
            log.error(f"No seed images found in {src}"); return
    else:
        seed_files = [str(src)]

    log.info(f"Seeds: {[Path(s).name for s in seed_files]}")

    processor    = (ParallelORBProcessor(cfg, seed_files)
                    if len(seed_files) > 1
                    else ORBLocker(cfg, seed_manager=SeedManager(seed_files)))
    primary_seed = seed_files[0]

    # ── LightGlue Verifier ────────────────────────────────────────────────
    verifier: Optional[LightGlueVerifier] = None
    if lg_threshold > 0:
        try:
            verifier = LightGlueVerifier(seed_path=primary_seed, threshold=lg_threshold)
            verifier.start()
            log.info(f"[LightGlue] verifier started (threshold={lg_threshold})")
        except Exception as e:
            log.warning(f"[LightGlue] failed to start: {e}")
            verifier = None

    # ── Run ID + storage ──────────────────────────────────────────────────
    run_id   = time.strftime('%Y%m%d_%H%M%S')
    run_store = RunStore(run_id=run_id, runs_root=runs_root)

    # ── TCP server ────────────────────────────────────────────────────────
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv_sock.bind(('0.0.0.0', tcp_port))
    srv_sock.listen(1)
    log.info(f"TCP server listening on :{tcp_port}")

    beacon = BeaconBroadcaster(discovery_port=discovery_port)
    pi_ip  = beacon.wait_for_pi(timeout=120.0)
    beacon.stop()

    if pi_ip is None:
        log.error("No Pi found — timed out"); srv_sock.close(); return

    log.info(f"Pi at {pi_ip} — waiting for TCP connect ...")
    srv_sock.settimeout(30.0)
    try:
        conn, addr = srv_sock.accept()
    except socket.timeout:
        log.error("Pi did not connect within 30s"); srv_sock.close(); return
    srv_sock.close()

    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    log.info(f"Pi connected from {addr} — session started")
    push_seeds_to_pi(conn, ref)

    frame_idx   = 0
    fps_t0      = time.perf_counter()
    fps_count   = 0
    # pending_lg: frame_idx → bgr  — frames pushed to verifier awaiting score
    pending_lg: dict[int, np.ndarray] = {}
    last_sg_ts  = 0.0

    try:
        while True:
            msg_type, payload = recv_msg(conn)

            if msg_type == MSG_PING:
                send_msg(conn, MSG_PONG); continue
            if msg_type != MSG_FRAME:
                log.warning(f"Unknown msg 0x{msg_type:02x}"); continue

            pi_frame_idx = struct.unpack('!I', payload[:4])[0]
            jpg_bytes    = payload[4:]
            frame_idx   += 1
            fps_count   += 1

            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                log.warning(f"frame {pi_frame_idx}: imdecode failed"); continue

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            # ── ORB ────────────────────────────────────────────────────────
            t0 = time.perf_counter()
            result = processor.process_frame(gray)
            if result['state'].name == 'LOCKED':
                try:
                    seed_name = result.get('_seed_name') or result.get('active_seed','unknown')
                    stem = Path(seed_name).stem if '.' in str(seed_name) else str(seed_name)
                    out_dir = Path('seed_frames') / stem / 'frames'
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / f"frame_{pi_frame_idx:06d}.jpg").write_bytes(jpg_bytes)
                except Exception:
                    pass
            proc_ms = (time.perf_counter() - t0) * 1000

            state_name = result['state'].name

            # ── When LOCKED: save frame + push to LightGlue ───────────────
            lg_info = {}
            if state_name == 'LOCKED':
                run_store.add_frame(frame_idx, bgr, result)
                if verifier is not None:
                    verifier.push_candidate(bgr)
                    pending_lg[frame_idx] = bgr   # track which frame this is

            # ── Poll verifier for completed scores ────────────────────────
            #   LightGlueVerifier.get_best() returns the best seen so far.
            #   We detect a new result by timestamp change and attribute it
            #   to the oldest pending frame (FIFO).
            if verifier is not None:
                best_lg = verifier.get_best()
                if (best_lg is not None
                        and best_lg['timestamp'] > last_sg_ts
                        and pending_lg):
                    last_sg_ts = best_lg['timestamp']
                    # Attribute score to the oldest unscored pending frame
                    oldest_idx = min(pending_lg)
                    pending_lg.pop(oldest_idx)
                    run_store.update_lg(
                        oldest_idx,
                        lg_quality = best_lg['quality'],
                        lg_matches = best_lg['match_count'],
                    )
                    lg_info = {
                        'lg_quality'    : best_lg['quality'],
                        'lg_match_count': best_lg['match_count'],
                        'lg_timestamp'  : best_lg['timestamp'],
                    }

            # ── Send result to Pi ─────────────────────────────────────────
            send_msg(conn, MSG_RESULT, _serialise(result, pi_frame_idx, lg_info))

            # ── Logging ───────────────────────────────────────────────────
            if frame_idx % 30 == 0:
                elapsed = time.perf_counter() - fps_t0
                fps     = fps_count / max(elapsed, 0.001)
                log.info(
                    f"frame={pi_frame_idx}  fps={fps:.1f}  proc={proc_ms:.1f}ms  "
                    f"state={state_name}  "
                    f"seed={result.get('_seed_name', result.get('active_seed','?'))}  "
                    f"score={result.get('best_score',0):.3f}  "
                    f"run_surviving={run_store.surviving}  "
                    f"run_best_lg={run_store.best_lg:.3f}"
                    + (f"  LG={lg_info.get('lg_quality',0):.3f}" if lg_info else "")
                )
                fps_t0 = time.perf_counter(); fps_count = 0

            if show:
                disp = processor.draw_annotated(bgr, result)
                cv2.putText(disp,
                    f"OFFLOAD f:{pi_frame_idx} {proc_ms:.0f}ms seeds={len(seed_files)}",
                    (8, disp.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1)
                if lg_info:
                    cv2.putText(disp,
                        f"LG: {lg_info['lg_quality']:.3f} ({lg_info['lg_match_count']}m) "
                        f"best={run_store.best_lg:.3f} surv={run_store.surviving}",
                        (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                cv2.imshow("ORB Offload Client", disp)
                if cv2.waitKey(1) in (ord('q'), 27): break

    except ConnectionError as e:
        log.error(f"Connection lost: {e}")
    except KeyboardInterrupt:
        log.info("Interrupted")
    finally:
        if verifier is not None:
            verifier.stop()
        conn.close()
        if show:
            cv2.destroyAllWindows()
        log_path = run_store.commit()
        log.info(f"Session ended  total_frames={frame_idx}  run_log={log_path}")
        
        log.info("Running post-mission validation...")
        subprocess.run([sys.executable, 'validate.py'], cwd=str(Path(__file__).parent))


def _parse():
    p = argparse.ArgumentParser(description="ORB offload client with LightGlue verifier")
    p.add_argument('--ref',            required=True,  help='Reference image or seed dir')
    p.add_argument('--config',         default='orb.yaml')
    p.add_argument('--port',           type=int, default=DEFAULT_TCP_PORT)
    p.add_argument('--discovery-port', type=int, default=DEFAULT_DISCOVERY_PORT)
    p.add_argument('--show',           action='store_true')
    p.add_argument('--lg-threshold',   type=float, default=0.35,
                   help='LightGlue quality threshold (0 to disable verifier)')
    p.add_argument('--runs-root',      default='runs',
                   help='Root directory for run storage')
    return p.parse_args()

if __name__ == '__main__':
    args = _parse()
    run_client(
        tcp_port       = args.port,
        discovery_port = args.discovery_port,
        ref            = args.ref,
        config         = args.config,
        show           = args.show,
        lg_threshold   = args.lg_threshold,
        runs_root      = args.runs_root,
    )
