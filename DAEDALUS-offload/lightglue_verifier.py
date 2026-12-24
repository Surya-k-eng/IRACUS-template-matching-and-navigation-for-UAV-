"""
lightglue_verifier.py
══════════════════════
Dead simple LightGlue seed verifier loop.

Logic
─────
  - Load seed.jpg once, compute its SuperPoint kpts/descriptors once.
  - Candidates come in (frames ORB pushes — here: frames where ORB is LOCKED).
  - Each candidate gets matched against the seed with LightGlue.
  - If match score >= threshold AND beats current best -> keep it.
  - Else -> kill it (discard).
  - Runs forever in a loop (thread), fed via push_candidate().

This does NOT replace ORB's real-time tracking. It's a side-loop
verifier: ORB does the fast per-frame work, and whenever it's LOCKED,
that crop gets thrown at this loop to get a second opinion using a
stronger matcher.

Changes from SuperGlue variant
───────────────────────────────
  - Uses lightglue (kornia-based) instead of SuperGlue.
  - Extractor  : SuperPoint via lightglue.SuperPoint (returns dict with
                 'keypoints', 'scores', 'descriptors' already normalised).
  - Matcher    : lightglue.LightGlue('superpoint').
  - LightGlue returns matches as (N, 2) int tensor and per-match scores.
  - No manual weight file loading — lightglue downloads/caches its own.
  - Image normalisation: LightGlue expects (H, W) float32 in [0,1] or
    (1, 1, H, W) — handled in _to_tensor().

Usage
─────
    verifier = LightGlueVerifier(seed_path="seeds/pad_01.jpg", threshold=0.35)
    verifier.start()

    verifier.push_candidate(frame_bgr)        # whenever ORB is LOCKED

    best = verifier.get_best()                # None if nothing passed threshold
    if best:
        print(best['quality'], best['match_count'])

    verifier.set_seed("seeds/pad_02.jpg")     # cheap — reuses loaded models

Dependencies
────────────
    pip install lightglue          # pulls kornia + torch automatically
    # or: pip install git+https://github.com/cvg/LightGlue
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

# LightGlue ships its own SuperPoint extractor
from lightglue import LightGlue, SuperPoint as LGSuperPoint
from lightglue.utils import rbd  # remove batch dimension helper
import importlib.util as _ilu, sys as _sys
_ns_spec = _ilu.spec_from_file_location("NanoSlam", "NanoSlam.py")
_ns = _ilu.module_from_spec(_ns_spec); _ns_spec.loader.exec_module(_ns)

log = logging.getLogger("lightglue_verifier")


@dataclass
class Candidate:
    frame: np.ndarray
    match_count: int
    quality: float
    timestamp: float = 0.0


class LightGlueVerifier:
    def __init__(self, seed_path: str, threshold: float = 0.35,
                 device: Optional[str] = None):
        """
        Parameters
        ----------
        seed_path  : path to the reference / seed image (BGR or gray).
        threshold  : minimum mean match-score to keep a candidate.
        device     : 'cuda' | 'cpu' | None (auto).
        """
        self.threshold = threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        log.info(f"LightGlueVerifier on [{str(self.device).upper()}], threshold={threshold}")

        # ── models ──────────────────────────────────────────────────────
        self.extractor = (
            LGSuperPoint(max_num_keypoints=1024)
            .eval()
            .to(self.device)
        )
        self.matcher = (
            LightGlue(features="superpoint")   # pretrained weights auto-downloaded
            .eval()
            .to(self.device)
        )

        # ── state ───────────────────────────────────────────────────────
        self.seed_path: Optional[str] = None
        self._seed_feats: Optional[dict] = None   # extracted seed features

        self._best: Optional[Candidate] = None
        self._lock = threading.Lock()
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=8)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.set_seed(seed_path)

    # ── image → tensor ───────────────────────────────────────────────────
    def _to_tensor(self, img_bgr: np.ndarray) -> torch.Tensor:
        """BGR ndarray -> (1, 1, H, W) float32 tensor in [0, 1] on device."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        return torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).to(self.device)

    # ── feature extraction ───────────────────────────────────────────────
    def _extract(self, img_or_path) -> dict:
        """Return LightGlue-style feature dict (no batch dim)."""
        if isinstance(img_or_path, (str, Path)):
            img = cv2.imread(str(img_or_path))
            if img is None:
                raise ValueError(f"Could not load: {img_or_path}")
        else:
            img = img_or_path

        tensor = self._to_tensor(img)
        with torch.no_grad():
            feats = self.extractor.extract(tensor)  # returns batched dict
        return feats   # keep batched; LightGlue.forward() expects batch dim

    # ── public API ───────────────────────────────────────────────────────
    def set_seed(self, seed_path: str):
        """
        Swap the active seed WITHOUT reloading extractor/matcher weights.
        Clears best — a candidate that beat the old seed is meaningless here.
        """
        seed_path = str(seed_path)
        feats = self._extract(seed_path)
        with self._lock:
            self._seed_feats = feats
            self.seed_path = seed_path
            self._best = None
        # drain stale candidates from the previous seed
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        n_kpts = feats['keypoints'].shape[1]   # (1, N, 2)
        log.info(f"Seed -> {Path(seed_path).name}  kpts={n_kpts}")

    def score_frame(self, frame_bgr: np.ndarray) -> Candidate:
        """Match one frame against the current seed. Pure function, no state mutation."""
        with self._lock:
            seed_feats = self._seed_feats

        frame_feats = self._extract(frame_bgr)

        with torch.no_grad():
            result = self.matcher({
                'image0': seed_feats,
                'image1': frame_feats,
            })

        # rbd removes the batch dimension from all tensors in the dict
        r = rbd(result)
        matches = r['matches']      # (M, 2) int64  — indices into kpt arrays
        scores  = r['scores']       # (M,)   float   — per-match confidence

        count = int(matches.shape[0])
        quality = float(scores.mean().item()) if count > 0 else 0.0

        return Candidate(
            frame=frame_bgr,
            match_count=count,
            quality=quality,
            timestamp=time.time(),
        )

    def push_candidate(self, frame_bgr: np.ndarray):
        """Feed a candidate frame (non-blocking, drops if queue full)."""
        try:
            self._q.put_nowait(frame_bgr.copy())
        except queue.Full:
            pass  # backed up — skip this frame, keep up with live feed

    def get_best(self) -> Optional[dict]:
        with self._lock:
            if self._best is None:
                return None
            return {
                'match_count': self._best.match_count,
                'quality':     self._best.quality,
                'frame':       self._best.frame,
                'timestamp':   self._best.timestamp,
                'seed_path':   self.seed_path,
            }

    def reset_best(self):
        """Call this when moving on to a new seed / acquisition target."""
        with self._lock:
            self._best = None

    # ── loop control ────────────────────────────────────────────────────
    def start(self):
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="lg_verifier"
        )
        self._thread.start()
        log.info("Verifier loop started")

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self):
        while not self._stop.is_set() or not self._q.empty():
            try:
                frame = self._q.get(timeout=0.5)
            except queue.Empty:
                continue

            cand = self.score_frame(frame)

            if cand.quality < self.threshold:
                log.info(f"killed — quality={cand.quality:.3f} < {self.threshold}  matches={cand.match_count}")
                continue

            with self._lock:
                if self._best is None or cand.quality > self._best.quality:
                    self._best = cand
                    stem = Path(self.seed_path).stem
                    coord = getattr(_ns, stem, None)
                    coord_str = f"  @ {coord}" if coord else ""
                    log.info(
                        f"new best — matches={cand.match_count} "
                        f"quality={cand.quality:.3f}  seed={Path(self.seed_path).name}"
                        
                    )
                    try:
                        stem = Path(self.seed_path).stem
                        out_dir = Path('seed_frames') / stem
                        out_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(out_dir / 'best.jpg'), cand.frame)
                        import json as _json
                        (out_dir / 'best.json').write_text(_json.dumps({
                            'quality': round(cand.quality, 4),
                            'match_count': cand.match_count,
                            'timestamp': cand.timestamp,
                            'seed': self.seed_path,
                        }, indent=2))
                        log.info(f"[Save] best.jpg → {out_dir}/")
                    except Exception as e:
                        log.warning(f"[Save] failed: {e}")
                    try:
                        stem = Path(self.seed_path).stem
                        out_dir = Path('seed_frames') / stem
                        out_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(out_dir / 'best.jpg'), cand.frame)
                        import json as _json
                        (out_dir / 'best.json').write_text(_json.dumps({
                            'quality': round(cand.quality, 4),
                            'match_count': cand.match_count,
                            'timestamp': cand.timestamp,
                            'seed': self.seed_path,
                            }, indent=2))
                        log.info(f"[Save] best.jpg → {out_dir}/")
                    except Exception as e:
                        log.warning(f"[Save] failed: {e}")
