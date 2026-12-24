"""
orb_core.py
═══════════
Pure algorithm module — ORB locking pipeline with multi-seed management.

Tracker engine merges the orb_live hybrid approach into the orb_core framework:

  LOCKED tracking  :  edge-template correction (primary gatekeeper)
                      + phase correlation (position refinement)
                      + BF+RANSAC ORB fallback on RECOVER
  SEARCHING        :  full-frame BF+RANSAC homography (scale invariant)
  LOST             :  expanding ROI ORB reacquire → full-frame fallback
  Solid gate       :  SOLID_FRAMES confirmations before LOCKED is entered

Lock security layers (all must pass before counting toward solid_frames)
------------------------------------------------------------------------
  1. RANSAC inliers      >= min_inliers         (geometric consistency)
  2. Mean descriptor dist < desc_dist_thresh     (visual identity check)
  3. Inlier ratio        >= inlier_ratio_thresh  (match quality gate)
  4. Scale plausibility    0.2 – 5.0x            (physically impossible = reject)

States
------
  TrackState.SEARCHING  — hunting for active_seed, full-frame BF+RANSAC ORB
  TrackState.LOCKED     — phase + edge-template tracking
  TrackState.LOST       — expanding ROI reacquire
  MissionState.ACQUIRE  — ORB locked; centering + confirming + logging
  MissionState.YAWN     — all seeds found; slow circle hover, wait for manual

NO PDF. NO CLI. NO config file parsing.
"""

import logging
import math
import os
import socket
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger("orb_core")


# ─────────────────────────────────────────────────────────────────────────────
# States
# ─────────────────────────────────────────────────────────────────────────────

class TrackState(Enum):
    SEARCHING = auto()
    LOCKED    = auto()
    LOST      = auto()


class MissionState(Enum):
    SEARCHING = auto()
    ACQUIRE   = auto()
    YAWN      = auto()


# ─────────────────────────────────────────────────────────────────────────────
# Seed manager
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AcquiredSeed:
    seed_path   : str
    vo_coords   : tuple
    hd_image    : np.ndarray
    match_score : float
    timestamp   : float = field(default_factory=time.time)


class SeedManager:
    def __init__(self, seed_paths: List[str]):
        self._remaining: List[str]             = list(seed_paths)
        self.acquired_list: List[AcquiredSeed] = []

    def active_seed(self) -> Optional[str]:
        return self._remaining[0] if self._remaining else None

    def remaining_count(self) -> int:
        return len(self._remaining)

    def all_done(self) -> bool:
        return len(self._remaining) == 0

    def mark_acquired(self, seed_path: str, vo_coords: tuple,
                      hd_image: np.ndarray, match_score: float):
        if self._remaining and self._remaining[0] == seed_path:
            self._remaining.pop(0)
        self.acquired_list.append(AcquiredSeed(
            seed_path=seed_path, vo_coords=vo_coords,
            hd_image=hd_image, match_score=match_score,
        ))
        log.info(f"Seed acquired: {Path(seed_path).stem}  "
                 f"coords={vo_coords}  score={match_score:.3f}  "
                 f"remaining={len(self._remaining)}")

    def peek_all_remaining(self) -> List[str]:
        return list(self._remaining)


# ─────────────────────────────────────────────────────────────────────────────
# Tracking context
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrackContext:
    state:           TrackState           = TrackState.SEARCHING
    last_bbox:       Optional[Tuple]      = None
    lost_count:      int                  = 0
    solid_count:     int                  = 0
    confirmed_count: int                  = 0
    phase_ref:       Optional[np.ndarray] = None
    phase_center:    Optional[Tuple]      = None
    edge_tmpl:       Optional[np.ndarray] = None
    edge_tmpl_orig:  Optional[Tuple]      = None


# ─────────────────────────────────────────────────────────────────────────────
# ORB match — BF + RANSAC + 4-layer security gate
# ─────────────────────────────────────────────────────────────────────────────

def _orb_match_homography(kp_ref, des_ref,
                           gray_crop,
                           orb: cv2.ORB,
                           crop_h: int, crop_w: int,
                           ref_h:  int, ref_w:  int,
                           ratio_test:        float = 0.75,
                           min_matches:       int   = 5,
                           min_inliers:       int   = 4,
                           desc_dist_thresh:  float = 80.0,
                           inlier_ratio_thresh: float = 0.35,
                           scale_min:         float = 0.2,
                           scale_max:         float = 5.0):
    """
    ORB + BF knnMatch + RANSAC homography with 4-layer security gate.

    Gate layers (ALL must pass):
      1. RANSAC inliers      >= min_inliers
      2. Mean inlier desc dist < desc_dist_thresh   (visual identity)
      3. Inlier ratio        >= inlier_ratio_thresh  (match quality)
      4. Scale               in [scale_min, scale_max] (physical plausibility)

    Returns (n_matches, n_inliers, confirmed, bbox | None, reject_reason | None)
    bbox is (x1,y1,x2,y2) in gray_crop local coords.
    """
    kp_f, des_f = orb.detectAndCompute(gray_crop, None)
    if des_f is None or len(des_f) < 2:
        return 0, 0, False, None, "no_kp"

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        raw = bf.knnMatch(des_ref, des_f, k=2)
    except Exception:
        return 0, 0, False, None, "knn_fail"

    good = [m for pair in raw if len(pair) == 2
            for m, n in [pair] if m.distance < ratio_test * n.distance]

    if len(good) < max(min_matches, 4):
        return len(good), 0, False, None, "few_matches"

    src = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp_f[m.trainIdx].pt   for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return len(good), 0, False, None, "no_homography"

    inliers = int(mask.sum())

    # ── Layer 1: inlier count ─────────────────────────────────────────────────
    if inliers < min_inliers:
        return len(good), inliers, False, None, f"inliers_{inliers}<{min_inliers}"

    inlier_mask = mask.ravel().astype(bool)
    good_inliers = [good[i] for i in range(len(good)) if inlier_mask[i]]

    # ── Layer 2: mean descriptor distance (visual identity) ───────────────────
    mean_dist = float(np.mean([m.distance for m in good_inliers]))
    if mean_dist > desc_dist_thresh:
        log.debug(f"[gate] desc_dist {mean_dist:.1f} > {desc_dist_thresh} — rejected")
        return len(good), inliers, False, None, f"desc_dist_{mean_dist:.0f}"

    # ── Layer 3: inlier ratio (match quality) ─────────────────────────────────
    inlier_ratio = inliers / max(1, len(good))
    if inlier_ratio < inlier_ratio_thresh:
        log.debug(f"[gate] inlier_ratio {inlier_ratio:.2f} < {inlier_ratio_thresh} — rejected")
        return len(good), inliers, False, None, f"inlier_ratio_{inlier_ratio:.2f}"

    # ── Layer 4: scale plausibility ───────────────────────────────────────────
    src_in = src.reshape(-1, 2)[inlier_mask]
    dst_in = dst.reshape(-1, 2)[inlier_mask]
    if len(src_in) < 2:
        return len(good), inliers, False, None, "too_few_inliers"

    try:
        n      = len(src_in)
        ratios = []
        for i in range(n):
            d_src = np.linalg.norm(src_in[i + 1:] - src_in[i], axis=1)
            d_dst = np.linalg.norm(dst_in[i + 1:] - dst_in[i], axis=1)
            valid = d_src > 1e-3
            if np.any(valid):
                ratios.extend((d_dst[valid] / d_src[valid]).tolist())

        if not ratios:
            return len(good), inliers, False, None, "no_scale_ratios"

        scale = float(np.clip(np.median(ratios), 0.01, 100.0))

        if scale < scale_min or scale > scale_max:
            log.debug(f"[gate] scale {scale:.2f} out of [{scale_min},{scale_max}] — rejected")
            return len(good), inliers, False, None, f"scale_{scale:.2f}"

        # All 4 gates passed — compute bounding box
        centre_ref  = np.float32([[ref_w / 2.0, ref_h / 2.0]]).reshape(-1, 1, 2)
        centre_proj = cv2.perspectiveTransform(centre_ref, H).reshape(2)
        ccx, ccy    = centre_proj

        bw = ref_w * scale
        bh = ref_h * scale
        x1 = int(round(ccx - bw / 2)); y1 = int(round(ccy - bh / 2))
        x2 = int(round(ccx + bw / 2)); y2 = int(round(ccy + bh / 2))
        x1 = max(0, x1);     y1 = max(0, y1)
        x2 = min(crop_w, x2); y2 = min(crop_h, y2)
        if x2 <= x1 or y2 <= y1:
            return len(good), inliers, False, None, "degenerate_bbox"

        log.debug(f"[gate] PASS  inliers={inliers}  dist={mean_dist:.1f}  "
                  f"ratio={inlier_ratio:.2f}  scale={scale:.2f}")
        return len(good), inliers, True, (x1, y1, x2, y2), None

    except Exception as e:
        return len(good), inliers, False, None, f"exception_{e}"


# ─────────────────────────────────────────────────────────────────────────────
# Phase correlation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_phase_ref(frame_gray, bbox, roi_pad, fh, fw):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2; cy = (y1 + y2) // 2
    rx1 = max(0, cx - roi_pad); ry1 = max(0, cy - roi_pad)
    rx2 = min(fw, cx + roi_pad); ry2 = min(fh, cy + roi_pad)
    patch  = frame_gray[ry1:ry2, rx1:rx2]
    target = roi_pad * 2
    ph, pw = patch.shape
    if ph < target or pw < target:
        padded = np.zeros((target, target), dtype=np.uint8)
        padded[:ph, :pw] = patch
        patch = padded
    return np.float32(patch), (cx, cy)


def _roi_from_bbox(bbox, roi_pad, fh, fw):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2; cy = (y1 + y2) // 2
    return (max(0, cx - roi_pad), max(0, cy - roi_pad),
            min(fw, cx + roi_pad), min(fh, cy + roi_pad))


# ─────────────────────────────────────────────────────────────────────────────
# Edge template helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_edge_template(frame_gray, bbox, fh, fw, canny_lo, canny_hi, pad=10):
    x1, y1, x2, y2 = bbox
    cx1 = max(0, x1 - pad); cy1 = max(0, y1 - pad)
    cx2 = min(fw, x2 + pad); cy2 = min(fh, y2 + pad)
    crop  = frame_gray[cy1:cy2, cx1:cx2]
    edges = cv2.Canny(crop, canny_lo, canny_hi)
    return edges, (cx1, cy1)


def _template_correct(frame_gray, edge_tmpl, last_bbox,
                       fh, fw, roi_pad, canny_lo, canny_hi, tmpl_thresh):
    th, tw = edge_tmpl.shape
    bw = last_bbox[2] - last_bbox[0]
    bh = last_bbox[3] - last_bbox[1]
    cx = (last_bbox[0] + last_bbox[2]) // 2
    cy = (last_bbox[1] + last_bbox[3]) // 2
    sx1 = max(0, cx - roi_pad); sy1 = max(0, cy - roi_pad)
    sx2 = min(fw, cx + roi_pad); sy2 = min(fh, cy + roi_pad)
    search = frame_gray[sy1:sy2, sx1:sx2]
    if search.shape[0] < th or search.shape[1] < tw:
        return None, 0.0
    search_edges = cv2.Canny(search, canny_lo, canny_hi)
    res = cv2.matchTemplate(search_edges, edge_tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if score < tmpl_thresh:
        return None, score
    match_cx = loc[0] + sx1 + tw // 2
    match_cy = loc[1] + sy1 + th // 2
    x1 = max(0,  match_cx - bw // 2); y1 = max(0,  match_cy - bh // 2)
    x2 = min(fw, match_cx + bw // 2); y2 = min(fh, match_cy + bh // 2)
    return (x1, y1, x2, y2), score


# ─────────────────────────────────────────────────────────────────────────────
# Pyramid templates
# ─────────────────────────────────────────────────────────────────────────────

def build_pyramid_templates(ref_gray, scales, canny_low, canny_high, levels):
    templates = []
    for s in scales:
        h = int(ref_gray.shape[0] * s); w = int(ref_gray.shape[1] * s)
        if h < 8 or w < 8: continue
        scaled     = cv2.resize(ref_gray, (w, h))
        edges_full = cv2.Canny(scaled, canny_low, canny_high)
        prev = edges_full.copy(); pyr = [prev]
        for _ in range(levels):
            prev = cv2.pyrDown(prev); pyr.append(prev)
        templates.append((s, edges_full,
                          pyr[1] if len(pyr) > 1 else edges_full,
                          pyr[2] if len(pyr) > 2 else pyr[-1]))
    return templates


# ─────────────────────────────────────────────────────────────────────────────
# 128×128 seed matcher
# ─────────────────────────────────────────────────────────────────────────────

def match_128(hd_frame: np.ndarray, seed_path: str) -> float:
    seed_bgr = cv2.imread(seed_path)
    if seed_bgr is None:
        log.warning(f"match_128: cannot read seed {seed_path}"); return 0.0
    frame_128 = cv2.resize(hd_frame, (128, 128))
    seed_128  = cv2.resize(seed_bgr,  (128, 128))
    frame_g   = cv2.cvtColor(frame_128, cv2.COLOR_BGR2GRAY).astype(np.float32)
    seed_g    = cv2.cvtColor(seed_128,  cv2.COLOR_BGR2GRAY).astype(np.float32)
    result    = cv2.matchTemplate(frame_g, seed_g, cv2.TM_CCOEFF_NORMED)
    return float(np.clip(result[0][0], 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# YAWN velocity
# ─────────────────────────────────────────────────────────────────────────────

def yawn_velocity(t: float, radius_m: float = 0.3, period_s: float = 8.0):
    omega = 2.0 * math.pi / period_s
    return round(radius_m * omega * math.cos(omega * t), 4), \
           round(radius_m * omega * math.sin(omega * t), 4), 0.0


# ─────────────────────────────────────────────────────────────────────────────
# MJPEG stream
# ─────────────────────────────────────────────────────────────────────────────

def _local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close()
        return ip
    except Exception: return "127.0.0.1"


class _MJPEGHandler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/":
            html = (b"<!DOCTYPE html><html><head><title>ORB</title>"
                    b"<style>body{background:#111;display:flex;align-items:center;"
                    b"justify-content:center;height:100vh;margin:0}"
                    b"img{max-width:100%}</style></head>"
                    b"<body><img src='/stream'/></body></html>")
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers(); self.wfile.write(html)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with self.server._lock: f = self.server._frame
                    if f is None: time.sleep(0.05); continue
                    ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, self.server._quality])
                    if not ok: continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                                     + buf.tobytes() + b"\r\n")
                    self.wfile.flush(); time.sleep(0.033)
            except (BrokenPipeError, ConnectionResetError): pass
        else: self.send_error(404)


class _ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    def __init__(self, addr, handler, quality=60):
        super().__init__(addr, handler)
        self._frame = None; self._lock = threading.Lock(); self._quality = quality


class MJPEGStream:
    def __init__(self, port=5800, quality=60):
        self._srv = _ThreadedHTTPServer(("0.0.0.0", port), _MJPEGHandler, quality)
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        log.info(f"MJPEG stream: http://{_local_ip()}:{port}")
    def push(self, frame_bgr):
        with self._srv._lock: self._srv._frame = frame_bgr


# ─────────────────────────────────────────────────────────────────────────────
# ORBLocker
# ─────────────────────────────────────────────────────────────────────────────

class ORBLocker:
    """
    4-layer security gate on every ORB match:
      1. RANSAC inliers >= min_inliers
      2. Mean descriptor distance < desc_dist_thresh  (visual identity)
      3. Inlier ratio >= inlier_ratio_thresh          (match quality)
      4. Scale in [scale_min, scale_max]              (physical plausibility)

    All 4 must pass before counting toward solid_frames gate.
    """

    def __init__(self, cfg: dict, seed_manager: SeedManager):
        self.cfg          = cfg
        self._det         = cfg.get('detection', cfg)
        self.seed_manager = seed_manager
        self.track        = TrackContext()
        self.mission      = MissionState.SEARCHING
        self._stream      = None
        self._last_reject = None   # last rejection reason, for debugging
        self._load_active_seed()

    def start_stream(self, port=5800, quality=60):
        self._stream = MJPEGStream(port=port, quality=quality)

    def push_stream_frame(self, frame_bgr):
        if self._stream: self._stream.push(frame_bgr)

    def _load_active_seed(self):
        seed_path = self.seed_manager.active_seed()
        if seed_path is None:
            log.info("No seeds remaining — YAWN")
            self.mission = MissionState.YAWN
            self.ref_bgr = self.ref_gray = self.des_ref = None
            self.kp_ref = []; self.pyramid_templates = []
            self.ref_h = self.ref_w = 0
            return
        ref_bgr = cv2.imread(seed_path)
        if ref_bgr is None:
            raise FileNotFoundError(f"Seed not found: {seed_path}")
        self.ref_bgr  = ref_bgr
        self.ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        self.ref_h, self.ref_w = self.ref_gray.shape
        det = self._det
        orb_ref = cv2.ORB_create(
            nfeatures  = det.get('orb_features', 1000),
            scaleFactor= det.get('orb_scale',    1.15),
            nlevels    = det.get('orb_levels',    10),
        )
        self.kp_ref, self.des_ref = orb_ref.detectAndCompute(self.ref_gray, None)
        if self.des_ref is None or len(self.des_ref) == 0:
            raise ValueError(f"No ORB features in seed: {seed_path}")
        self.pyramid_templates = build_pyramid_templates(
            self.ref_gray,
            det.get('scales',        [1.0]),
            det.get('canny_low',      50),
            det.get('canny_high',    150),
            det.get('pyramid_levels',  2),
        )
        self.track   = TrackContext()
        self.mission = MissionState.SEARCHING
        log.info(f"Seed loaded: {Path(seed_path).stem}  kp={len(self.kp_ref)}  "
                 f"remaining={self.seed_manager.remaining_count()}")

    def _run_orb(self, frame_gray, fh, fw, orb_obj, det, crop_offset=(0,0)):
        """Run ORB match with 4-layer gate. Returns (m, i, confirmed, box, reason)."""
        ox, oy = crop_offset
        m, i, confirmed, box, reason = _orb_match_homography(
            self.kp_ref, self.des_ref,
            frame_gray, orb_obj,
            fh, fw, self.ref_h, self.ref_w,
            ratio_test          = det.get('orb_ratio_test',       0.75),
            min_matches         = det.get('orb_min_matches',         5),
            min_inliers         = det.get('orb_min_inliers',         4),
            desc_dist_thresh    = det.get('desc_dist_thresh',      80.0),
            inlier_ratio_thresh = det.get('inlier_ratio_thresh',   0.35),
            scale_min           = det.get('scale_min',              0.2),
            scale_max           = det.get('scale_max',              5.0),
        )
        if confirmed and box and (ox or oy):
            bx1, by1, bx2, by2 = box
            box = (bx1 + ox, by1 + oy, bx2 + ox, by2 + oy)
        if reason:
            self._last_reject = reason
        return m, i, confirmed, box, reason

    def process_frame(self, frame_gray: np.ndarray,
                      hint_box: Optional[tuple] = None) -> dict:
        t_start = time.perf_counter()

        if self.mission == MissionState.YAWN:
            return self._yawn_result()

        det = self._det
        fh, fw = frame_gray.shape

        roi_pad          = det.get('roi_pad',             120)
        lost_expand      = det.get('lost_expand',           6)
        solid_frames     = det.get('solid_frames',          3)
        phase_min_resp   = det.get('phase_min_resp',     0.005)
        canny_lo         = det.get('canny_low',            40)
        canny_hi         = det.get('canny_high',          120)
        tmpl_thresh      = det.get('tmpl_thresh',         0.25)
        centred_threshold= det.get('centred_threshold',    20)
        orb_features     = det.get('orb_features',       1000)
        orb_scale        = det.get('orb_scale',           1.15)
        orb_levels       = det.get('orb_levels',           10)

        track   = self.track
        orb_obj = cv2.ORB_create(nfeatures=orb_features,
                                  scaleFactor=orb_scale, nlevels=orb_levels)

        confirmed = False; lock_box = None
        orb_matches = 0;   orb_inliers = 0
        mode = "FULL";     phase_used = False
        tmpl_score = 0.0;  best_score = 0.0
        state_changed = False

        # ── LOCKED ────────────────────────────────────────────────────────────
        if (track.state == TrackState.LOCKED and
                track.last_bbox is not None and
                track.phase_ref is not None):

            mode = "PHASE"
            sx1, sy1, sx2, sy2 = _roi_from_bbox(track.last_bbox, roi_pad, fh, fw)
            roi = frame_gray[sy1:sy2, sx1:sx2]

            phase_box = None
            if (roi.shape[0] >= track.phase_ref.shape[0] and
                    roi.shape[1] >= track.phase_ref.shape[1]):
                pf = np.float32(cv2.resize(roi, (track.phase_ref.shape[1],
                                                  track.phase_ref.shape[0])))
                (dx, dy), resp = cv2.phaseCorrelate(track.phase_ref, pf)
                if resp >= phase_min_resp:
                    pcx, pcy = track.phase_center
                    bw = track.last_bbox[2] - track.last_bbox[0]
                    bh = track.last_bbox[3] - track.last_bbox[1]
                    ncx = int(np.clip(pcx + dx, bw//2, fw - bw//2))
                    ncy = int(np.clip(pcy + dy, bh//2, fh - bh//2))
                    phase_box  = (ncx - bw//2, ncy - bh//2,
                                  ncx + bw//2, ncy + bh//2)
                    phase_used = True

            if track.edge_tmpl is not None:
                corr_box, tmpl_score = _template_correct(
                    frame_gray, track.edge_tmpl, track.last_bbox,
                    fh, fw, roi_pad, canny_lo, canny_hi, tmpl_thresh)
                if corr_box is not None:
                    lock_box   = corr_box; confirmed = True
                    best_score = tmpl_score
                    mode       = "TMPL+PHASE" if phase_box else "TMPL"
                    orb_matches = det.get('orb_min_matches', 5)
                    orb_inliers = det.get('orb_min_inliers', 4)
                else:
                    mode = "RECOVER"; confirmed = False
            elif phase_box is not None:
                lock_box = phase_box; confirmed = True; best_score = 0.5
            else:
                mode = "RECOVER"

            if not confirmed:
                mode = "RECOVER"
                m, i, confirmed, box, _ = self._run_orb(frame_gray, fh, fw, orb_obj, det)
                orb_matches = m; orb_inliers = i
                if confirmed and box:
                    lock_box = box; best_score = i / max(1, m)

        # ── LOST ──────────────────────────────────────────────────────────────
        elif track.state == TrackState.LOST:
            if track.last_bbox is not None and track.lost_count < lost_expand:
                mode = "EXPAND"; track.lost_count += 1
                expand = roi_pad * (1 + track.lost_count)
                cx = (track.last_bbox[0] + track.last_bbox[2]) // 2
                cy = (track.last_bbox[1] + track.last_bbox[3]) // 2
                ex1 = max(0, cx-expand); ey1 = max(0, cy-expand)
                ex2 = min(fw, cx+expand); ey2 = min(fh, cy+expand)
                crop = frame_gray[ey1:ey2, ex1:ex2]
                ch, cw = crop.shape
                m, i, confirmed, box, _ = self._run_orb(crop, ch, cw, orb_obj, det,
                                                         crop_offset=(ex1, ey1))
                orb_matches = m; orb_inliers = i
                if confirmed and box:
                    lock_box = box; best_score = i / max(1, m)
            else:
                track.state = TrackState.SEARCHING; mode = "FULL"
                m, i, confirmed, lock_box, _ = self._run_orb(frame_gray, fh, fw, orb_obj, det)
                orb_matches = m; orb_inliers = i
                if confirmed and lock_box:
                    best_score = i / max(1, m)

        # ── SEARCHING ─────────────────────────────────────────────────────────
        else:
            if hint_box is not None:
                hx, hy, hw, hh = hint_box
                cx = hx + hw//2; cy = hy + hh//2
                pad = max(hw, hh)//2 + roi_pad
                ex1 = max(0, cx-pad); ey1 = max(0, cy-pad)
                ex2 = min(fw, cx+pad); ey2 = min(fh, cy+pad)
                crop = frame_gray[ey1:ey2, ex1:ex2]
                ch, cw = crop.shape; mode = "HINT"
                m, i, confirmed, box, _ = self._run_orb(crop, ch, cw, orb_obj, det,
                                                         crop_offset=(ex1, ey1))
                orb_matches = m; orb_inliers = i
                if confirmed and box:
                    lock_box = box; best_score = i / max(1, m)
            else:
                mode = "FULL"
                m, i, confirmed, lock_box, _ = self._run_orb(frame_gray, fh, fw, orb_obj, det)
                orb_matches = m; orb_inliers = i
                if confirmed and lock_box:
                    best_score = i / max(1, m)

        # ── State transitions ─────────────────────────────────────────────────
        if confirmed and lock_box:
            track.last_bbox = lock_box; track.lost_count = 0
            track.solid_count += 1;     track.confirmed_count += 1
            if track.state != TrackState.LOCKED:
                if track.solid_count >= solid_frames:
                    track.state = TrackState.LOCKED; state_changed = True
                    track.phase_ref, track.phase_center = _build_phase_ref(
                        frame_gray, lock_box, roi_pad, fh, fw)
                    track.edge_tmpl, track.edge_tmpl_orig = _build_edge_template(
                        frame_gray, lock_box, fh, fw, canny_lo, canny_hi)
                    log.info(f"LOCKED — seed={self.seed_manager.active_seed()}  "
                             f"bbox={lock_box}  solid={track.solid_count}")
            else:
                track.phase_ref, track.phase_center = _build_phase_ref(
                    frame_gray, lock_box, roi_pad, fh, fw)
                # template NOT refreshed — original lock-time template held
        else:
            track.solid_count = 0
            if track.state == TrackState.LOCKED:
                track.state = TrackState.LOST; track.lost_count = 0
                state_changed = True
                log.info("LOST — entering expanding ROI reacquire")

        if (confirmed and track.state == TrackState.LOCKED and
                self.mission == MissionState.SEARCHING):
            self.mission = MissionState.ACQUIRE; state_changed = True
            log.info(f"ACQUIRE — seed={self.seed_manager.active_seed()}  "
                     f"score={best_score:.3f}  matches={orb_matches}")

        centre_err = None; centred = False
        if lock_box is not None:
            bx1, by1, bx2, by2 = lock_box
            bcx = (bx1+bx2)//2; bcy = (by1+by2)//2
            err_x = bcx - fw//2; err_y = bcy - fh//2
            centre_err = (err_x, err_y)
            centred = (abs(err_x) < centred_threshold and
                       abs(err_y) < centred_threshold)

        t_ms = (time.perf_counter() - t_start) * 1000
        return {
            'state'          : track.state,
            'mission_state'  : self.mission,
            'confirmed'      : confirmed,
            'lock_box'       : lock_box,
            'centre_err'     : centre_err,
            'centred'        : centred,
            'best_score'     : round(best_score, 3),
            'orb_matches'    : orb_matches,
            'orb_inliers'    : orb_inliers,
            'search_mode'    : mode,
            'phase_used'     : phase_used,
            'tmpl_score'     : round(tmpl_score, 3),
            'state_changed'  : state_changed,
            'active_seed'    : self.seed_manager.active_seed(),
            'seeds_remaining': self.seed_manager.remaining_count(),
            'seeds_acquired' : len(self.seed_manager.acquired_list),
            't_ms'           : round(t_ms, 2),
            'reject_reason'  : self._last_reject,
        }

    def acquire(self, gray_frame, hd_frame, vo_coords):
        seed_path       = self.seed_manager.active_seed()
        match_threshold = self._det.get('match_128_threshold', 0.25)
        if seed_path is None:
            return {'acquired': False, 'match_score': 0.0, 'seed_path': None,
                    'vo_coords': vo_coords, 'seeds_remaining': 0,
                    'mission_state': MissionState.YAWN}
        match_score = match_128(hd_frame, seed_path)
        log.info(f"acquire() seed={Path(seed_path).stem}  "
                 f"score={match_score:.3f}  thresh={match_threshold}")
        acquired = match_score >= match_threshold
        if acquired:
            self.seed_manager.mark_acquired(seed_path, vo_coords,
                                            hd_frame.copy(), match_score)
            self._load_active_seed()
        else:
            log.info(f"  match failed — back to SEARCHING")
            self.track = TrackContext(); self.mission = MissionState.SEARCHING
        return {'acquired': acquired, 'match_score': match_score,
                'seed_path': seed_path, 'vo_coords': vo_coords,
                'seeds_remaining': self.seed_manager.remaining_count(),
                'mission_state': self.mission}

    def reset(self):
        self._load_active_seed()

    def draw_annotated(self, frame_bgr, result, ref_display_width=120):
        disp   = frame_bgr.copy()
        fh, fw = disp.shape[:2]
        state_col = {
            TrackState.SEARCHING: (0, 165, 255),
            TrackState.LOCKED:    (0, 255,   0),
            TrackState.LOST:      (0,   0, 255),
        }.get(result['state'], (200, 200, 200))
        mission_col = {
            MissionState.SEARCHING: (0, 165, 255),
            MissionState.ACQUIRE:   (0, 255,   0),
            MissionState.YAWN:      (255, 200, 0),
        }.get(result['mission_state'], (200, 200, 200))

        if self.ref_bgr is not None:
            rw = ref_display_width
            rh = int(rw * self.ref_bgr.shape[0] / self.ref_bgr.shape[1])
            ref_small = cv2.resize(self.ref_bgr, (rw, rh))
            xoff = fw - rw - 10
            if xoff >= 0 and rh <= fh:
                disp[10:10+rh, xoff:xoff+rw] = ref_small
                cv2.rectangle(disp, (xoff, 10), (xoff+rw, 10+rh), (200,200,200), 1)

        if result['lock_box'] is not None:
            rx1, ry1, rx2, ry2 = result['lock_box']
            cv2.rectangle(disp, (rx1,ry1), (rx2,ry2), state_col, 2)
            bcx = (rx1+rx2)//2; bcy = (ry1+ry2)//2
            cv2.drawMarker(disp, (bcx,bcy), state_col, cv2.MARKER_CROSS, 20, 2)
            cv2.line(disp, (fw//2, fh//2), (bcx,bcy), (200,200,0), 1)
            if result['centred']:
                cv2.putText(disp, "CENTRED", (rx1, max(0,ry1-8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        seed_name = Path(result['active_seed']).stem if result['active_seed'] else 'DONE'
        cv2.putText(disp,
            f"State:{result['state'].name}  Mission:{result['mission_state'].name}  "
            f"Mode:{result['search_mode']}",
            (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, mission_col, 2)
        cv2.putText(disp,
            f"seed:{seed_name}  {result['seeds_acquired']}/"
            f"{result['seeds_acquired']+result['seeds_remaining']} found  "
            f"score:{result['best_score']:.3f}  tmpl:{result['tmpl_score']:.2f}",
            (10,58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)
        cv2.putText(disp,
            f"M:{result['orb_matches']}  I:{result['orb_inliers']}  "
            f"phase:{result['phase_used']}  t:{result['t_ms']:.1f}ms",
            (10,82), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180,180,180), 1)
        if result['centre_err']:
            ex, ey = result['centre_err']
            cv2.putText(disp, f"err_x:{ex:+d}px  err_y:{ey:+d}px",
                        (10,104), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,100), 1)
        # Show reject reason when searching (helps tuning)
        if result.get('reject_reason') and result['state'] == TrackState.SEARCHING:
            cv2.putText(disp, f"reject:{result['reject_reason']}",
                        (10,124), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,100,255), 1)
        if result['mission_state'] == MissionState.YAWN:
            cv2.putText(disp, "ALL TARGETS ACQUIRED — YAWN",
                        (fw//2-180, fh//2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255,200,0), 2)
        cv2.putText(disp, "q=quit  r=reset",
                    (10, fh-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150,150,150), 1)
        return disp

    def _yawn_result(self):
        return {
            'state': TrackState.SEARCHING, 'mission_state': MissionState.YAWN,
            'confirmed': False, 'lock_box': None, 'centre_err': None,
            'centred': False, 'best_score': 0.0, 'orb_matches': 0,
            'orb_inliers': 0, 'search_mode': 'YAWN', 'phase_used': False,
            'tmpl_score': 0.0, 'state_changed': False, 'active_seed': None,
            'seeds_remaining': 0, 'seeds_acquired': len(self.seed_manager.acquired_list),
            't_ms': 0.0, 'reject_reason': None,
        }	 