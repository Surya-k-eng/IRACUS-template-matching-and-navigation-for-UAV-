#!/usr/bin/env python3
"""
orb_core2.py
════════════
ORB locking pipeline that processes a video file (MP4/AVI) as input.

Same algorithm as orb_core.py, but with a video‑file driver.
Usage:
    python orb_core2.py --video <input.mp4> --seeds <seed_dir> [--output out.mp4] [--show] [--save-locked-dir <dir>]
"""

import argparse
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger("orb_core2")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ─────────────────────────────────────────────────────────────────────────────
# States (unchanged from orb_core)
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
# Seed manager (unchanged)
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
# Tracking context (unchanged)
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
# ORB match – BF + RANSAC + 4‑layer security gate (unchanged)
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
    """Return (n_matches, n_inliers, confirmed, bbox, reject_reason)."""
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

    if inliers < min_inliers:
        return len(good), inliers, False, None, f"inliers_{inliers}<{min_inliers}"

    inlier_mask = mask.ravel().astype(bool)
    good_inliers = [good[i] for i in range(len(good)) if inlier_mask[i]]

    mean_dist = float(np.mean([m.distance for m in good_inliers]))
    if mean_dist > desc_dist_thresh:
        return len(good), inliers, False, None, f"desc_dist_{mean_dist:.0f}"

    inlier_ratio = inliers / max(1, len(good))
    if inlier_ratio < inlier_ratio_thresh:
        return len(good), inliers, False, None, f"inlier_ratio_{inlier_ratio:.2f}"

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
            return len(good), inliers, False, None, f"scale_{scale:.2f}"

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

        return len(good), inliers, True, (x1, y1, x2, y2), None

    except Exception as e:
        return len(good), inliers, False, None, f"exception_{e}"


# ─────────────────────────────────────────────────────────────────────────────
# Phase correlation helpers (unchanged)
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
# Edge template helpers (unchanged)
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
# Pyramid templates (unchanged)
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
# 128×128 seed matcher (unchanged)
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
# YAWN velocity (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def yawn_velocity(t: float, radius_m: float = 0.3, period_s: float = 8.0):
    omega = 2.0 * math.pi / period_s
    return round(radius_m * omega * math.cos(omega * t), 4), \
           round(radius_m * omega * math.sin(omega * t), 4), 0.0


# ─────────────────────────────────────────────────────────────────────────────
# ORBLocker (with video processing added)
# ─────────────────────────────────────────────────────────────────────────────

class ORBLocker:
    """
    4‑layer security gate ORB tracker. Extended with process_video().
    """

    def __init__(self, cfg: dict, seed_manager: SeedManager):
        self.cfg          = cfg
        self._det         = cfg.get('detection', cfg)
        self.seed_manager = seed_manager
        self.track        = TrackContext()
        self.mission      = MissionState.SEARCHING
        self._last_reject = None
        self._load_active_seed()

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
        """Process a single grayscale frame. Returns dict with tracking info."""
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
            bcx = (bx1 + bx2) // 2
            bcy = (by1 + by2) // 2
            centre_err = (bcx - fw//2, bcy - fh//2)
            centred = (abs(centre_err[0]) < centred_threshold and
                       abs(centre_err[1]) < centred_threshold)

            if centred and self.mission == MissionState.ACQUIRE:
                # Acquire seed: use 128‑match score
                seed_path = self.seed_manager.active_seed()
                if seed_path is not None:
                    # Grab HD frame (we have only grayscale; but we can use BGR from outside)
                    # We'll pass BGR from caller, but here we just note.
                    pass

        processing_time = (time.perf_counter() - t_start) * 1000

        return {
            "confirmed": confirmed,
            "bbox": lock_box,
            "state": track.state,
            "mission": self.mission,
            "solid_count": track.solid_count,
            "lost_count": track.lost_count,
            "mode": mode,
            "orb_matches": orb_matches,
            "orb_inliers": orb_inliers,
            "best_score": best_score,
            "centre_err": centre_err,
            "centred": centred,
            "processing_ms": processing_time,
            "state_changed": state_changed,
            "phase_used": phase_used,
            "tmpl_score": tmpl_score,
            "last_reject": self._last_reject,
        }

    def _yawn_result(self):
        return {
            "confirmed": False,
            "bbox": None,
            "state": TrackState.SEARCHING,
            "mission": MissionState.YAWN,
            "solid_count": 0,
            "lost_count": 0,
            "mode": "YAWN",
            "orb_matches": 0,
            "orb_inliers": 0,
            "best_score": 0.0,
            "centre_err": None,
            "centred": False,
            "processing_ms": 0.0,
            "state_changed": False,
            "phase_used": False,
            "tmpl_score": 0.0,
            "last_reject": None,
        }

    # ─── process video file ──────────────────────────────────────────

    def process_video(self, video_path: str, output_video: Optional[str] = None,
                      show: bool = False, max_frames: Optional[int] = None,
                      save_locked_dir: Optional[str] = None):
        """
        Process an entire video file frame by frame.

        Args:
            video_path: Input video file.
            output_video: Optional output annotated video.
            show: Display window.
            max_frames: Max number of frames to process.
            save_locked_dir: If provided, save every frame where state == LOCKED
                             as a JPEG in this directory.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        log.info(f"Video: {video_path}  {width}x{height}  {fps:.2f} fps  {total_frames} frames")

        out_writer = None
        if output_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

        # Prepare directory for saving locked frames
        if save_locked_dir:
            Path(save_locked_dir).mkdir(parents=True, exist_ok=True)
            log.info(f"Saving LOCKED frames to: {save_locked_dir}")

        frame_count = 0
        try:
            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                result = self.process_frame(frame_gray)

                # Draw annotation
                annotated = frame_bgr.copy()
                if result["confirmed"] and result["bbox"] is not None:
                    x1, y1, x2, y2 = result["bbox"]
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated, f"{result['mode']}", (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                    if result["centred"]:
                        cv2.circle(annotated, (width//2, height//2), 15, (0,0,255), 2)
                else:
                    cv2.putText(annotated, f"STATE: {result['state'].name}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

                # Show seed info
                active = self.seed_manager.active_seed()
                if active:
                    seed_name = Path(active).stem
                    remaining = self.seed_manager.remaining_count()
                    cv2.putText(annotated, f"Seed: {seed_name}  rem: {remaining}",
                                (10, height-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
                else:
                    cv2.putText(annotated, "YAWN", (10, height-20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

                # ─── NEW: Save frame if LOCKED ──────────────────────────────
                if save_locked_dir and result["state"] == TrackState.LOCKED:
                    fname = os.path.join(save_locked_dir, f"frame_{frame_count:06d}.jpg")
                    cv2.imwrite(fname, annotated)

                if out_writer:
                    out_writer.write(annotated)

                if show:
                    cv2.imshow("ORB Tracker", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q') or key == 27:
                        break

                frame_count += 1
                if max_frames and frame_count >= max_frames:
                    break

                if frame_count % 30 == 0:
                    log.debug(f"Frame {frame_count}/{total_frames}  state={result['state'].name}")

        finally:
            cap.release()
            if out_writer:
                out_writer.release()
            cv2.destroyAllWindows()
            log.info(f"Processing complete. Processed {frame_count} frames.")
            if save_locked_dir:
                saved = len(list(Path(save_locked_dir).glob("*.jpg")))
                log.info(f"Saved {saved} LOCKED frames to {save_locked_dir}")

        return frame_count


# ─────────────────────────────────────────────────────────────────────────────
# Command-line entry point
# ─────────────────────────────────────────────────────────────────────────────

def collect_seed_images(seed_dir: str) -> List[str]:
    """Return list of image paths in a directory, sorted alphabetically."""
    valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    paths = []
    for f in Path(seed_dir).iterdir():
        if f.suffix.lower() in valid_ext:
            paths.append(str(f))
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description="ORB locking tracker – video file input")
    parser.add_argument("--video", required=True, help="Input video file")
    parser.add_argument("--seeds", required=True, help="Directory containing seed images")
    parser.add_argument("--output", help="Output annotated video file (optional)")
    parser.add_argument("--show", action="store_true", help="Display processing window")
    parser.add_argument("--max-frames", type=int, help="Process only this many frames")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--save-locked-dir", help="Directory to save JPEGs of every LOCKED frame")
    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    # Load seeds
    seed_paths = collect_seed_images(args.seeds)
    if not seed_paths:
        log.error(f"No seed images found in {args.seeds}")
        sys.exit(1)
    log.info(f"Loaded {len(seed_paths)} seeds: {[Path(p).stem for p in seed_paths]}")

    seed_mgr = SeedManager(seed_paths)

    # Default configuration (same as orb_core defaults)
    cfg = {
        'detection': {
            'roi_pad': 120,
            'lost_expand': 6,
            'solid_frames': 3,
            'phase_min_resp': 0.005,
            'canny_low': 40,
            'canny_high': 120,
            'tmpl_thresh': 0.25,
            'centred_threshold': 20,
            'orb_features': 1000,
            'orb_scale': 1.15,
            'orb_levels': 10,
            'orb_ratio_test': 0.75,
            'orb_min_matches': 5,
            'orb_min_inliers': 4,
            'desc_dist_thresh': 80.0,
            'inlier_ratio_thresh': 0.35,
            'scale_min': 0.2,
            'scale_max': 5.0,
        }
    }

    tracker = ORBLocker(cfg, seed_mgr)
    tracker.process_video(args.video, output_video=args.output,
                          show=args.show, max_frames=args.max_frames,
                          save_locked_dir=args.save_locked_dir)


if __name__ == "__main__":
    main()
