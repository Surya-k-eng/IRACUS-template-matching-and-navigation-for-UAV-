#!/usr/bin/env python3
"""
validate.py
═══════════
Post-mission validation — LightGlue match visualization.

Auto-collects best.jpg from seed_frames/<seed_stem>/best.jpg for every
seed in <seeds_dir>, then compares seed[i] vs its own best-captured
frame. No manual collection step needed.

Usage
─────
  python3 validate.py
  python3 validate.py --seeds seeds/ --frame-root seed_frames/ --keypoints 2048
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}

# Local distance from base station, per seed — (x, y, z) in meters.
# Fallback/override source if NanoSlam.py doesn't define a matching name.
SEED_COORDS = {
    'seed1': (3.30, 1.80, 0),
    'seed2': (0.31, 20.2, 0),
    'seed3': (3.85, 5.05, 0),
}


def load_as_tensor(path: Path, device: torch.device):
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot load: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype('float32') / 255.0
    tensor = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).to(device)
    return tensor, img


def draw_matches(seed_bgr, frame_bgr, kpts0, kpts1, scores, out_path,
                  seed_name, frame_name, coord=None, quality=0.0, n_matches=0):
    seed_rgb = cv2.cvtColor(seed_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    h0, w0 = seed_rgb.shape[:2]
    h1, w1 = frame_rgb.shape[:2]
    h = max(h0, h1)
    gap = 20
    canvas = np.ones((h, w0 + gap + w1, 3), dtype=np.uint8) * 30
    canvas[:h0, :w0] = seed_rgb
    canvas[:h1, w0 + gap:w0 + gap + w1] = frame_rgb

    fig, ax = plt.subplots(1, 1, figsize=(16, 8), facecolor='#1a1a1a')
    ax.imshow(canvas)
    ax.axis('off')

    kp0 = kpts0.cpu().numpy()
    kp1 = kpts1.cpu().numpy()
    sc = scores.cpu().numpy() if scores is not None else np.ones(len(kp0))

    cmap = plt.cm.plasma
    for i in range(len(kp0)):
        x0, y0 = kp0[i]
        x1, y1 = kp1[i]
        x1 += w0 + gap
        color = cmap(float(sc[i]))
        ax.plot([x0, x1], [y0, y1], color=color, linewidth=0.6, alpha=0.7)

    ax.scatter(kp0[:, 0], kp0[:, 1], c='cyan', s=8, zorder=5, linewidths=0)
    ax.scatter(kp1[:, 0] + w0 + gap, kp1[:, 1], c='lime', s=8, zorder=5, linewidths=0)

    ax.text(w0 // 2, -18, f'SEED: {seed_name}', color='white', fontsize=11,
            ha='center', va='bottom', fontweight='bold')
    ax.text(w0 + gap + w1 // 2, -18, f'BEST CAPTURED FRAME', color='white',
            fontsize=11, ha='center', va='bottom', fontweight='bold')

    coord_str = f'  @{coord}' if coord else ''
    title = (f'LightGlue Validation — {seed_name}{coord_str} | '
             f'matches={n_matches}  quality={quality:.3f}')
    fig.suptitle(title, color='white', fontsize=13, y=0.98)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', fraction=0.02, pad=0.01)
    cbar.set_label('Match confidence', color='white', fontsize=9)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=150, bbox_inches='tight', facecolor='#1a1a1a')
    plt.close(fig)
    print(f"    → saved: {out_path}")


def load_nanoslam(base_dir: Path) -> dict:
    ns_path = base_dir / 'NanoSlam.py'
    coords = {}
    if not ns_path.exists():
        return coords
    import importlib.util
    spec = importlib.util.spec_from_file_location('NanoSlam', str(ns_path))
    ns = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ns)
    for attr in dir(ns):
        if not attr.startswith('_'):
            val = getattr(ns, attr)
            if isinstance(val, tuple):
                coords[attr] = val
    return coords


def collect_best_frames(seeds_path: Path, frame_root: Path, collect_dir: Path) -> dict:
    """
    For each seed in seeds_path, find seed_frames/<stem>/best.jpg and
    copy it into collect_dir as <stem>.jpg. Falls back to the newest
    frame in frames/ subfolder if best.jpg is missing.
    Returns dict seed_stem -> collected frame path (or None if nothing found).
    """
    collect_dir.mkdir(parents=True, exist_ok=True)
    mapping = {}

    seed_files = sorted(p for p in seeds_path.iterdir() if p.suffix.lower() in IMG_EXTS)

    for seed_path in seed_files:
        stem = seed_path.stem
        seed_dir = frame_root / stem
        best_jpg = seed_dir / 'best.jpg'

        src = None
        if best_jpg.exists():
            src = best_jpg
        else:
            # fallback — newest frame in frames/ subfolder
            frames_sub = seed_dir / 'frames'
            if frames_sub.exists():
                all_frames = sorted(frames_sub.glob('*.jpg'))
                if all_frames:
                    src = all_frames[-1]
                    print(f"  [{stem}] best.jpg missing — using fallback {src.name}")

        if src is None:
            print(f"  [{stem}] no captured frame found in {seed_dir} — skipping")
            mapping[stem] = None
            continue

        dst = collect_dir / f"{stem}.jpg"
        shutil.copy(str(src), str(dst))
        mapping[stem] = dst
        print(f"  [{stem}] {src} → {dst}")

    return mapping


def validate(seeds_dir: str, frame_root: str, max_keypoints: int = 2048):
    """Auto-pairs seed[i] with its own seed_frames/<stem>/best.jpg."""
    seeds_path = Path(seeds_dir)
    frame_root_path = Path(frame_root)
    base_dir = Path('.')

    if not seeds_path.exists():
        print(f"[ERROR] Seeds directory not found: {seeds_path}")
        sys.exit(1)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[validate] device={str(device).upper()}  keypoints={max_keypoints}")

    extractor = SuperPoint(max_num_keypoints=max_keypoints).eval().to(device)
    matcher = LightGlue(features='superpoint').eval().to(device)

    coords = load_nanoslam(base_dir)
    coords = {**SEED_COORDS, **coords}  # NanoSlam.py overrides hardcoded defaults if present
    if coords:
        print(f"[validate] coords loaded for: {list(coords.keys())}")

    print(f"\n[validate] collecting best captured frame per seed from {frame_root_path}/ ...")
    collect_dir = Path('evaluation_output') / '_collected_frames'
    mapping = collect_best_frames(seeds_path, frame_root_path, collect_dir)

    seed_files = sorted(p for p in seeds_path.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not seed_files:
        print(f"[validate] No seed images found in {seeds_path}")
        return

    print()
    results = []
    eval_dir = Path('evaluation_output')
    eval_dir.mkdir(exist_ok=True)

    for seed_path in seed_files:
        stem = seed_path.stem
        frame_path = mapping.get(stem)

        print(f"── {stem} ──────────────────────────────")
        if frame_path is None:
            print(f"  [skip] no captured frame available for this seed")
            continue

        coord = coords.get(stem)

        try:
            t_seed, seed_bgr = load_as_tensor(seed_path, device)
            t_frame, frame_bgr = load_as_tensor(frame_path, device)
        except FileNotFoundError as e:
            print(f"  [error] {e}")
            continue

        with torch.no_grad():
            f0 = extractor.extract(t_seed)
            f1 = extractor.extract(t_frame)
            r = rbd(matcher({'image0': f0, 'image1': f1}))

        matches = r['matches']
        scores = r['scores']
        n = int(matches.shape[0])
        quality = float(scores.mean().item()) if n > 0 else 0.0

        kp0 = f0['keypoints'][0][matches[:, 0]] if n > 0 else torch.empty((0, 2))
        kp1 = f1['keypoints'][0][matches[:, 1]] if n > 0 else torch.empty((0, 2))

        print(f"  matches={n}  quality={quality:.4f}")
        if coord:
            x, y, z = coord
            print(f"  local distance from base station: x={x:.2f}m  y={y:.2f}m  z={z:.2f}m")

        out_path = eval_dir / f'{stem}_validation.png'
        draw_matches(seed_bgr, frame_bgr, kp0, kp1, scores if n > 0 else None,
                     out_path, stem, frame_path.name,
                     coord=coord, quality=quality, n_matches=n)

        results.append({
            'seed': stem,
            'frame': str(frame_path),
            'matches': n,
            'quality': round(quality, 4),
            'coord': coord,
            'validation': str(out_path),
        })

    print('\n══ SUMMARY ══════════════════════════════')
    for r in results:
        coord_str = ''
        if r['coord']:
            x, y, z = r['coord']
            coord_str = f'  | base dist: x={x:.2f} y={y:.2f} z={z:.2f}m'
        status = '✓ MATCH' if r['quality'] > 0.2 else '✗ WEAK'
        print(f"  {status}  {r['seed']:<12} matches={r['matches']:3d}  "
              f"quality={r['quality']:.3f}{coord_str}")

    summary_path = eval_dir / 'validation_summary.json'
    summary_path.write_text(json.dumps(results, indent=2))
    print(f"\n  summary → {summary_path}")
    print('═════════════════════════════════════════\n')

    # Display every pair's validation image — any key advances, ESC/Q closes all
    for r in results:
        img = cv2.imread(r['validation'])
        if img is None:
            continue
        win = f"Validation — {r['seed']}"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1400, 600)
        cv2.imshow(win, img)

    if results:
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def _parse():
    p = argparse.ArgumentParser(description='Auto multi-seed LightGlue validation')
    p.add_argument('--seeds',      default='seeds/', help='Folder with seed images')
    p.add_argument('--frame-root', default='seed_frames/',
                   help='Folder containing <seed_stem>/best.jpg per seed')
    p.add_argument('--keypoints',  type=int, default=2048, help='SuperPoint keypoints')
    return p.parse_args()


if __name__ == '__main__':
    args = _parse()
    validate(seeds_dir=args.seeds, frame_root=args.frame_root,
             max_keypoints=args.keypoints)
