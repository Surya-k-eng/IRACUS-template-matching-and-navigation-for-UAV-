"""
orb_visualize.py — ORB pipeline visualization for report
Usage:
    python3 orb_visualize.py seed.jpeg
    python3 orb_visualize.py seed.jpeg query.jpg --out report_orb.png
"""
import sys, argparse
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path


def run(seed_path, query_path=None, out_path='orb_visualization.png', n_features=1000):
    seed_bgr  = cv2.imread(seed_path)
    query_bgr = cv2.imread(query_path) if query_path else seed_bgr.copy()
    same = query_path is None

    seed_rgb  = cv2.cvtColor(seed_bgr,  cv2.COLOR_BGR2RGB)
    query_rgb = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2RGB)
    seed_gray  = cv2.cvtColor(seed_bgr,  cv2.COLOR_BGR2GRAY)
    query_gray = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=n_features, scaleFactor=1.15, nlevels=10)
    kp0, des0 = orb.detectAndCompute(seed_gray,  None)
    kp1, des1 = orb.detectAndCompute(query_gray, None)

    # BF + ratio test
    bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    raw = bf.knnMatch(des0, des1, k=2) if des0 is not None and des1 is not None else []
    good = [m for pair in raw if len(pair)==2 for m,n in [pair] if m.distance < 0.75*n.distance]

    # RANSAC
    inliers = []
    if len(good) >= 4:
        src = np.float32([kp0[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = [good[i] for i in range(len(good)) if mask[i]]

    ratio = len(inliers)/max(1,len(good))
    gate_pass = ratio >= 0.35 and len(inliers) >= 4

    print(f"kp_seed={len(kp0)}  kp_query={len(kp1)}  ratio_matches={len(good)}  inliers={len(inliers)}  ratio={ratio:.2f}  gate={'PASS' if gate_pass else 'FAIL'}")

    # Draw keypoint images via OpenCV then convert
    kp_seed_img  = cv2.cvtColor(
        cv2.drawKeypoints(seed_bgr,  kp0, None, color=(0,200,255),
                          flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS),
        cv2.COLOR_BGR2RGB)
    kp_query_img = cv2.cvtColor(
        cv2.drawKeypoints(query_bgr, kp1, None, color=(0,200,255),
                          flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS),
        cv2.COLOR_BGR2RGB)

    match_raw_img = cv2.cvtColor(
        cv2.drawMatches(seed_bgr, kp0, query_bgr, kp1, good[:80], None,
                        matchColor=(0,120,255), singlePointColor=(40,40,40),
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS),
        cv2.COLOR_BGR2RGB)

    match_inlier_img = cv2.cvtColor(
        cv2.drawMatches(seed_bgr, kp0, query_bgr, kp1, inliers, None,
                        matchColor=(0,200,80), singlePointColor=(40,40,40),
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS),
        cv2.COLOR_BGR2RGB)

    # ── Plot ──────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 12), facecolor='#0d0d0d')
    fig.suptitle('ORB Feature Matching visualization on same images',
                 color='#00ddff', fontsize=15, fontweight='bold', y=0.98)

    gs = fig.add_gridspec(2, 2, hspace=0.18, wspace=0.08,
                          left=0.03, right=0.97, top=0.93, bottom=0.06)

    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]

    panels = [
        (kp_seed_img,      f"① SEED Keypoints\n{len(kp0)} FAST corners detected  (ORB rich keypoints)",  '#00ddff'),
        (kp_query_img,     f"② QUERY Keypoints\n{len(kp1)} FAST corners detected  ({'same image' if same else Path(query_path).name})", '#00ddff'),
        (match_raw_img,    f"③ Brute-Force Matches after Lowe Ratio Test\n{len(good)} matches retained  (threshold 0.75)", '#ff8800'),
        (match_inlier_img, f"④ RANSAC Inlier Matches  —  4-Layer Gate {'✓ PASS' if gate_pass else '✗ FAIL'}\n{len(inliers)}/{len(good)} inliers  ratio={ratio:.2f}  {'Confirmed lock' if gate_pass else 'Rejected'}", '#00cc55' if gate_pass else '#ff4444'),
    ]

    for ax, (img, title, col) in zip(axes, panels):
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(title, color=col, fontsize=10, pad=6,
                     fontfamily='monospace', loc='left')
        for spine in ax.spines.values():
            spine.set_edgecolor(col); spine.set_linewidth(1.2); spine.set_visible(True)

    # Footer stats
    stats = (f"seed: {Path(seed_path).name}   "
             f"features={n_features}   "
             f"kp_seed={len(kp0)}   kp_query={len(kp1)}   "
             f"ratio_matches={len(good)}   ransac_inliers={len(inliers)}   "
             f"inlier_ratio={ratio:.2f}   gate={'PASS ✓' if gate_pass else 'FAIL ✗'}")
    fig.text(0.5, 0.015, stats, ha='center', color='#666666',
             fontsize=8, fontfamily='monospace')

    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='#0d0d0d')
    plt.close()
    print(f"[+] Saved → {out_path}")


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument('seed')
    p.add_argument('query', nargs='?', default=None)
    p.add_argument('--out', default='orb_visualization.png')
    p.add_argument('--features', type=int, default=1000)
    return p.parse_args()

if __name__ == '__main__':
    a = _parse()
    run(a.seed, a.query, a.out, a.features)
