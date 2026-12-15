# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 16:21:12 2026

@author: vinicius.ferreira

cable_angle.py - Angle of a hanging cable relative to the vertical (normal), from 1 or 2 videos.

Geometry:
  Z = vertical (gravity), X and Y = horizontal axes.
  Video A looks along the Y axis -> sees X (horizontal) and Z  -> angle in the XZ plane
  Video B looks along the X axis -> sees Y (horizontal) and Z  -> angle in the YZ plane
  (B should be roughly 90 degrees from A, e.g. one camera in front, one at the side.)

  With ONE video only the angle in that plane is known (the other is shown as N/A).
  With TWO videos the 3D tilt and the azimuth (direction in the XY plane) are computed:
      tilt    = atan( sqrt(tan(axz)^2 + tan(ayz)^2) )
      azimuth = atan2( tan(ayz), tan(axz) )

Sign convention: angle > 0 when the bottom of the cable is displaced to the RIGHT of its
top in the image (+X for video A, +Y for video B).

Usage:
  python cable_angle.py -a front.mp4
  python cable_angle.py -a front.mp4 -b side.mp4 --csv result.csv --save out.mp4
  python cable_angle.py -a front.mp4 -b side.mp4 --bright      # bright cable on dark background

Keys: q/ESC quit | SPACE pause | r reset maximum
"""
import argparse
import csv
import math
import sys
from collections import deque

import cv2
import numpy as np

from pathlib import Path
from datetime import datetime

PANEL = 480  # height of every visual block (px)


#### VIDEO DETECTION
def detect_angle(frame, roi, bright, min_area):
    """Return (angle_deg or None, (cx, cy, vx, vy) in full-frame coords or None, mask)."""
    x, y, w, h = roi
    sub = frame[y:y + h, x:x + w]
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    flag = cv2.THRESH_BINARY if bright else cv2.THRESH_BINARY_INV
    _, mask = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None, None, mask
    # largest component (the cable)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[idx, cv2.CC_STAT_AREA] < min_area:
        return None, None, mask
    mask = np.where(labels == idx, 255, 0).astype(np.uint8)

    pts = cv2.findNonZero(mask)
    vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    if vy < 0:                       # make direction point downward
        vx, vy = -vx, -vy
    angle = math.degrees(math.atan2(vx, vy))   # + = bottom to the right
    return angle, (cx + x, cy + y, vx, vy), mask


def draw_view(frame, roi, line, angle, label, mask=None):
    img = frame.copy()
    x, y, w, h = roi
    
    if mask is not None:
        ov = np.zeros_like(img)
        ov[y:y + h, x:x + w][mask > 0] = (0, 255, 255)
        img = cv2.addWeighted(img, 1.0, ov, 0.35, 0)
        
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 160, 0), 1)
    
    if line is not None:
        cx, cy, vx, vy = line
        L = max(h, w)
        p1 = (int(cx - vx * L), int(cy - vy * L))
        p2 = (int(cx + vx * L), int(cy + vy * L))
        
        # vertical reference (dashed)
        for yy in range(y, y + h, 16):
            cv2.line(img, (int(cx), yy), (int(cx), min(yy + 8, y + h)), (255, 255, 255), 1)
            
        cv2.line(img, p1, p2, (0, 0, 255), 2)
        
    txt = f"{label}: " + ("--" if angle is None else f"{angle:+.2f} deg")
    cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    s = PANEL / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * s), PANEL))


#### MAKE PANEL
def combine(axz, ayz):
    """Return (tilt_deg, azimuth_deg) ; azimuth None if tilt is undefined."""
    if axz is None and ayz is None:
        return None, None
    tx = math.tan(math.radians(axz)) if axz is not None else 0.0
    ty = math.tan(math.radians(ayz)) if ayz is not None else 0.0
    tilt = math.degrees(math.atan(math.hypot(tx, ty)))
    az = math.degrees(math.atan2(ty, tx))
    return tilt, az


def draw_panel(axz, ayz, tilt, az, max_info, trail, hist, range_deg, two_views):
    img = np.full((PANEL, PANEL, 3), 30, np.uint8)
    # --- top view (XY plane) ---
    R = 150
    c = (PANEL // 2, 175)
    cv2.putText(img, "XY plane (top view)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    for frac in (0.25, 0.5, 0.75, 1.0):
        cv2.circle(img, c, int(R * frac), (70, 70, 70), 1)
        cv2.putText(img, f"{range_deg * frac:.0f}", (c[0] + int(R * frac) + 2, c[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
    cv2.line(img, (c[0] - R, c[1]), (c[0] + R, c[1]), (90, 90, 90), 1)
    cv2.line(img, (c[0], c[1] - R), (c[0], c[1] + R), (90, 90, 90), 1)
    cv2.putText(img, "+X", (c[0] + R + 4, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1)
    cv2.putText(img, "+Y", (c[0] - 10, c[1] - R - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)

    def to_px(t, a):
        r = min(t / range_deg, 1.0) * R
        return (int(c[0] + r * math.cos(math.radians(a))), int(c[1] - r * math.sin(math.radians(a))))

    pts = [to_px(t, a) for t, a in trail]
    for i in range(1, len(pts)):
        cv2.line(img, pts[i - 1], pts[i], (0, 140 + int(115 * i / len(pts)), 255), 1)
    if max_info["tilt"] is not None and max_info["az"] is not None:
        cv2.drawMarker(img, to_px(max_info["tilt"], max_info["az"]), (0, 0, 255),
                       cv2.MARKER_TILTED_CROSS, 12, 2)
    if tilt is not None and az is not None:
        cv2.arrowedLine(img, c, to_px(tilt, az), (0, 255, 0), 2, tipLength=0.15)
    if not two_views:
        cv2.putText(img, "1 video: direction unknown (X axis only)", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)

    # --- numbers ---
    def f(v, unit="deg"):
        return "  N/A" if v is None else f"{v:+7.2f} {unit}"
    
    y0 = 360
    rows = [
        (f"Angle XZ : {f(axz)}", (255, 255, 255)),
        (f"Angle YZ : {f(ayz)}", (255, 255, 255)),
        (f"Tilt : {'  N/A' if tilt is None else f'{tilt:7.2f} deg'}", (0, 255, 0)),
        (f" Azim : {'N/A' if az is None else f'{az:6.1f}'}", (0, 255, 0)),
        (f"MAX tilt : {'  N/A' if max_info['tilt'] is None else '%7.2f deg' % max_info['tilt']}" 
         f"  (t={max_info['t']:.2f}s)", (80, 80, 255)),
    ]
    for i, (t, col) in enumerate(rows):
        cv2.putText(img, t, (10, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)

    # --- history plot (tilt vs time) ---
    gx0, gy0, gw, gh = 10, 255, PANEL - 20, 85
    cv2.rectangle(img, (gx0, gy0), (gx0 + gw, gy0 + gh), (80, 80, 80), 1)
    if len(hist) > 1:
        top = max(max(hist), 1e-6, 1.0)
        pts = [(gx0 + int(i * gw / (len(hist) - 1)), gy0 + gh - int(v / top * (gh - 4)) - 2)
               for i, v in enumerate(hist)]
        cv2.polylines(img, [np.array(pts, np.int32)], False, (0, 255, 0), 1)
        cv2.putText(img, f"tilt history (max {top:.1f})", (gx0 + 4, gy0 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1)
    return img


#### MAIN
def select_roi(frame, name):
    print(f"[{name}] Select the region containing the cable and press ENTER (c = cancel -> full frame)")
    r = cv2.selectROI(f"ROI {name}", frame, showCrosshair=False)
    cv2.destroyWindow(f"ROI {name}")
    if r[2] == 0 or r[3] == 0:
        return (0, 0, frame.shape[1], frame.shape[0])
    return tuple(int(v) for v in r)


def parse_roi(s):
    v = [int(t) for t in s.split(",")]
    if len(v) != 4:
        raise argparse.ArgumentTypeError("ROI must be x,y,w,h")
    return tuple(v)


def main():
    ap = argparse.ArgumentParser(description="Hanging cable angle relative to vertical from 1-2 videos")
    ap.add_argument("-a", "--video-a", required=True, help="video A (sees X and Z -> angle XZ)")
    ap.add_argument("-b", "--video-b", help="video B (sees Y and Z -> angle YZ), ~90 deg from A")
    ap.add_argument("--roi-a", type=parse_roi, help="x,y,w,h for video A (skips the interactive selection)")
    ap.add_argument("--roi-b", type=parse_roi, help="x,y,w,h for video B")
    ap.add_argument("--bright", action="store_true", help="cable brighter than background (default: darker)")
    ap.add_argument("--min-area", type=int, default=150, help="minimum cable blob area in px")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="exponential smoothing 0..0.95 (0 = off)")
    ap.add_argument("--zero-frames", type=int, default=0,
                    help="use the mean angle of the first N frames as zero (cable at rest, compensates camera tilt)")
    ap.add_argument("--offset-b", type=int, default=0,
                    help="frame offset of B relative to A (positive = B starts later)")
    ap.add_argument("--range", type=float, default=30.0, help="outer radius of the top view in degrees")
    ap.add_argument("--save_results", action="store_true", help="Save video and csv.")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    args = ap.parse_args()
    
    
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
 
    video_name = str(args.video_a).replace("\\","/").split("/")[-1].split(".")[0]
    
    args.csv = str(results_dir / f"{video_name}_{timestamp}.csv")
    args.save = str(results_dir / f"{video_name}_{timestamp}.mp4")

    caps = [cv2.VideoCapture(args.video_a)]
    if args.video_b:
        caps.append(cv2.VideoCapture(args.video_b))
    for cap, nm in zip(caps, "AB"):
        if not cap.isOpened():
            sys.exit(f"Cannot open video {nm}")
    two = len(caps) == 2
    fps = caps[0].get(cv2.CAP_PROP_FPS) or 30.0
    if two and args.offset_b > 0:
        for _ in range(args.offset_b):
            caps[1].read()
    elif two and args.offset_b < 0:
        for _ in range(-args.offset_b):
            caps[0].read()

    # first frames + ROIs
    first = []
    for cap in caps:
        ok, fr = cap.read()
        if not ok:
            sys.exit("Video is empty")
        first.append(fr)
    rois = []
    for i, fr in enumerate(first):
        given = args.roi_a if i == 0 else args.roi_b
        rois.append(given or select_roi(fr, "AB"[i]))

    writer = None
    csv_f = csv_w = None
    
    if args.save_results == True:
        csv_f = open(args.csv, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["frame", "t_s", "angle_xz_deg", "angle_yz_deg", "tilt_deg", "azimuth_deg"])

    zero = [0.0, 0.0]
    zero_acc = [[], []]
    smooth_state = [None, None]
    max_info = {"tilt": None, "az": None, "t": 0.0, "axz": None, "ayz": None}
    trail = deque(maxlen=120)
    hist = deque(maxlen=400)
    paused = False
    frame_idx = 0
    pending = first  # frames already read

    while True:
        if pending is not None:
            frames, pending = pending, None
        else:
            frames = []
            for cap in caps:
                ok, fr = cap.read()
                if not ok:
                    frames = None
                    break
                frames.append(fr)
            if frames is None:
                break

        angles, views = [], []
        for i, fr in enumerate(frames):
            ang, line, mask = detect_angle(fr, rois[i], args.bright, args.min_area)
            if ang is not None:
                if frame_idx < args.zero_frames:
                    zero_acc[i].append(ang)
                    zero[i] = float(np.mean(zero_acc[i]))
                ang -= zero[i]
                if args.smooth > 0:
                    s = smooth_state[i]
                    ang = ang if s is None else args.smooth * s + (1 - args.smooth) * ang
                    smooth_state[i] = ang
            angles.append(ang)
            views.append(draw_view(fr, rois[i], line, ang, "XZ" if i == 0 else "YZ", mask))

        axz = angles[0]
        ayz = angles[1] if two else None
        tilt, az = combine(axz, ayz)
        t = frame_idx / fps
        if tilt is not None:
            trail.append((tilt, az))
            hist.append(tilt)
            if max_info["tilt"] is None or tilt > max_info["tilt"]:
                max_info.update(tilt=tilt, az=az, t=t, axz=axz, ayz=ayz)

        if csv_w:
            csv_w.writerow([frame_idx, f"{t:.4f}"] +
                           ["" if v is None else f"{v:.4f}" for v in (axz, ayz, tilt, az)])

        panel = draw_panel(axz, ayz, tilt, az, max_info, trail, hist, args.range, two)
        canvas = np.hstack(views + [panel])
        if args.save_results == True:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (canvas.shape[1], canvas.shape[0]))
            writer.write(canvas)

        if not args.no_show:
            cv2.imshow("Cable angle", canvas)
            key = cv2.waitKey(1 if not paused else 0) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("r"):
                max_info.update(tilt=None, az=None, t=0.0)
        frame_idx += 1

    for cap in caps:
        cap.release()
    if writer:
        writer.release()
    if csv_f:
        csv_f.close()
    cv2.destroyAllWindows()

    print("\n=== Summary ===")
    if max_info["tilt"] is None:
        print("Cable was not detected. Check the ROI and the --bright option.")
    else:
        print(f"Maximum tilt : {max_info['tilt']:.2f} deg at t = {max_info['t']:.2f} s")
        if max_info["axz"] is not None:
            print(f"  angle XZ   : {max_info['axz']:+.2f} deg")
        if max_info["ayz"] is not None:
            print(f"  angle YZ   : {max_info['ayz']:+.2f} deg")
        if two:
            print(f"  azimuth    : {max_info['az']:.1f} deg (0 = +X, 90 = +Y)")
        if args.save_results == True:
            print("")
            print("######## Saved files ########")
            print(f"CSV file saved in {args.csv}.")
            print(f"Dashboard record saved in {args.save}.")
            print("######## ######## ########")


if __name__ == "__main__":
    main()
