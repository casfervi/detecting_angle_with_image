# Cable Angle

Measure the angle of a **hanging cable relative to the vertical (normal)** from one or two videos, with a live dashboard.

For every frame the script detects the cable, fits a line to it, and reports:

- the angle in the **XZ** plane (from video A),
- the angle in the **YZ** plane (from video B),
- the total **tilt** from vertical and the **azimuth** (direction in the XY plane), when two videos are used,
- the **maximum tilt** reached, with its timestamp.


## Dashboard

The window shows, side by side:

| Block | Content |
|---|---|
| Video view(s) | Cable mask (yellow), fitted line (red), dashed vertical reference, ROI box, and the measured angle |
| XY plane (top view) | Arrow with the current tilt/azimuth, trail of recent positions, and a red **×** marking the maximum |
| Numbers | Angle XZ, angle YZ, tilt, azimuth, and maximum tilt with time |
| Tilt history | Tilt versus time plot |


## Demonstration


<video src="https://github.com/user-attachments/assets/a8c142c6-a2cf-4887-a0a6-99b7eecef4ae" controls width="800"></video>


https://github.com/user-attachments/assets/a8c142c6-a2cf-4887-a0a6-99b7eecef4ae


## Geometry

<img width="1600" height="896" alt="geometry" src="https://github.com/user-attachments/assets/f998558a-6a4b-4160-8512-c8b002b4a0d4" />

- Video B should be filmed roughly **90° from video A** (e.g. one camera in front, one at the side).
- Sign convention: the angle is positive when the **bottom of the cable is displaced to the right of its top** in the image (+X for video A, +Y for video B).
- With **one video**, only the angle in that plane is known. The other angle and the azimuth are not available, and the top view only indicates the X axis.
- With **two videos**, the 3D tilt and azimuth are computed as:

```
tilt    = atan( sqrt( tan(axz)^2 + tan(ayz)^2 ) )
azimuth = atan2( tan(ayz), tan(axz) )        # 0° = +X, 90° = +Y
```

## How it works

1. You select a region of interest (ROI) around the cable (or pass it on the command line).
2. Inside the ROI, the frame is converted to grayscale, blurred, and segmented with Otsu thresholding (dark cable on a light background by default).
3. Small morphological open/close operations clean the mask, and the largest connected component is taken as the cable.
4. A line is fitted to the cable pixels (`cv2.fitLine`, least squares), and its angle from the vertical is computed.
5. Optionally, the angles are zeroed on the first frames and/or smoothed over time.

## Installation

Requires Python 3.8+.

```bash
pip install opencv-python numpy
```

## Usage

```bash
# One video (angle in one plane only)
python cable_angle.py -a front.mp4

# Two videos (full 3D tilt and azimuth)
python cable_angle.py -a front.mp4 -b side.mp4

# Bright cable on a dark background
python cable_angle.py -a front.mp4 -b side.mp4 --bright

# Skip the interactive ROI selection, and save the results
python cable_angle.py -a front.mp4 -b side.mp4 \
    --roi-a 0,60,640,420 --roi-b 0,60,640,420 --save_results

# Cable at rest in the first 30 frames: use it as the zero reference, and smooth the signal
python cable_angle.py -a front.mp4 -b side.mp4 --zero-frames 30 --smooth 0.5
```

If `--roi-a` / `--roi-b` are not given, a window opens on the first frame of each video. Draw a box around the cable and press **ENTER** (press **c** to cancel and use the full frame).

### Keyboard shortcuts

| Key | Action |
|---|---|
| `q` / `ESC` | Quit |
| `SPACE` | Pause / resume |
| `r` | Reset the maximum |

### Options

| Option | Description |
|---|---|
| `-a`, `--video-a` | **Required.** Video A (sees X and Z, gives the XZ angle) |
| `-b`, `--video-b` | Video B (sees Y and Z, gives the YZ angle), about 90° from A |
| `--roi-a`, `--roi-b` | ROI as `x,y,w,h` (skips the interactive selection) |
| `--bright` | Cable is brighter than the background (default: darker) |
| `--min-area` | Minimum cable blob area in pixels (default: `150`) |
| `--smooth` | Exponential smoothing, `0` to `0.95` (default: `0`, off) |
| `--zero-frames N` | Use the mean angle of the first `N` frames as zero. Compensates a slightly tilted camera, assuming the cable is at rest |
| `--offset-b N` | Frame offset of B relative to A (positive: B starts later; negative: A starts later) |
| `--range` | Outer radius of the top view in degrees (default: `30`) |
| `--save_results` | Save the CSV and the dashboard video (see below) |
| `--no-show` | Do not open a window (useful for batch processing) |

## Output

With `--save_results`, a `results/` folder is created next to the script, containing two files named after video A and a timestamp:

```
results/
├── front_20261130_162112.csv
└── front_20261130_162112.mp4
```

CSV columns:

| Column | Description |
|---|---|
| `frame` | Frame index |
| `t_s` | Time in seconds (`frame / fps`) |
| `angle_xz_deg` | Angle in the XZ plane (empty if the cable was not detected) |
| `angle_yz_deg` | Angle in the YZ plane (empty with one video) |
| `tilt_deg` | Total tilt from vertical |
| `azimuth_deg` | Direction in the XY plane (0° = +X, 90° = +Y) |

A summary with the maximum tilt, the angles at that moment, and the azimuth is printed at the end.

## Recording tips

- Use a **fixed camera** (tripod) with the optical axis roughly **horizontal**, and keep the cable as close to the image center as possible to limit perspective errors.
- Make the **image vertical match true vertical** (use a level, or record a plumb line). Otherwise use `--zero-frames` with the cable at rest.
- Use a **plain, high-contrast background** (e.g. a white sheet behind a dark cable).
- For two cameras, place them **90° apart**, and start recording together. A clap or a light flash helps align them with `--offset-b`.
- Both videos should have the **same frame rate**. The frames are paired one by one.

## Limitations

- The angle is the mean direction of the visible cable inside the ROI. For a strongly curved cable, restrict the ROI to the section of interest.
- Accuracy depends on how perpendicular the two views are and how well the camera is aligned with the vertical. Lens distortion is not corrected.
- The segmentation assumes the cable is the largest dark (or bright, with `--bright`) object in the ROI.
- The two videos are paired frame by frame, with no automatic time synchronization.

## Testing with synthetic data

A generator for synchronized synthetic videos with a known ground truth can be used to validate the pipeline. It creates `front.mp4`, `side.mp4`, and `truth.csv` with the exact angles per frame. On such data the script recovers the maximum tilt within about 0.2°. 
Some synthetic videos are locate in folder `videos`.

