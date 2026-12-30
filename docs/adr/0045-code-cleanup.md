# 0045 Code cleanup without functional changes

Status: proposed (branch `cleanup`)

(filled in below)

## Appendix: module notes moved from docstrings

Module docstrings were shortened to what the module is responsible for (decision 10). Their full
previous text is kept here for modules whose topic has no ADR of its own; the others are in the
"Implementation notes" section of the ADR the module names.

### `common/boxes.py`

```text
3D bounding box shared by detection, tracking, verification and export.

Convention (identical to OpenPCDet's LiDAR boxes, KITTI Velodyne frame):
    x forward, y left, z up
    (x, y, z)      geometric CENTER of the box
    (dx, dy, dz)   length (along heading), width, height
    heading        yaw around +z in radians, 0 = pointing along +x
```

### `detection/detector.py`

```text
OpenPCDet detectors (PointPillars by default) wrapped behind a minimal interface.

    detector = Detector()
    boxes = detector.predict(frame)      # List[BoundingBox3D] in LiDAR frame

IMPORTANT: ``torch`` must be imported before the compiled pcdet ops (Windows DLL
loading), which is why it is the first third-party import below.
```

### `detection/fov.py`

```text
Crop the point cloud to the region the detector was trained on, before inference.

OpenPCDet's KITTI models are trained with FOV_POINTS_ONLY: only points that project into the left
camera image (KittiDataset.get_fov_flag) are used. The Detector wrapper otherwise feeds the whole
x >= 0 half-space of POINT_CLOUD_RANGE, i.e. regions the model never saw in training.

Modes:
    "none"     no crop (behaviour before the crop existed)
    "camera"   keep points in front of the camera that project into the image; same rule as
               get_fov_flag (0 <= u < width, 0 <= v < height, rect depth >= 0); needs calibration
    "azimuth"  calibration-free: keep points with |atan2(y, x)| <= theta (LiDAR frame)
    "auto"     "camera" when the frame has a calibration, "azimuth" otherwise
```

### `evaluation/detection_metrics.py`

```text
Detection metrics: AP (KITTI-style, 40 recall points) and precision/recall.

Usage:
    ev = DetectionEvaluator()
    for each frame:
        ev.update(gt_boxes, ignore_boxes, detected_boxes)
    ev.summary(score_threshold=0.5)

Simplification vs. the official KITTI benchmark: no difficulty filtering
(easy/moderate/hard), all labeled objects count. Numbers are therefore lower than
published ones and should only be compared with each other (before/after fine-tuning).
```

### `evaluation/tracking_metrics.py`

```text
Tracking metrics (CLEAR MOT): MOTA, MOTP, ID switches, fragmentation, MT/ML.

Usage:
    ev = TrackingEvaluator()
    for each frame, in order:
        ev.update(gt_boxes, ignore_boxes, tracked_boxes)   # tracked boxes carry track_id
    ev.summary()

Matching follows CLEAR MOT: a GT object stays matched to the track it had in the
previous frame while their IoU stays above the threshold; remaining pairs are matched
greedily by IoU. A change of the matched track id for one GT object is an ID switch.
```

### `export/formats.py`

```text
Render verified boxes as label files.

Two formats, both produced as text in memory (``{relative path: text}``); nothing is written here:

    lidar   one file per frame, ``labels/<frame>.txt``, one box per line:
                x y z dx dy dz heading Class
            in the LiDAR frame of the BoundingBox3D convention (the layout of OpenPCDet's custom
            dataset). Needs no calibration, so it works for any folder of .bin frames.
    kitti   KITTI tracking labels, one file for the sequence, ``label_02/<sequence>.txt``:
                frame track_id type truncated occluded alpha x1 y1 x2 y2 h w l x y z rotation_y
            in the rectified camera frame (location = bottom centre of the box). Needs the
            calibration of a KITTI sequence.

Which frames are written: by default only frames that were fully reviewed (no box waiting for a
decision) and have at least one final box. A frame with boxes still to review would otherwise be
exported with missing objects, which silently teaches a detector that those objects are background.
```

### `ingestion/calibration.py`

```text
KITTI calibration: transforms between LiDAR (Velodyne), camera and image.

Frames:
    LiDAR   x forward, y left,  z up      (what the detector outputs)
    camera  x right,   y down,  z forward (what KITTI labels use)

    X_cam = R_rect @ Tr_velo_cam @ X_velo          (homogeneous coordinates)
    uv    = P2 @ X_cam                             (pixels of the left color camera)
```

### `pipeline/session_builder.py`

```text
Load (resume) or create the annotation session of a sequence: the web server's session builder.

A KITTI sequence (--data-root/--split/--sequence) or any folder of .bin frames (--folder).
Boxes come from the detection + tracking cache in results/ (pipeline.detect_track); when there is
no usable cache, detection + tracking run first. Sessions live in results/sessions/ and are resumed
automatically (fresh=True starts over). In manual mode no detector runs.
```

### `verification/cache.py`

```text
Settings stored with cached detection/tracking results, so a cache made with other settings is
never reused silently.

A cache file (results/<name>.json, results/<name>_f<start>-<stop>.json, results/<seq>_detections.json)
gets a "meta" entry when it is written. A reader compares it with the current settings:
    same settings      the file is reused;
    other settings     a warning lists what differs and the results are recomputed; the old file
                       is kept and the new one gets the configuration key in its name
                       (<stem>_c<key>.json, see `output_path`);
    no "meta" (files written before cache format 2)
                       still reused with a warning printed once per file, but only for the KITTI
                       split "training" (or a folder) and FOV crop "none": they were made before the
                       split was recorded and before the crop existed.
Compared: cache format, detector config (the YAML and its _BASE_CONFIG_ files), checkpoint
fingerprint, score threshold, point-cloud FOV crop, tracker parameters and the KITTI split. The paths
and the git commit are stored for information only (a new commit must not throw away hours of
detections). A checkpoint missing on disk is reported as such; with allow_missing_weights a cache
that matches in everything else is still used.
```

### `verification/interpolation.py`

```text
Filling gaps in a track by interpolating between its key boxes (no session/GUI code here).

A *key box* is a box someone actually placed: detected by the system, accepted, edited or drawn by
the human. The frames between two key boxes of the same track that have no box get an
interpolated one, as long as the hole is at most MAX_GAP frames long (same as the tracker's
max_age: for longer holes a straight line is a guess, so the human decides).
```
