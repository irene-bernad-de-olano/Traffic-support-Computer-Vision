# Traffic Lane Detection — Technical Report

This report walks through [Final_project.ipynb](Final_project.ipynb) step by step: what each section does, which functions implement it, and why it was built that way. See [README.md](README.md) for the project overview, installation instructions and demo.

## 1. Goal

Given a photo or a video taken from a camera mounted inside a car, facing the road ahead:

1. find the two lines that bound the lane the car is driving on, and
2. detect the other cars on the road and report how many are to the left, to the right, or directly in front of the camera car.

The notebook builds this in two stages: a classic image-processing pipeline for the lane geometry (sections 1-2), and a model-based car detector combined with that geometry (sections 3-6).

## 2. Helper functions (top of the notebook)

Before the numbered sections, the notebook defines the building blocks reused throughout:

- **`preprocess_image(path, std_threshold, spread_threshold)`** — loads an image in grayscale, measures its contrast (standard deviation and histogram spread), and only if the contrast is poor applies a bilateral filter (denoise while keeping edges sharp) followed by CLAHE (local contrast enhancement). Good-contrast images are passed through unchanged, so the extra filtering cost is only paid when it's actually needed.
- **`intersect_lines(p1, p2, p3, p4)`** — solves two lines given as point pairs for their intersection, using the standard `A·x + B·y = C` form and Cramer's rule; returns `None` for parallel lines.
- **`hough_line_to_points(rho, theta)`** — converts a line from Hough's polar form `(ρ, θ)` into two Cartesian points far enough apart to draw or intersect reliably.
- **`fill_lines` / `road_mask_from_hough_lines`** — given a left and a right line, build a filled polygon mask of the road area between them (used to crop the road region out of a full photo).
- **`left_right_borders(lines, img_shape)` / `filter_road_edges_by_vertex(lines, img_shape)`** — take the raw list of Hough lines and keep only the pair that (a) has a positive-slope candidate on the left and a negative-slope candidate on the right, and (b) whose intersection point lands roughly in the middle of the image (a simple but effective sanity check: a valid lane's vanishing point should be near the image center, not off in a corner).
- **`draw_lines`, `show_img`, `show_img_gray`, `analyze_image`, `analyze_image_full`, `polar2cartesian`** — visualization utilities used throughout the notebook to inspect intermediate results inline.

## 3. Section 1 — Load images & preprocessing

Five road photos are used as the test set, each provided in two variants: with background clutter (`road1.png` … `road5.png`) and with the background removed (`road1b.png` … `road5b.png`, i.e. road only). Loading both variants side by side makes it easy to see how much the surrounding scene (sky, buildings, other cars) affects edge/line detection compared to a clean road-only image.

`preprocess_image` is then run on each image; `analyze_image_full` / `analyze_image` plot the image alongside its RGB/grayscale histograms so contrast issues are visible before moving on to edge detection.

## 4. Section 2 — Finding street lines and road lanes

1. **Grayscale + Canny** — every image is converted to grayscale and passed through `cv.Canny` to get a binary edge map.
2. **Hough Transform** — `cv.HoughLines` is run on the edge map to get a set of candidate lines in polar form.
3. **Left/right filtering** — `left_right_borders` reduces that candidate set down to one left line and one right line per image, using the slope + vanishing-point heuristic described above.
4. **Road mask & crop** — `road_mask_from_hough_lines` builds the triangular road region between the two chosen lines, and the photo is cropped to that region with `cv.bitwise_and`.
5. **Looking for lane markings inside the road region** — once the outer road boundary triangle is known, the same idea (Canny + Hough, then `filter_similar` to merge near-duplicate lines, then keep only lines whose intersection is close to the main vanishing point) is applied again *inside* the cropped road area, to find the inner lane-marking lines and build smaller triangles from them.
6. **Parameter sensitivity sweeps** — because `filter_similar(lines, slope_tol, rho_tol)` depends on two tunable thresholds, the notebook sweeps `rho_tol` over `[5, 15, 30, 60, 120]` (with `slope_tol` fixed) and `slope_tol` over `[0.02, 0.05, 0.1, 0.2, 0.4]` (with `rho_tol` fixed), across all 5 road images, and shows the resulting triangles side by side. This is what "tuning" looks like here: a visual comparison grid rather than a single blind guess at the thresholds.

This section produces the algorithmic lane-detection result referenced in the README's demo screenshots.

## 5. Section 3 — Detecting other cars (static images)

Car detection is delegated to a Roboflow-hosted model rather than trained locally:

```python
CLIENT = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key="...")
result = CLIENT.infer(img_path, model_id="car-identifier-alqcw/3")
```

Roboflow returns each detection as a center point + width/height (`x, y, w, h`), which is converted to a `(x1, y1)`–`(x2, y2)` box and drawn on the image for each of the 5 test road photos.

## 6. Section 4 — Car detection on video

Running the same `CLIENT.infer(...)` call on every single video frame would be far too slow (each call is a network round trip). The notebook instead uses a **`frame_skip`** strategy: the model is only queried every `frame_skip = 5` frames; on the frames in between, the *last known* set of boxes is simply redrawn. This keeps the video playback smooth while cutting the number of API calls by 80%, at the cost of the boxes lagging behind the true car position by up to `frame_skip` frames — an acceptable trade-off for a demo running at video frame rate. The annotated video is shown live in a `cv.imshow` window.

## 7. Section 5 — Fixed lane assignment for video

This is the key methodological decision of the project, so it's worth spelling out explicitly.

### 7.1 The problem with re-detecting lanes every frame

Sections 1-2 detect lane lines by running Canny + Hough + line-filtering on a single static image. Naively, "detecting lanes in a video" would mean repeating that entire pipeline on every frame. But:

- The camera is mounted in a **fixed position inside the car**. Its point of view (PoV) relative to the road does not change from one frame to the next within the same clip — only the road scene moves relative to the (stationary) camera frame.
- As a direct consequence, the lane the car is driving on **always projects onto the same region of the image**, frame after frame. Re-running detection on every frame recomputes a result that, geometrically, cannot change.
- The full pipeline (preprocessing, Canny, Hough, line filtering) is expensive to run per frame, and — being a noise-sensitive process — it also introduces *jitter*: the detected line coordinates wobble slightly from frame to frame even though the physical lane boundary is perfectly static.

### 7.2 The fix: calibrate once, reuse forever (per camera setup)

Instead, the two lane-boundary lines are **calibrated once by hand** on a single reference frame (`video-cap.png`) and then reused, unchanged, for every frame of that video. This turns the cost of "finding the lane" from **O(1) per frame** into **O(1) per video** (in practice, a few mouse clicks), freeing up all of the compute budget for the part of the problem that *does* genuinely change every frame: detecting other cars.

### 7.3 Implementation

- **`draw_lane_lines(image_path, save_path="lane_lines.json")`** (5.1) — opens `video-cap.png` in an OpenCV window with a mouse callback; the user clicks 2 points for the left boundary and 2 for the right boundary. The 4 points are stored as pixel coordinates, relative to the image, in `lane_lines.json`:

  ```json
  {
    "left_line":  {"p1": [x, y], "p2": [x, y]},
    "right_line": {"p1": [x, y], "p2": [x, y]},
    "image_shape": [height, width]
  }
  ```

  Storing raw pixel coordinates (rather than, say, a Hough `(ρ, θ)` pair) keeps the format simple, human-readable, and trivial to reload with `json.load` — no re-derivation needed.

- **`draw_fixed_lanes_on_video(video_path, lanes_path)`** (5.3) — loads `lane_lines.json` once, then loops over every frame of `video1.mp4` drawing the *same* two lines on each one via `cv.imshow`, to verify interactively that the calibration holds for the whole clip.

- **`get_frame` / `draw_fixed_lanes_on_frame`** (5.4) — because a `cv.imshow` window closes without leaving a trace in the notebook, this cell grabs two specific frames (the first frame and one from the middle of the clip) with `cv.VideoCapture.set(cv.CAP_PROP_POS_FRAMES, ...)`, overlays the fixed lines, and displays them inline with `show_img` (Matplotlib) — so the verification result is actually visible when reading the notebook, not just when running it live.

## 8. Section 6 — Cars per lane detection

With both a car detector (section 3/4) and fixed reference lines (section 5) available, the last step is to combine them: for every detected car, decide whether it's in the left lane, the right lane, or the same ("ego") lane as the camera car, and surface that as an on-screen readout.

### 8.1 Choosing a representative point per car

A detected car is a bounding box, not a point. The **bottom-center** of the box — `(x, y + h/2)` in Roboflow's center-based box format — is used as the car's position, rather than the box's geometric center. The bottom edge of the box is where the car actually touches the road, which is a better proxy for "which lane is this car in" than the middle of the box (which, for a car photographed at an angle, can visually overlap the neighboring lane).

### 8.2 Classifying a point against a line

`side_sign(point, line_p1, line_p2)` computes the 2D cross product of the line's direction vector and the vector from `line_p1` to `point`:

```python
(x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
```

Its **sign** tells you which side of the (infinite) line the point falls on; its magnitude is proportional to the perpendicular distance (unused here — only the side matters).

### 8.3 `classify_car_lane`: making the sign convention robust

A naive version would hard-code "negative means right of the left line, positive means left of it" — but that sign depends on the order in which the calibration points were clicked in section 5.1 (top-first vs. bottom-first), which is exactly the kind of implicit assumption that breaks silently on the next calibration run.

Instead, `classify_car_lane` calibrates the sign convention dynamically, using a point that is *always* inside the ego lane by construction: the bottom-center of the frame, directly below the camera (`ego_ref = (W / 2, H - 1)`). For both the left and right line, it compares the sign of the car's point against the sign of that reference point:

```python
if car_side_left != ego_side_left:   return "left"
if car_side_right != ego_side_right: return "right"
return "ego"
```

A car is classified as **left** if it's on the opposite side of the left line from the ego reference, **right** under the mirrored condition on the right line, and **ego** (same lane as the camera car) otherwise. This makes the classification correct regardless of click order during calibration.

### 8.4 The on-screen HUD

`draw_lane_hud(frame, left_count, right_count, car_in_front)` renders three independent labels, each with a black outline plus a colored fill so they stay legible over any background:

- top-left corner: `<- {left_count} cars`
- top-right corner: `{right_count} cars ->` (right-aligned using `cv.getTextSize` so it never runs off the edge of the frame regardless of the digit count)
- top-center: `You have a car in front of you.` / `You don't have a car in front of you.`, depending on whether at least one car was classified as `"ego"`.

### 8.5 Testing

- **6.0** ensures three reference frames exist (`video-cap.png`, plus `video-cap2.png` / `video-cap3.png` auto-captured from later in `video1.mp4` if missing) so the classification can be checked on more than one traffic scene.
- **6.2** runs detection + classification + HUD on those three static frames and prints the result inline with `show_img` — the same "print it into the notebook" approach used for the section-5 verification.
- **6.3** runs the same pipeline live on the full video, reusing the `frame_skip` strategy from section 4. The preview window is capped at 1280 px wide (`display_max_width`): the source video is 1920×1080, and on a screen narrower than that a native-resolution `cv.imshow` window opens larger than the visible desktop, silently clipping whatever sits at the frame's right edge — which, after this change, is exactly where the right-lane HUD text lives. Scaling the *display* copy down (detection and classification still run on the full-resolution frame) guarantees the whole HUD stays on screen regardless of monitor size.

## 9. Design decisions and trade-offs, summarized

| Decision | Why |
|---|---|
| Fixed lane lines for video, recomputed per image for stills | Camera PoV is static within a video; recomputing per frame is redundant cost and adds jitter for zero benefit. |
| Bottom-center of the car's box as its position | Best available proxy for road contact point given only a 2D bounding box. |
| Ego-reference-based sign comparison instead of a hard-coded sign | Removes a hidden dependency on the click order used during manual calibration. |
| `frame_skip` instead of calling the model every frame | Roboflow inference is a network call; skipping frames trades a bounded amount of box staleness for an 80% cut in API calls. |
| Pixel-coordinate JSON for calibrated lines | Simple, human-readable, trivial to reload — no re-derivation from Hough parameters needed. |
| Capped preview window width in 6.3 | Prevents the OS from clipping the frame (and the HUD) when the source video is wider than the screen. |

## 10. Known limitations

- Calibration is per camera position: if the camera is moved or a different vehicle is used, `lane_lines.json` must be redrawn (there is no automatic re-calibration or drift detection).
- The car detector and the lane classification are not validated against a labeled ground truth — results are qualitative (see README § Results).
- The lane model only distinguishes 3 zones (left / ego / right); it doesn't generalize to roads with more than the driving lane's immediate neighbors.
- Detections between API calls (`frame_skip`) are stale boxes, not predictions — there's no motion model to interpolate them.

## 11. Possible future work

See README § *Possible next steps* for the shortlist (tracking across frames, auto re-calibration, quantitative accuracy metrics, multi-lane support).
