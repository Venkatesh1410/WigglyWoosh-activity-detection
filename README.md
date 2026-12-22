# WigglyWoosh activity detection

Dog activity is labelled Active or Static from a video and a collar IMU. A pretrained YOLOv8n model finds the dog. Motion inside that box is fused with accelerometer and gyroscope energy, and the result is written to a timeline sampled every 500 ms.

## Files

- [run_pipeline.py](./run_pipeline.py) — inference pipeline
- [solution.md](./solution.md) — method
- [timeline.json](./timeline.json) — sample timeline from the challenge run, 0 ms to 22000 ms
- [requirements.txt](./requirements.txt) — Python packages

The challenge video and IMU file are not in this repository. The sample timeline was produced from those files. `yolov8n.pt` is downloaded by Ultralytics on the first run.

## Approach

1. YOLOv8n localizes the dog. COCO class 16 is the dog class. Inference runs every 10 frames.
2. The last box is kept for 30 frames when a detection is missed.
3. Motion is the mean grayscale frame difference inside that box.
4. If no valid box is available, motion is measured on the full frame.
5. ROI motion and full-frame motion are normalized separately.
6. IMU confidence comes from accelerometer magnitude and gyroscope magnitude.
7. While both streams exist, confidence is `0.7 * video + 0.3 * IMU`. After the IMU ends, the score is video only.
8. Confidence of 0.25 or higher is Active. Below that is Static.

## Output

Each timeline entry looks like this:

```json
{
  "timestamp_ms": 500,
  "activity": "Active",
  "confidence": 0.82
}
```

## Run

```bash
pip install -r requirements.txt
python run_pipeline.py Dog_Video.mp4 collar_imu.csv
```

The IMU CSV needs these columns: `timestamp_ms`, `accel_x`, `accel_y`, `accel_z`, `gyro_x`, `gyro_y`, `gyro_z`.

This writes `timeline.json`.
