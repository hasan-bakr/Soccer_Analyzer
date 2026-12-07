# Soccer Analyzer

See the [documentation index](docs/README.md) for setup, design, camera calibration and validation.

Independent multi-camera ball tracking workspace. The Python package contains UKF, IMM, measurement selection and offline refinement.

Install dependencies with `python -m pip install -e '.[test]'`. Add the optional `inference` extra for detector integration.

The offline replay entry point accepts timestamped observations as JSONL. Each row requires `timestamp_s` and `observations`. Each observation supplies `camera_id`, `pixel_xy` in the source frame and `confidence`. Rows may carry a `stereo_seed` in positive-up world metres and optional player observations. Supply the camera calibration for that recording using `--calibration`. The synthetic calibration under `tests/fixtures` illustrates the schema for two cameras, named `cam1` and `cam2`.

```bash
python tools/ball_tracking/replay_imm_offline.py \
  --input data/observations.jsonl \
  --calibration assets/cameras.json \
  --output outputs/replay
```

For measurement selection, add `--measurement-selection` and supply each observed camera's original dimensions, such as `--camera-size cam1 1920 1080 --camera-size cam2 1920 1080`.

For a first real run, use synchronized views of the same match with a documented license and calibrate both cameras. Record the source URL, license, timestamps and any sync offsets alongside the data. A detector and an observation extraction pipeline for that footage still need to be selected.
