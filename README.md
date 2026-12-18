# seamfix

Lossless seam and illumination correction for stitched optical-microscope images.

Large-area microscope scans are built by stitching a grid of camera frames. When the sample is lit by a single small light source, every frame has the same uneven brightness, and the stitched image shows a visible grid. A small rotation between the camera and the stage also breaks straight features at frame edges. seamfix removes both effects without discarding or interpolating any pixel. Every correction it applies is saved, so the original image can be rebuilt bit-for-bit.

## Features

- **Frame-grid detection**: finds the camera-frame size automatically, or accepts it as a parameter.
- **Flat-field correction**: estimates the illumination pattern shared by all frames and divides it out.
- **Per-material correction**: learns a separate illumination pattern for materials that reflect light differently (for example, metal contacts and thin films).
- **Edge matching**: evens out brightness across every frame boundary, tapering the correction towards the frame centre.
- **Saturation handling**: leaves clipped (saturated) pixels exactly as recorded.
- **Lossless alignment**: corrects the camera rotation by moving whole pixels only. Rotation is measured separately along x and y.
- **Exact reversibility**: `restore.py` rebuilds the original image from the output and the saved correction maps.
- **Per-image report**: frame size, rotation, grid-pattern strength before and after, defect counts and pixel accounting.

## Requirements

- Python 3.8 or newer
- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/)
- [OpenCV](https://pypi.org/project/opencv-python/) (`opencv-python`)

## Installation

1. Clone the repository.

   ```bash
   git clone https://github.com/<nandan-ravichandran>/seamfix.git
   cd seamfix
   ```

2. (Optional) Create and activate a virtual environment.

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

3. Install the dependencies.

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Prepare the input

Put the stitched images in a folder, for example `images/`. Supported formats are BMP, PNG, TIFF and JPEG. Lossless formats (BMP, PNG, TIFF) are recommended, because JPEG compression has already discarded detail before correction.

### 2. Run the correction

```bash
python seamfix/seamfix.py images/ -o output/
```

You can pass a folder, one or more image files, or a mix of both. Each image is processed independently, and a summary line is printed for each.

### 3. Review the output

```
output/
├── <name>_final_16bit.png      corrected image, full precision (use for analysis)
├── <name>_final_8bit.png       corrected image, original brightness (use for viewing)
├── report.csv                  per-image results
└── correction_maps/            everything needed to undo the correction
    ├── <name>_flatfield.npy
    ├── <name>_material_flats.npy
    ├── <name>_materials.png
    ├── <name>_seamlevel.npz
    ├── <name>_shifts.json
    ├── <name>_tilegain.npy
    ├── <name>_clipped_mask.png
    └── <name>_meta.json
```

Keep `correction_maps/` with the corrected images. Without it, the original cannot be rebuilt.

### 4. Verify that no data was lost

```bash
python seamfix/restore.py output/ <name> -o restored.png --compare images/<name>.bmp
```

`<name>` is the input file name without its extension. With `--compare`, the script reports whether the rebuilt image matches the original exactly, for example:

```
rebuilt image identical to the original: True (0 of 5183640 pixels differ)
```

`restore.py` imports from `seamfix.py`, so keep both files in the same folder.

## Options

| Option | Description |
|---|---|
| `-o`, `--out DIR` | Output folder (default: `seamfix_out`). |
| `--tile WxH` | Frame size in pixels, e.g. `102x77`. Use it when you know the size or detection fails. |
| `--angle DEG` | Camera rotation in degrees, applied to both axes. By default it is measured from each image. |
| `--flat FILE` | Stitched scan of a blank, uniform area (or a saved `*_flatfield.npy`) to use as the illumination reference. |
| `--no-align` | Correct brightness only; skip the rotation step. |
| `--no-materials` | Use one illumination pattern for all materials. |
| `--no-level` | Skip edge matching across frame boundaries. |
| `--tile-gains` | Also apply one brightness factor per frame. Useful only when exposure varies from frame to frame. |

### Examples

```bash
# Process a whole folder
python seamfix/seamfix.py images/ -o output/

# Process specific files with a known frame size
python seamfix/seamfix.py scan1.bmp scan2.bmp -o output/ --tile 102x77

# Use a blank-area calibration scan as the illumination reference
python seamfix/seamfix.py images/ -o output/ --flat blank_scan.bmp
```

## Report

`report.csv` contains one row per image. The most useful columns are:

| Column | Meaning |
|---|---|
| `tile_w`, `tile_h` | Detected frame size in pixels. |
| `angle_deg`, `angle_row_deg` | Measured rotation along columns and rows. |
| `tile_pattern_before_pct`, `tile_pattern_after_pct` | Strength of the repeating frame pattern, in % brightness. Lower is better. |
| `material_maps` | Number of materials that received their own illumination map. |
| `clipped_pct` | Share of the image that was saturated and left unchanged. |
| `pixels_kept`, `pixels_total` | Pixel accounting after alignment. The two values should be equal. |
| `specks_original`, `specks_aligned` | Count of small dark features before and after. Similar values mean no detail was removed. |
| `input_lossy_jpeg` | `True` if the input was JPEG. |

## Assumptions and limitations

seamfix is designed for scans from a stage-and-camera microscope whose stitching software places frames edge to edge. It is not a general-purpose stitching tool.

- **Frame layout**: frames must not overlap. The grid must start at the top-left corner, so the image is a whole number of frames wide and tall.
- **Frame size**: 102 × 77 px and 410 × 307 px are recognised directly. Other sizes are detected from the image, which is less reliable, so pass `--tile` when the size is known.
- **Rotation measurement**: the rotation is measured from structure that crosses frame edges. In a batch, images with too little structure use the median rotation of the other images. Otherwise, pass `--angle`.
- **Few frames**: images with only a few dozen frames give a weaker illumination estimate. A blank-area scan supplied with `--flat` gives the best result.
- **Highly reflective surfaces**: metal contacts can keep some soft brightness variation, because the light source reflects at slightly different angles in each frame.
- **Lossless alignment**: because pixels are moved only in whole steps, straight features can keep steps of at most 1 px.
- **Large frames**: processing time grows with frame size. Images with large frames (for example 410 × 307 px) can take considerably longer than the standard 102 × 77 px frames.

## Project structure

```
seamfix/
├── seamfix/
│   ├── seamfix.py      correction pipeline and command-line interface
│   └── restore.py      exact reconstruction of the original image
├── requirements.txt
└── README.md
```
