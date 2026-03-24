# TakTak CLI

A tool to automatically crop videos based on audio peaks (e.g., snaps, claps, or hits). It detects transients in the audio track and extracts a window around each peak, stitching them together into a "snappy" montage.

## Features
- Automatic audio peak/onset detection.
- Customizable "before" and "after" windows for each peak.
- Automatic merging of overlapping segments.
- High-quality video output.

## Installation

### Prerequisites
- Python 3.7+
- FFmpeg (required by `librosa` and `moviepy`)

### Setup
1. Clone the repository or download the script.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

```bash
python taktak.py input.mp4 [options]
```

## Example Reel 
[Snapp ASMR video](https://youtube.com/shorts/Fd-eeWaTFGk?feature=share)

### Options
- `input`: Path to the input video file.
- `-o`, `--output`: Path to the output video file (default: `output.mp4`).
- `-b`, `--before`: Milliseconds to include before each peak (default: 100).
- `-a`, `--after`: Milliseconds to include after each peak (default: 100).
- `-t`, `--threshold`: Sensitivity for peak detection (0.0 to 1.0, default: 0.3). Lower values find more peaks.

### Example
To create a very fast "cut-cut-cut" video with 50ms before and 50ms after each snap:
```bash
python taktak.py my_video.mp4 -b 50 -a 50 -t 0.5 -o snappy_montage.mp4
```

## How it works
1. **Audio Extraction**: Uses `librosa` to analyze the audio transients.
2. **Peak Detection**: Identifies "onsets" using spectral flux onset strength.
3. **Windowing**: For each peak at time $T$, it marks a segment $[T - before, T + after]$.
4. **Merging**: If segments overlap, they are merged to ensure smooth playback.
5. **Editing**: Uses `moviepy` to slice the video and concatenate the segments.
