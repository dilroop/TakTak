import argparse
import os
import sys
import numpy as np
import librosa
from scipy.signal import butter, filtfilt, find_peaks
from moviepy import VideoFileClip, concatenate_videoclips

# Example Usage:
# python taktak.py input.mp4 -b 50 -a 50 -t 0.3 -o snappy.mp4
# python taktak.py input.mp4  # Will prompt for before and after times

def highpass_filter(data, sr, cutoff=2000):
    """Applies a high-pass filter to emphasize snaps and cracks."""
    nyquist = 0.5 * sr
    normal_cutoff = cutoff / nyquist
    b, a = butter(1, normal_cutoff, btype='high', analog=False)
    return filtfilt(b, a, data)

def find_audio_peaks(video_path, threshold=0.3, before_ms=100, after_ms=100):
    """
    Analyzes the audio, enhances it for transients, and finds peak times.
    """
    print(f"[*] Analyzing audio from {video_path}...")
    
    # Load audio
    try:
        # Using sr=None to preserve original sample rate
        y, sr = librosa.load(video_path, sr=None)
    except Exception as e:
        print(f"[!] Error loading audio: {e}")
        return []

    # 1. Enhance Audio: High-pass filter to isolate clicks/snaps (> 2kHz)
    print("[*] Enhancing audio (High-pass filter)...")
    y_high = highpass_filter(y, sr, cutoff=2000)
    
    # 2. Get Onset Envelope on the filtered signal
    # We use a hop_length that gives us good time resolution
    hop_length = 512
    onset_env = librosa.onset.onset_strength(y=y_high, sr=sr, hop_length=hop_length)
    
    # Normalize envelope to [0, 1]
    max_val = np.max(onset_env)
    if max_val > 0:
        onset_env = onset_env / max_val
    
    # 3. Find Peaks (local maxima)
    # distance: minimum number of frames between peaks (e.g., 200ms)
    distance_frames = max(1, int(librosa.time_to_frames(0.2, sr=sr, hop_length=hop_length)))
    
    print(f"[*] Searching for peaks with threshold {threshold}...")
    peaks, properties = find_peaks(onset_env, height=threshold, distance=distance_frames)
    
    # Adaptive fallback: If no peaks found, try to find the most prominent ones
    if len(peaks) == 0:
        print("[!] No peaks found at current threshold. Attempting adaptive detection...")
        # Prominence ensures we find local "major" peaks even if they are quiet
        peaks, _ = find_peaks(onset_env, prominence=0.1, distance=distance_frames)
        
        if len(peaks) > 0:
            # If we found peaks via prominence, let's pick the top 20% by height
            heights = onset_env[peaks]
            adaptive_thresh = np.percentile(heights, 80) 
            peaks = peaks[heights >= adaptive_thresh]
            print(f"[*] Adaptive mode found {len(peaks)} prominent peaks.")

    peak_times = librosa.frames_to_time(peaks, sr=sr, hop_length=hop_length)
    print(f"[*] Total peaks identified: {len(peak_times)}")
    
    # Create segments [T - before, T + after]
    before_s = before_ms / 1000.0
    after_s = after_ms / 1000.0
    
    segments = []
    for pt in peak_times:
        start = max(0, pt - before_s)
        end = pt + after_s
        segments.append((start, end))
    
    # Merge overlapping segments
    if not segments:
        return []
    
    segments.sort()
    merged = [segments[0]]
    for current_start, current_end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if current_start < prev_end:
            # Overlap! Merge
            merged[-1] = (prev_start, max(prev_end, current_end))
        else:
            merged.append((current_start, current_end))
            
    return merged

def process_video(input_path, output_path, segments):
    """
    Cuts the video into segments and concatenates them.
    """
    if not segments:
        print("[!] No segments found to process.")
        return

    print(f"[*] Loading video {input_path}...")
    video = VideoFileClip(input_path)
    duration = video.duration
    
    clips = []
    for start, end in segments:
        if start >= duration:
            continue
        actual_end = min(end, duration)
        if actual_end <= start:
            continue
            
        print(f"[*] Adding segment: {start:.3f}s - {actual_end:.3f}s")
        clip = video.subclipped(start, actual_end)
        clips.append(clip)
    
    if not clips:
        print("[!] No valid clips to concatenate.")
        video.close()
        return

    print(f"[*] Concatenating {len(clips)} clips...")
    final_video = concatenate_videoclips(clips)
    
    print(f"[*] Writing output to {output_path}...")
    # MoviePy 2.x uses 'audio_codec' in write_videofile
    final_video.write_videofile(output_path, codec="libx264", audio_codec="aac")
    
    # Clean up
    video.close()
    for clip in clips:
        clip.close()
    final_video.close()
    print("[*] Done!")

def main():
    parser = argparse.ArgumentParser(description="TakTak CLI: Crop video based on audio peaks (snaps).")
    parser.add_argument("input", help="Path to input video file")
    parser.add_argument("-o", "--output", help="Path to output video file (default: same as input with -TakTak suffix)")
    parser.add_argument("-b", "--before", type=int, help="Milliseconds before peak")
    parser.add_argument("-a", "--after", type=int, help="Milliseconds after peak")
    parser.add_argument("-t", "--threshold", type=float, default=0.3, help="Peak detection threshold (0.0 to 1.0, default: 0.3)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"[!] Input file {args.input} does not exist.")
        sys.exit(1)
        
    # Generate default output path if not provided
    output_path = args.output
    if not output_path:
        base, ext = os.path.splitext(args.input)
        output_path = f"{base}-TakTak{ext}"
        
    before = args.before
    after = args.after
    
    # Prompt if not provided
    print("\n--- TakTak Interactive Config ---")
    if before is None:
        try:
            val = input("[?] Enter milliseconds BEFORE the peak [default 100]: ").strip()
            before = int(val) if val else 100
        except ValueError:
            print("[!] Invalid input, using default 100ms.")
            before = 100
            
    if after is None:
        try:
            val = input("[?] Enter milliseconds AFTER the peak [default 100]: ").strip()
            after = int(val) if val else 100
        except ValueError:
            print("[!] Invalid input, using default 100ms.")
            after = 100
    print("---------------------------------\n")
        
    segments = find_audio_peaks(args.input, threshold=args.threshold, before_ms=before, after_ms=after)
    process_video(args.input, output_path, segments)

if __name__ == "__main__":
    main()
