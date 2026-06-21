import os
import subprocess

print("=" * 70)
print("VIDEO SEGMENTATION PIPELINE")
print("=" * 70)

print("\n[Step 1: Video Loading]")
print(" -> Task      : Load cropped videos.")
print(" -> Algorithm : FFmpeg")

print("\n[Step 2: Duration Analysis]")
print(" -> Task      : Analyze video duration.")
print(" -> Algorithm : FFprobe")

print("\n[Step 3: Video Segmentation]")
print(" -> Task      : Split long videos into 20-sec clips.")
print(" -> Algorithm : FFmpeg Temporal Segmentation")

print("\n[Step 4: Short Video Handling]")
print(" -> Task      : Copy videos <=20 sec directly.")
print(" -> Algorithm : FFmpeg Encoding")

print("\n[Step 5: Class-wise Organization]")
print(" -> Task      : Store clips in class folders.")
print(" -> Structure : clips/fire, accident, crowd")

# =========================================================
# PATHS
# =========================================================

INPUT_ROOT = r"C:\shreyas-dataset\cropped_videos"

OUTPUT_ROOT = r"C:\shreyas-dataset\clips"

MAX_DURATION = 20

VIDEO_EXTENSIONS = (
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm"
)

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# =========================================================
# PROCESS CLASSES
# =========================================================

for class_name in os.listdir(INPUT_ROOT):

    class_input_path = os.path.join(
        INPUT_ROOT,
        class_name
    )

    if not os.path.isdir(class_input_path):
        continue

    class_output_path = os.path.join(
        OUTPUT_ROOT,
        class_name
    )

    os.makedirs(class_output_path, exist_ok=True)

    clip_count = 1

    # =====================================================
    # PROCESS VIDEOS
    # =====================================================

    for file in os.listdir(class_input_path):

        if not file.lower().endswith(VIDEO_EXTENSIONS):
            continue

        video_path = os.path.join(
            class_input_path,
            file
        )

        # =================================================
        # GET VIDEO DURATION
        # =================================================

        probe_cmd = (
            f'ffprobe -i "{video_path}" '
            f'-show_entries format=duration '
            f'-v quiet '
            f'-of csv="p=0"'
        )

        try:

            duration = float(
                subprocess.check_output(
                    probe_cmd,
                    shell=True
                ).decode().strip()
            )

        except:

            continue

        # =================================================
        # SHORT VIDEOS (<=20 sec)
        # =================================================

        if duration <= MAX_DURATION:

            output_file = os.path.join(
                class_output_path,
                f"{class_name}_{clip_count:03d}.mp4"
            )

            # ===== SKIP EXISTING =====

            if os.path.exists(output_file):

                clip_count += 1

                continue

            ffmpeg_cmd = (
                f'ffmpeg -i "{video_path}" '
                f'-c:v libx264 '
                f'-preset ultrafast '
                f'-crf 28 '
                f'-c:a aac '
                f'"{output_file}" -y'
            )

            subprocess.call(
                ffmpeg_cmd,
                shell=True
            )

            print("Copied Short Video:", output_file)

            clip_count += 1

        # =================================================
        # LONG VIDEOS (>20 sec)
        # =================================================

        else:

            start = 0

            while start < duration:

                output_file = os.path.join(
                    class_output_path,
                    f"{class_name}_{clip_count:03d}.mp4"
                )

                # ===== SKIP EXISTING =====

                if os.path.exists(output_file):

                    start += MAX_DURATION

                    clip_count += 1

                    continue

                ffmpeg_cmd = (
                    f'ffmpeg -i "{video_path}" '
                    f'-ss {start} '
                    f'-t {MAX_DURATION} '
                    f'-c:v libx264 '
                    f'-preset ultrafast '
                    f'-crf 28 '
                    f'-c:a aac '
                    f'"{output_file}" -y'
                )

                subprocess.call(
                    ffmpeg_cmd,
                    shell=True
                )

                print("Created Clip:", output_file)

                start += MAX_DURATION

                clip_count += 1

print("\n[OK] VIDEO SEGMENTATION COMPLETED.")