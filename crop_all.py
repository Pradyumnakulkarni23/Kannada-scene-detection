import os
import subprocess
import cv2

print("=" * 70)
print("MODALITY 1: VISUAL (VIDEO PROCESSING)")
print("=" * 70)

print("\n[Step 1: Video Loading]")
print(" -> Task      : Load raw videos from dataset.")
print(" -> Algorithm : OpenCV VideoCapture")

print("\n[Step 2: Video Standardization]")
print(" -> Task      : Convert videos to uniform 720p resolution.")
print(" -> Algorithm : FFmpeg Video Scaling")

print("\n[Step 3: Subtitle Removal]")
print(" -> Task      : Remove subtitle/ticker regions.")
print(" -> Algorithm : FFmpeg Crop Filter")

print("\n[Step 4: Format Conversion]")
print(" -> Task      : Convert videos into .mp4 format.")
print(" -> Algorithm : FFmpeg Encoding")

print("\n[Step 5: Class-wise Organization]")
print(" -> Task      : Store processed videos in class folders.")
print(" -> Structure : cropped_videos/fire, accident, crowd")

# ===== PATHS =====
INPUT_ROOT = r"C:\shreyas-dataset\raw_videos"

OUTPUT_ROOT = r"C:\shreyas-dataset\cropped_videos"

VIDEO_EXTENSIONS = (
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm"
)

os.makedirs(OUTPUT_ROOT, exist_ok=True)

# ===== PROCESS ALL CLASSES =====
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

    # ===== PROCESS VIDEOS =====
    for file in os.listdir(class_input_path):

        if not file.lower().endswith(VIDEO_EXTENSIONS):
            continue

        input_file = os.path.join(
            class_input_path,
            file
        )

        output_file = os.path.join(
            class_output_path,
            file.rsplit(".", 1)[0] + ".mp4"
        )

        # ===== SKIP EXISTING =====
        if os.path.exists(output_file):

            

            continue

        print(f"\nProcessing [{class_name}] -> {file}")

        # ===== READ VIDEO =====
        cap = cv2.VideoCapture(input_file)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        cap.release()

        # ===== DETERMINE VIDEO TYPE =====
        if height > width:

            crop_filter = (
                "crop=in_w:in_h-180:0:0,"
                "scale=720:1280"
            )

        else:

            crop_filter = (
                "crop=in_w:in_h-140:0:0,"
                "scale=1280:720"
            )

        # ===== FFMPEG =====
        ffmpeg_cmd = (
            f'ffmpeg -i "{input_file}" '
            f'-vf "{crop_filter}" '
            f'-c:v libx264 '
            f'-preset ultrafast '
            f'-crf 28 '
            f'-c:a aac '
            f'"{output_file}" -y'
        )

        try:

            subprocess.call(
                ffmpeg_cmd,
                shell=True
            )

            print("Saved:", output_file)

        except:

            print("Skipping broken video:", file)

print("\n[OK] VIDEO PREPROCESSING COMPLETED.")