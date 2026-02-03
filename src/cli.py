import argparse

from pipeline import load_image_pipeline
from frame_generator import generate_frames
from video_utils import frames_to_video
from config import OUTPUT_PATH, FPS


def main():
    parser = argparse.ArgumentParser(
        description="Text-to-Video Generator using Diffusion Models"
    )

    parser.add_argument(
        "--prompt", type=str, required=True, help="Text prompt to generate video"
    )

    parser.add_argument(
        "--output", type=str, default=OUTPUT_PATH, help="Output video path"
    )

    parser.add_argument("--fps", type=int, default=FPS, help="Frames per second")

    parser.add_argument(
        "--frames", type=int, default=40, help="Number of frames to generate"
    )

    args = parser.parse_args()

    print("🔹 Loading diffusion model...")
    pipe = load_image_pipeline()

    print("🔹 Generating frames...")
    frames = generate_frames(pipe, args.prompt, args.frames)

    print("🔹 Encoding video...")
    frames_to_video(frames, args.output, args.fps)

    print(f"✅ Video saved to {args.output}")


if __name__ == "__main__":
    main()
