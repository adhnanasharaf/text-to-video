import torch

# Auto-detect device
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

DTYPE = torch.float16 if DEVICE != "cpu" else torch.float32

IMAGE_MODEL = "runwayml/stable-diffusion-v1-5"
VIDEO_MODEL = "stabilityai/stable-video-diffusion-img2vid"

NUM_FRAMES = 40  # 40 frames
FPS = 8  # 40 / 8 = 5 seconds

NUM_STEPS = 30
SEED = 42

OUTPUT_PATH = "examples/output.mp4"
