import torch
from config import NUM_FRAMES, NUM_STEPS, SEED, DEVICE


def generate_frames(pipe, prompt, num_frames):
    frames = []

    for i in range(num_frames):
        generator = torch.Generator(device=DEVICE).manual_seed(SEED + i)

        image = pipe(prompt, num_inference_steps=NUM_STEPS, generator=generator).images[
            0
        ]

        frames.append(image)

    return frames
