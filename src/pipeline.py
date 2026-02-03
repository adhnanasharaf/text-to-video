import torch
from diffusers import StableDiffusionPipeline
from config import DEVICE, DTYPE, IMAGE_MODEL


def load_image_pipeline():
    pipe = StableDiffusionPipeline.from_pretrained(
        IMAGE_MODEL,
        torch_dtype=DTYPE,
        safety_checker=None,  # 🔥 DISABLE SAFETY
        requires_safety_checker=False,
    )

    pipe.to(DEVICE)
    pipe.enable_attention_slicing()

    return pipe
