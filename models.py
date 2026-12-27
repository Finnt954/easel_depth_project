"""Load the depth models and run them on an image."""
import threading
import time
from functools import lru_cache

import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

# larger_is_farther: True if the model outputs distance, so it must be flipped.
MODELS = {
    "Depth Anything v2": {
        "id": "depth-anything/Depth-Anything-V2-Base-hf",
        "larger_is_farther": False,
    },
    "Apple Depth Pro": {"id": "apple/DepthPro-hf", "larger_is_farther": True},
    "ZoeDepth": {"id": "Intel/zoedepth-nyu", "larger_is_farther": True},
}

# Loading two models at once can leave one with empty weights, so take turns.
load_lock = threading.Lock()


@lru_cache(maxsize=None)
def load_model(name):
    """Load a model the first time it is used, then keep it in memory."""
    model_id = MODELS[name]["id"]
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    # Depth Pro is stored in half precision, which many CPUs handle poorly.
    return processor, model.float().eval()


def predict_depth(name, image):
    """Return a depth map the size of the image, and the model's run time."""
    with load_lock:
        processor, model = load_model(name)
    inputs = processor(images=image, return_tensors="pt")

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model(**inputs)
    seconds = time.perf_counter() - start

    size = [(image.height, image.width)]
    options = {"target_sizes": size}
    if name == "ZoeDepth":
        # Zoe's processor pads the image. It needs the original size to crop
        # that padding off again; otherwise it shows up as a bright border.
        options["source_sizes"] = size
    result = processor.post_process_depth_estimation(outputs, **options)[0]
    return result["predicted_depth"].squeeze().cpu().numpy(), seconds
