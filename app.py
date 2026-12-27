"""Upload an image and compare the heightmaps three depth models produce."""
import os
import time
import uuid
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")  # draw to files; a web server has no display
import matplotlib.pyplot as plt
import torch
from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from depth_utils import clean_heightmap, normalize_depth

OUTPUT_FOLDER = os.path.join("static", "outputs")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB uploads

# larger_is_farther: True if the model outputs distance, so it must be flipped.
# threshold: background cutoff, picked by eye on images/sample_image.png.
MODELS = {
    "Apple Depth Pro": {"id": None, "larger_is_farther": True, "threshold": 0.36},
    "Depth Anything v2": {
        "id": "depth-anything/Depth-Anything-V2-Base-hf",
        "larger_is_farther": False,
        "threshold": 0.21,
    },
    "ZoeDepth": {
        "id": "Intel/zoedepth-nyu",
        "larger_is_farther": True,
        "threshold": 0.21,
    },
}


@lru_cache(maxsize=None)
def load_model(name):
    """Load a model the first time it is used, then keep it in memory."""
    if name == "Apple Depth Pro":
        from depth_pro import create_model_and_transforms

        model, transform = create_model_and_transforms(device=torch.device("cpu"))
        return transform, model.eval()

    model_id = MODELS[name]["id"]
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    return processor, model.eval()


def predict_depth(name, image):
    """Return the raw 2D depth map and how long the model took, in seconds."""
    prepare, model = load_model(name)
    if name == "Apple Depth Pro":
        inputs = prepare(image)
        start = time.perf_counter()
        with torch.no_grad():
            depth = model.infer(inputs)["depth"]
    else:
        inputs = prepare(images=image, return_tensors="pt")
        start = time.perf_counter()
        with torch.no_grad():
            depth = model(**inputs).predicted_depth
    seconds = time.perf_counter() - start
    return depth.squeeze().cpu().numpy(), seconds


def save_image(array, run_id, name, kind, cmap):
    filename = f"{run_id}_{name.replace(' ', '_').lower()}_{kind}.png"
    path = os.path.join(OUTPUT_FOLDER, filename)
    plt.imsave(path, array, cmap=cmap, vmin=0, vmax=1)
    return f"outputs/{filename}"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/run", methods=["POST"])
def run():
    upload = request.files.get("image")
    if upload is None or upload.filename == "":
        return render_template("index.html", error="Choose an image first."), 400
    try:
        image = Image.open(upload.stream).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return render_template("index.html", error="That file isn't a readable image."), 400

    run_id = uuid.uuid4().hex[:8]  # keeps one run from overwriting another
    results = []
    for name, settings in MODELS.items():
        try:
            depth, seconds = predict_depth(name, image)
        except Exception:
            app.logger.exception("%s failed", name)
            results.append({"name": name, "error": "Couldn't run. See the server log."})
            continue

        height = normalize_depth(depth, settings["larger_is_farther"])
        cleaned = clean_heightmap(height, threshold=settings["threshold"])
        results.append({
            "name": name,
            "seconds": seconds,
            "depth_map": save_image(height, run_id, name, "depth", "inferno"),
            "heightmap": save_image(cleaned, run_id, name, "heightmap", "gray"),
        })
    return render_template("results.html", results=results)


if __name__ == "__main__":
    app.run()
