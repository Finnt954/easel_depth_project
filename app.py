"""Upload an image and compare the heightmaps three depth models produce."""
import os
import uuid

import matplotlib
matplotlib.use("Agg")  # draw to files; a web server has no display
import matplotlib.pyplot as plt
from flask import Flask, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

from depth_utils import clean_heightmap, normalize_depth
from models import MODELS, predict_depth

OUTPUT_FOLDER = os.path.join("static", "outputs")
MAX_SIDE = 1536  # shrink bigger photos so the cleanup stays fast

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB uploads


def save_image(array, run_id, name, kind, cmap):
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    filename = f"{run_id}_{name.replace(' ', '_').lower()}_{kind}.png"
    plt.imsave(os.path.join(OUTPUT_FOLDER, filename), array, cmap=cmap, vmin=0, vmax=1)
    return f"outputs/{filename}"


def show_form(error=None):
    page = render_template("index.html", models=MODELS, error=error)
    return page, 400 if error else 200


@app.route("/")
def index():
    return show_form()


@app.route("/run", methods=["POST"])
def run():
    upload = request.files.get("image")
    if upload is None or upload.filename == "":
        return show_form("Choose an image first.")
    chosen = [name for name in MODELS if name in request.form.getlist("models")]
    if not chosen:
        return show_form("Choose at least one model.")
    try:
        image = ImageOps.exif_transpose(Image.open(upload.stream)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return show_form("That file isn't a readable image.")
    image.thumbnail((MAX_SIDE, MAX_SIDE))

    run_id = uuid.uuid4().hex[:8]  # keeps one run from overwriting another
    results = []
    for name in chosen:
        try:
            depth, seconds = predict_depth(name, image)
            height = normalize_depth(depth, MODELS[name]["larger_is_farther"])
            results.append({
                "name": name,
                "seconds": seconds,
                "depth_map": save_image(height, run_id, name, "depth", "inferno"),
                "heightmap": save_image(
                    clean_heightmap(height), run_id, name, "heightmap", "gray"),
            })
        except Exception:
            app.logger.exception("%s failed", name)
            results.append({"name": name, "error": "Couldn't run. See the terminal."})
    return render_template("results.html", results=results)


if __name__ == "__main__":
    app.run(port=5001)
