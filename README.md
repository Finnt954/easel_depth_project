# Depth Model Comparison for CNC Carving

A Flask app that compares AI models that turn a 2D image into a heightmap for CNC carving. Upload one image and see each model's depth map, a cleaned heightmap and how long the model took.

![Input, depth maps and cleaned heightmaps for three models](images/comparison.png)

*Brighter means closer to the camera, so it is carved higher. This figure applies the current cleanup to depth maps recovered from my original screenshots in `images/`.*

## Results

One test image on a MacBook Pro CPU:

| Model | Time | What I saw |
| --- | --- | --- |
| Depth Anything v2 (Base) | 0.39 s | Fastest, with the cleanest background |
| Apple Depth Pro | Not timed yet | Close to Depth Anything in quality; much larger model |
| ZoeDepth (NYU) | 1.72 s | Strong relief, but the background and outline are uneven |

**Depth Anything v2 was the best fit here.** This is one image, so treat it as a first look and not a benchmark.

## How it works

1. **Predict:** each model estimates depth for every pixel. ZoeDepth's padding is cropped off.
2. **Orient:** Depth Anything v2 gives larger values to closer points. Depth Pro and ZoeDepth output distance, so their maps are flipped, or they would carve inside out.
3. **Level:** fit a plane to the edge of the image and subtract it, because models often see a flat board as tilted.
4. **Find the subject:** keep pixels that are high overall or higher than their surroundings, then fill the inside so grooves stay smooth.
5. **Sharpen:** boost ridges and grooves, then scale the subject to 0.2-1.0 above a background of 0.

## Run it

```bash
git clone https://github.com/Finnt954/easel_depth_project.git
cd easel_depth_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m flask run --port 5001
```

On Windows, use `python -m venv .venv` and `.venv\Scripts\activate` for the third and fourth lines.

Open http://127.0.0.1:5001 and upload `images/sample_image.png`. The first run downloads each model you tick, so it is slow. Progress shows in the terminal.

Apple Depth Pro is about a 2 GB download and needs several GB of free memory. Untick it for a quicker first run.

Run the tests with `pip install pytest` and `python -m pytest`.

## Files

- `app.py`: the web app
- `models.py`: loads and runs the depth models
- `depth_utils.py`: orientation and cleanup
- `test_depth_utils.py`: tests for the cleanup
- `pipeline.ipynb`: runs one model step by step

## Limitations

- The cleanup settings were tuned on one image. It expects a subject on a fairly plain background.
- Heightmaps are 8-bit, which can leave visible steps in deep carvings.
- Each model has its own license. Check it before any commercial use.

Built with AI coding assistance.
