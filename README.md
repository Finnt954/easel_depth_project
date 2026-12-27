# Depth Model Comparison for CNC Carving

A Flask app that compares AI models that turn a 2D image into a heightmap for CNC carving. Upload one image and see each model's depth map, a cleaned heightmap and how long the model took.

![Input, depth maps and cleaned heightmaps for three models](images/comparison.png)

*Brighter means closer to the camera, so it is carved higher. This figure applies the current code to depth maps recovered from my original screenshots in `images/`.*

## Results

One test image, running on a CPU:

| Model | Time | What I saw |
| --- | --- | --- |
| Depth Anything v2 (Base) | 1.3 s | Cleanest split between carving and background |
| Apple Depth Pro | Not recorded | Good detail, but needs a higher background cutoff |
| ZoeDepth (NYU) | 5.0 s | Reads the image border as close, which breaks the cleanup |

**Depth Anything v2 was the best fit here.** This is one image, so treat it as a first look and not a benchmark.

## How it works

1. **Predict:** each model estimates depth for every pixel.
2. **Orient:** Depth Anything v2 gives larger values to closer points. Depth Pro and ZoeDepth output distance, so closer points are smaller. Those two maps are flipped, or they would carve inside out.
3. **Clean:** remove the background with a cutoff, then apply median and Gaussian filters to the full 2D image.
4. **Rescale:** map the subject to 0.35-1.0 so its edges stand above the background.

## Run it

```bash
git clone https://github.com/Finnt954/easel_depth_project.git
cd easel_depth_project
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 and upload `images/sample_image.png`. The first run downloads the models, so it is slow.

Apple Depth Pro is optional. Install it and download its checkpoint by following [Apple's instructions](https://github.com/apple/ml-depth-pro). Without it, the app still runs the other two models.

Run the tests with `pip install pytest` and `python -m pytest`.

## Files

- `app.py`: the web app
- `depth_utils.py`: orientation and cleanup
- `test_depth_utils.py`: tests for both
- `pipeline.ipynb`: runs and times one model
- `depth_anything_cleanup.ipynb`: the cleanup step on Depth Anything v2

## Limitations

- The background cutoffs were picked by eye on one image.
- Heightmaps are 8-bit, which can leave visible steps in deep carvings.
- Each model has its own license. Check it before any commercial use.

Built with AI coding assistance.
