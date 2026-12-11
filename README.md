# Classical Product Vision

Find, label, and count products in a single photo with OpenCV and NumPy. The app runs locally in Chrome and uses colour examples you pick in the photo. It uses classical computer vision and requires no training data, pretrained models, or GPU.

## Demo

The recording shows photo upload, colour picking, and detection on fruit and eggs.

https://github.com/user-attachments/assets/ea268e83-b12c-49f2-ba28-9addbb3d1053

[Open the original MP4](demo.mp4)

## Run locally

Install Python 3.12 and run these commands from the repository folder.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python product_app.py
```

Open the URL printed in the terminal, usually `http://127.0.0.1:8766`. On Windows, use `py -3.12 -m venv .venv`, then replace `.venv/bin/python` with `.venv\Scripts\python.exe`. If the app runs on an SSH server, forward port **8766** and open the forwarded URL in Chrome.

1. Choose a photo.
2. Enter a product name and click a clearly visible patch of its colour. A single sample can find multiple matching objects. Add another sample under the same name if the objects have different shades.
3. Add a name and colour sample for each product you want to find, then select **Run detection**.
4. Review the labels and counts. Download the annotated image or detections CSV. The app also stores these in `outputs/browser/`.

## How it works

```mermaid
flowchart LR
    A["Upload photo"] --> C["Match colours across the photo"]
    B["Pick colour samples"] --> C
    C --> D["Find connected regions"]
    D --> E["Split touching regions where possible"]
    E --> F["Label regions and suppress overlapping boxes"]
    F --> G["Show counts, boxes, and CSV"]
```

- The app reads hue, saturation, and brightness from a small patch around each click. The click supplies a colour example. Box positions come from the regions the app finds across the image.
- The detector filters strong texture in muted areas, removes small regions, and fills small gaps. It can use peaks in a distance map to split touching objects.
- Each region gets the label with the most colour votes. The app marks mixed regions **Unclear** when the vote is weak. Non-maximum suppression keeps the box with better colour coverage when two same-label boxes strongly overlap.

Results depend on how distinct the product colours are from each other and from the background. Heavy overlap, shadows, and similar colours can cause misses or extra boxes. Try a plain background and even light.

## Run from the command line

The example photo contains three apples and three mandarins. The app labels the mandarins **Orange**. See the [input photo](examples/apples_and_mandarins.jpg), [annotated image](outputs/example/annotated.jpg), and [detections CSV](outputs/example/apples_and_mandarins.csv). [Photo source on Jimoty](https://jmty.jp/aichi/sale-food/article-1mkoy5).

```bash
.venv/bin/python detect.py examples/apples_and_mandarins.jpg \
  --min-saturation 100 --min-area .007 \
  --sample Apple:255,94 --sample Apple:245,130 \
  --sample Orange:138,215 --sample Orange:365,126
```

For your own products, pass sample points as `LABEL:X,Y` in original image pixels.

```bash
.venv/bin/python detect.py photo.jpg --sample bottle:120,80 --sample carton:510,220
```

The command saves `outputs/annotated.jpg` and `outputs/detections.csv`. Each CSV row contains the label, bounding box in original photo pixels, and colour vote share. The vote share measures how strongly a region matches its chosen label.
