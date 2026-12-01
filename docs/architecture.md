# Architecture

## Main parts

```text
textrecognizer_cli          textrecognizer_api
files and exit codes        HTTP, limits and responses
            \                    /
             v                  v
              textrecognizer engine
              images in, results out
                       |
                       v
           models/*.onnx + config.json

training/  ->  trains, checks and exports the models
               (the engine never imports it)
```

The engine works only with images in memory. It knows nothing about image files, HTTP,
PyTorch, docTR or the training code. A test starts a new Python process, imports the
engine and checks that none of the interface or training packages were loaded. The CLI
and API use the same `OCREngine.process()` method.

## How an image is processed

```text
PNG bytes
  -> check the size, decode, and put transparent areas on white
  -> RGB original
       |
       |-- READ
       |    optional preprocessing -> detector -> word boxes -> crops
       |    -> CRNN -> CTC decoding -> reading order -> words and boxes
       |
       `-- REDACT
            normal detection + rotated and padded views
            -> expand the regions by 30% -> mask -> inpaint the original
            -> detect again -> enlarge areas found again (up to 2 extra passes)
            -> redacted image, mask and any warning
```

Normal detection runs once and is shared by both paths. If optional preprocessing is
on, detection also runs on the original image. This means preprocessing cannot remove a
region that would have been found in the original.

## Engine files

| File | What it does |
|---|---|
| `engine.py` | Runs the full process and sorts words into reading order |
| `image_io.py` | Safely decodes and encodes PNG data in memory |
| `preprocessing.py` | Optional grayscale, scaling and sharpening, plus the input preparation each model needs |
| `detection.py` | Runs the detector, creates boxes and converts coordinates. `TextDetector` is the interface for swapping in another detector |
| `recognition.py` | Creates word crops, runs the CRNN, decodes its output and handles very wide crops |
| `views.py` | Adds the rotated, padded and tiled checks used for redaction |
| `redaction.py` | Creates masks, inpaints them and checks for remaining text |
| `runtime.py` | Creates ONNX Runtime sessions for CPU |
| `config.py` | Loads model settings, checks model checksums and stores engine settings |
| `types.py` | Defines results and expected errors |

## Main decisions

**Detection and recognition are separate.** IIIT-5K contains cropped words, not pages
with word locations, so it cannot train a page detector. A pretrained `fast_base` finds
the words, and a fine-tuned `crnn_mobilenet_v3_large` reads them.

**The detector export includes pooling and sigmoid.** docTR's usual ONNX export stops
before these steps. Including them gives the runtime the same probability map that
docTR uses to create boxes.

**Redaction does not depend on reading.** Every detected region is redacted, even if
the CRNN returns no text or the wrong text.

**Redaction uses the original image.** Optional preprocessing only affects a copy used
for detection and reading. Each repeat pass inpaints the original again using the
combined mask, so damage from inpainting does not build up.

**Coordinates are stored as fractions.** This lets regions from resized, rotated and
padded images be mapped back to the original. The final boxes are whole pixels, rounded
outward, in this order: `[top, left, bottom, right]`. Bottom and right are exclusive, so
`image[top:bottom, left:right]` contains the whole box.

**PyTorch is not needed to run the engine.** Pillow's bilinear resize differed from
docTR's by no more than 1 out of 255 for each colour value on the eight pages tested.
Those small differences can change borderline results. On 100 validation pages with the
pretrained CRNN, 2,417 of 2,442 identical crops gave the same text as docTR. See
`reports/engine_vs_doctr.json`.

## Optional preprocessing

Preprocessing is off by default because it has not been shown to improve validation
results. Steps run in the order listed:

```python
from textrecognizer import EngineSettings, OCREngine
from textrecognizer.preprocessing import grayscale, scale, sharpen

settings = EngineSettings(preprocessing=(grayscale(), scale(1.5), sharpen(0.5)))
engine = OCREngine.from_pretrained("models", settings)
```

To add a step, provide a function that takes and returns an RGB `uint8` image. A step
can resize the whole image, but must not crop, rotate or move its contents. Otherwise,
the boxes will no longer match the original.

## API safeguards

- Uploads are limited to 20 MB. The size of the whole request is also checked as it
  arrives, even if its stated size is missing or wrong.
- Image dimensions are checked before the pixels are decoded. The limit is 40 million
  pixels.
- One image is processed at a time by default, and up to eight more requests can wait.
  After that, the API returns `503` with a `Retry-After` header.
- Image processing runs in a worker thread, so health checks can still respond.
- The application does not log images or recognised text.
- The API listens only on `127.0.0.1` by default because **it has no authentication**.
  Add authentication, HTTPS and rate limits before making it available to others.

## Known limits

- **Redaction can miss text.** Repeat checks use the same detector, so they can miss the
  same text again. **No warning does not mean that all text was removed.**
- Reading order may be wrong on pages with several columns or a strong tilt.
- Tilted or sideways text may be found for redaction, but the engine does not rotate
  word crops before reading them.
- Pages are resized to fit 1024 x 1024 for detection, so very small text on large pages
  may be missed. The optional tiled view can help with redaction, but not reading.
- Inpainting can damage backgrounds, lines and logos near text.
