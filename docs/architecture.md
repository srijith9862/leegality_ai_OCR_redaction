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
| `recognition.py` | Creates word crops, runs the CRNN, decodes its output and joins the parts of very wide crops by character position. `TextRecogniser` is the interface for swapping in another recogniser; `CtcTextRecogniser` takes any CTC model as a function, which training uses to score PyTorch models the same way |
| `views.py` | Adds the rotated, padded and tiled checks used for redaction |
| `redaction.py` | Creates masks, inpaints them and checks for remaining text |
| `runtime.py` | Loads each model once from its checked bytes, with OpenVINO (used when installed) or ONNX Runtime, and checks its input and output sizes against `config.json`. `RuntimeOptions` sets the backend, threads, idle spinning and memory arena |
| `config.py` | Loads model settings and stores engine and redaction settings |
| `modes.py` | Names the three model sets (`default`, `iiit5k-recogniser`, `iiit5k-both`) and maps each to its folder inside `models/` |
| `types.py` | Defines results and expected errors |

## Main decisions

**Detection and recognition are separate.** IIIT-5K contains cropped words, not pages
with word locations, so it cannot train a page detector. A pretrained `fast_base` finds
the words, and a fine-tuned `crnn_mobilenet_v3_large` reads them. The `iiit5k-both`
mode tests this: its detector was fine-tuned on IIIT-5K crops (each crop alone, with
the word's box as the target). It boxes words in crops far better than the pretrained
detector, but on receipts it masks almost the whole page. It is kept as an option, not
as the default.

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

**The padding added for the detector is removed exactly.** The resize and padding are
described by one function (`input_layout`), so boxes are mapped back with the same
rounding, and boxes that fall only in the padding are dropped.

**Very wide words are joined by position.** Each character's position comes from the
centre of its run of CTC time steps. Each part keeps the characters before the middle of
its overlap with the next part, and a character read by both parts just either side of
the cut is kept once. Matching text instead cannot tell how much of a run such as
`1111` the parts share.

**OpenVINO is used when installed.** On the test laptop it ran the detector about 30%
faster than ONNX Runtime, and read all 2,386 validation word crops identically. Set
`RuntimeOptions(backend="onnxruntime")` to use ONNX Runtime instead.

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

All limits that apply while an upload arrives are in one ASGI middleware
(`UploadGuardMiddleware`), so they act before FastAPI reads the request body.

- Uploads are limited to 20 MiB, plus 64 KiB for the form data. The stated size is
  checked first, and the data that actually arrives is counted too.
- A request to process an image is admitted or refused before its upload is read. One
  image is processed at a time by default, and up to eight more requests can wait. After
  that, the API returns `503` with a `Retry-After` header.
- Uploads that stall for 30 seconds, or take more than 120 seconds, get `408`. The
  server accepts at most 32 connections.
- Image dimensions are read from the PNG header before Pillow opens the file. The API's
  limit is 25 million pixels, lower than the CLI's 40 million, because one large page
  holds up every waiting request.
- A request whose client disconnected while waiting is skipped.
- Image processing and building the JSON response run in a worker thread, so health
  checks stay responsive. ONNX Runtime threads do not busy-wait between requests.
- The application does not log images or recognised text, and responses are marked
  `no-store`.
- The API listens only on `127.0.0.1` by default because **it has no authentication**,
  and then accepts only requests addressed to `127.0.0.1` or `localhost`. Add
  authentication, HTTPS and rate limits before making it available to others.

## Known limits

- **Redaction can miss text.** Repeat checks use the same detector, so they can miss the
  same text again. **No warning does not mean that all text was removed.**
- Reading order may be wrong on pages with several columns or a strong tilt.
- Tilted or sideways text may be found for redaction, but the engine does not rotate
  word crops before reading them.
- Pages are resized to fit 1024 x 1024 for detection, so small or thin text on large
  pages can be missed. Since version 1.4, pages longer than 2048 pixels are also
  checked in four overlapping tiles, before redaction and in every repeat check
  (`RedactionSettings.tiles_above`). On a 6300 x 6000 test page, this removed all 14
  text regions that were left before. It also costs time: a 4096 x 2304 validation page
  took 18 seconds instead of 7. Tiles help redaction, not reading.
- Very wide crops (more than 8:1) are read in overlapping parts. Since version 1.4, the
  parts are joined by where each character was read, not by matching text, so runs of
  one digit keep their length far more often (49 of 51 synthetic long numbers read
  exactly, compared with 37). Errors can remain near the joins.
- Every image has a fixed cost: even a small image is scaled to 1024 x 1024 and checked
  at least twice; images under 32 pixels skip the extra views.
- Inpainting can damage backgrounds, lines and logos near text.
