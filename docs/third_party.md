# Third-party notices

## docTR

This project uses pretrained models from [docTR](https://github.com/mindee/doctr), by
Mindee, under the Apache License 2.0. The full licence is in
[`licenses/docTR-LICENSE.txt`](../licenses/docTR-LICENSE.txt).

| File | How it was created |
|---|---|
| `models/detector.onnx` | docTR's pretrained `fast_base`, reparameterised and exported to ONNX. Pooling and sigmoid were added to the export; the model was not trained further. |
| `checkpoints/C.pt` | docTR's pretrained `crnn_mobilenet_v3_large`, trained further for this project |
| `models/recogniser.onnx` | `checkpoints/C.pt`, exported to ONNX |

These parts of the engine follow docTR's behaviour, but do not need docTR to run:

- Resizing, padding and normalisation
- Creating detection boxes and removing padding
- Cropping words and splitting very wide crops
- CTC decoding
- Joining text from split crops, using a simplified method

docTR's terms apply to the parts that come from it. This project is not affiliated with
or endorsed by Mindee.

## Datasets

The datasets and their images are not included.

| Dataset | Source and terms |
|---|---|
| IIIT-5K | Downloaded from [Kaggle](https://www.kaggle.com/datasets/prathmeshzade/iiit5k-words). The uploader lists Apache 2.0, but no licence from the original authors was found. Check the terms before sharing images or using the dataset for other purposes. |
| CORD v2 | Downloaded from [Hugging Face](https://huggingface.co/datasets/naver-clova-ix/cord-v2). Created by NAVER CLOVA and listed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |

**Citation requested by IIIT-5K:** A. Mishra, K. Alahari and C. V. Jawahar, "Scene Text
Recognition using Higher Order Language Priors", BMVC, 2012.

**CORD paper:** S. Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR
Parsing", Document Intelligence Workshop at NeurIPS, 2019.

## Python packages

The installed Python packages have their own licences. They are listed in
`requirements-inference.txt` and `requirements.txt`, but are not included in the ZIP.
