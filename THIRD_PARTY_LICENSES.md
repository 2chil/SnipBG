# Third-party components and licenses

SnipBG ships no third-party code in this repository; at runtime the browser loads the following
components. Each is used under a license that permits commercial use.

## 1. ISNet (DIS) general-use — model weights

- **Work:** IS-Net / DIS: Dichotomous Image Segmentation (general-use weights)
- **Authors:** Xuebin Qin, Deng-Ping Fan, Zhicheng Zhang, et al.
- **Source:** https://github.com/xuebinqin/DIS
- **License:** Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- **ONNX weights used by SnipBG:** `Ko033/isnet-general-use-onnx` → `onnx/model_fp16.onnx`
  - https://huggingface.co/Ko033/isnet-general-use-onnx (license: apache-2.0)
  - Pinned revision: `5349b617911fd60c619b52f32e2b593517b78df3`
  - SHA-256: `0857167263ad816d67c26852b99c2861e46a86c9a889527061a5eb2a6f90d32c`
  - Derived from the ONNX export distributed by the rembg project (`isnet-general-use.onnx`, MIT),
    with auxiliary outputs stripped and weights converted to fp16.

## 2. ONNX Runtime Web — inference runtime

- **Version:** 1.31.1 (loaded from `https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/`)
- **Source:** https://github.com/microsoft/onnxruntime
- **License:** MIT — https://github.com/microsoft/onnxruntime/blob/main/LICENSE

## 3. Model hosting

- Hugging Face Hub (`huggingface.co`, CDN `us.aws.cdn.hf.co`) serves the model file for the
  one-time download. Hugging Face's own terms apply to that request.

## 4. Test-only dependencies (not part of the deployed site)

- Playwright (Apache-2.0) — headless browser automation for `tests/e2e.py`
- Pillow (HPND) — PNG inspection in the test
- Sample photos in `tests/fixtures/` are from Pexels (Pexels License, free to use).
  - `sample-person.jpg` — Pexels photo 5965592
  - `sample-product.jpg` — Pexels photo 1152077

## Notes

- SnipBG does **not** use RMBG-1.4, RMBG-2.0 or any other model whose license restricts
  commercial use.
- Output images produced with SnipBG belong to the user; users remain responsible for having
  the rights to the input photo.
