# IDNet ground truth: training set and pseudo-test set

Blocks and key:value relations for the `positive/` images of
[IDNet](https://arxiv.org/abs/2408.01690) (synthetic identity documents), in the
competition format: one JSON file per document at the image's path, so
`train/esp/positive/x.json` is the ground truth of `IDNet/esp/positive/x.png`.
The images are not in this repository: `fetch_images.py` downloads the 2,000
IDNet images drawn for the competition from IDNet's Zenodo records (see below).

| folder | templates | documents |
|---|---|---|
| `train/` | aze, ca, dc, esp, est, grc, lva, nc, nv, pa, rus, sd, srb, svk, ut, wi | 1,600 |
| `pseudo_test/` | alb, az, fin, wv | 400 |

## Images

```bash
python idnet_gt/fetch_images.py --out IDNet                  # all listed images
python idnet_gt/fetch_images.py --out IDNet --templates fin  # some templates
```

IDNet is published as one zip per region (2–45 GB each, about 400 GB in all),
while the 2,000 images drawn from it take a few GB. The script reads each zip's table of
contents on Zenodo and downloads only the listed images, by byte ranges; it
needs Python 3.8+ and nothing else. Each image is checked against its SHA-256 in
`images.sha256` (also usable with `sha256sum -c` from the image folder). Images
already in place with the right checksum are skipped, so an interrupted run can
be started again. Zenodo limits the request rate of anonymous clients; the script
waits and retries when asked to.

IDNet is released under CC0 1.0. Its portraits come from Generated Photos and
are subject to that service's terms, which is why this repository does not host
the images.

## How the split was made

The pseudo-test set holds out whole templates, as the competition's test set
does. Its four templates were drawn at random with a fixed seed from the 13
templates with about 100 annotated documents, before any model was trained on
the split:

```python
import random
full = ["alb", "az", "aze", "ca", "dc", "esp", "est", "fin", "lva", "nc", "nv", "wi", "wv"]
sorted(random.Random(2027).sample(full, 4))   # ['alb', 'az', 'fin', 'wv']
```

The annotations were converted to the competition layout (`gt_all/`), then:

```bash
kvrel split-gt --gt gt_all --test alb,az,fin,wv --out idnet_gt
python idnet_gt/fetch_images.py manifest --images /path/to/IDNet --gt idnet_gt
```

The last command lists every image of the IDNet draw
(`images.sha256`), checks that each ground-truth file has its image, and finds per
template the Zenodo archive that holds those exact images (`sources.json`).

Use `train/` for training and tuning, and `pseudo_test/` only to measure a
finished model; the baseline's reference score in the main README is measured
there.

## Transcription

Texts copy what is printed, including IDNet's own typos: the Serbian card reads
`REPLUBLIKA SRBIJA`, and so does its ground truth. Each line keeps its script:
Greek on the Greek line, Latin on the transliteration line (`ΑΘΗΝΑ` / `ATHENS`),
with no look-alike letters from the other script.

## Licence

The ground truth in `train/` and `pseudo_test/` (blocks, texts and relations) is
licensed under Creative Commons Attribution-NonCommercial 4.0 International
(CC BY-NC 4.0), in `LICENSE`: it may be shared and adapted for non-commercial
purposes, with credit to Facephi Biometría, S.A. and the ICDAR 2027 competition on ID Document
Relation Recovery. `fetch_images.py` is code, under the repository's MIT licence.
The images themselves are IDNet's (CC0 1.0, see above).
