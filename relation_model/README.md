# Relation model

The baseline's trained relation model (`link.json`, `cont.json`, `meta.json`),
made by `kvrel train` on `idnet_gt/train` with the recipe in the main README
("Reproducing the baseline"); `meta.json` records its cross-validation score and
training settings (1,600 documents, 16 templates; cross-validation R 0.46).
`docker build` copies this folder to `/models/kvrel`.

Retraining (`kvrel train --out relation_model`) overwrites it. Without a model the
API answers with blocks only (R = 0).

Licence: CC BY-NC 4.0 (`../idnet_gt/LICENSE`), like the ground truth it is
trained on; the code that trains and runs it is MIT.
