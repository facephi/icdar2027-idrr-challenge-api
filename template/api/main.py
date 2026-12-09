"""Competition API. Keep the routes and the answer format; put your model in
predictor.py.

* GET  /ping/      -> {} : the evaluator waits for this before sending images
* POST /evaluate/  -> one document image in the multipart field "sample";
                      answers {"blocks": [...], "relations": [...], "filename": ...}
"""
import threading

import numpy as np
from fastapi import FastAPI, UploadFile
from PIL import Image

from api.predictor import Predictor

predictor = Predictor()          # models load before the server accepts requests
app = FastAPI()

# The evaluator may send several images at once. FastAPI runs this endpoint in
# a thread pool, so calls can overlap: the lock runs them one at a time. Remove
# it if your predictor is thread-safe (or batches requests itself).
_lock = threading.Lock()


@app.get("/ping/")
def ping():
    return {}


@app.post("/evaluate/")
def evaluate(sample: UploadFile):
    image = np.array(Image.open(sample.file).convert("RGB"))
    with _lock:
        result = predictor.run(image)
    result["filename"] = sample.filename
    return result
