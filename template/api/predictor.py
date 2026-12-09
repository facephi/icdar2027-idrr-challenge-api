"""Your model goes here.

Implement ``Predictor.run``: it receives one document image and returns the
blocks and relations found on it, in the competition format:

    {
      "blocks": [
        {"id": 1, "box": [412, 188, 236, 24], "text": "Address"},
        {"id": 2, "box": [418, 220, 160, 30]},
        {"id": 3, "box": [418, 256, 172, 30]}
      ],
      "relations": [{"labels": [1], "values": [2, 3]}]
    }

* ``box`` is ``[x, y, width, height]`` in pixels of the image you received;
* ``text`` is optional (it is used for the reading metric);
* ids are integers or strings, unique within the document;
* every relation has at least one label and one value, uses only listed
  blocks, and never uses a block as both label and value.

Load everything in ``__init__`` (weights from inside the image: there is no
network when your container runs). The API starts accepting requests only
after the predictor is built.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict

import numpy as np


class IPredictor(ABC):
    """Interface the API calls; keep the signature of ``run``."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @abstractmethod
    def run(self, image: np.ndarray) -> Dict[str, Any]:
        """Blocks and relations of one document.

        Args:
            image: the document image, RGB, uint8, shape (height, width, 3).

        Returns:
            {"blocks": [...], "relations": [...]} in the competition format.
        """


class Predictor(IPredictor):
    """Placeholder: finds nothing. Replace with your model."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # load your models here, e.g. from api/weights/

    def run(self, image: np.ndarray) -> Dict[str, Any]:
        return {"blocks": [], "relations": []}
