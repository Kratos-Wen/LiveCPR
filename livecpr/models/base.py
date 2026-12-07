"""The interface between a multimodal model and the benchmark."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from livecpr.models.queries import Query


class Model(Protocol):
    """A model that answers a multiple-choice question about a video clip.

    Any model can be evaluated by implementing this one method; see
    :class:`livecpr.models.hf.TransformersModel` for models served by the ``transformers`` library.
    """

    def score(self, clip: np.ndarray, speech: str, query: Query) -> np.ndarray:
        """Score the options of a query.

        Args:
            clip: Frames of the last four seconds at two frames per second, ``(frames, height,
                width, 3)``, RGB, ``uint8``.
            speech: What the rescuer said in the last twelve seconds, or ``"(nothing)"``.
            query: The question and its options.

        Returns:
            One score per option of ``query.names``: the model's logit of the option's letter
            minus its logit of the letter for "none", at the position of the answer.
        """
        ...
