"""Models that the ``transformers`` library serves as image-text-to-text models."""

from __future__ import annotations

import numpy as np

from livecpr.models.queries import SETTING, Query, user_prompt
from livecpr.models.runner import FRAME_RATE


class TransformersModel:
    """A video-language model loaded with ``AutoModelForImageTextToText``.

    The model is not asked to generate. Its logits at the first position of the answer are read for
    the letters of the options, which takes one forward pass per query.

    Args:
        path: Model identifier on the Hugging Face Hub, or a local directory.
        device_map: Passed to ``from_pretrained``; ``"auto"`` spreads a large model over the
            visible GPUs.
    """

    def __init__(self, path: str, device_map="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map=device_map).eval()
        self._letter_ids: dict[str, list[int]] = {}

    def _ids(self, letters: str) -> list[int]:
        if letters not in self._letter_ids:
            ids = [self.processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in letters]
            if len(set(ids)) != len(letters):
                raise ValueError("the tokenizer does not give every option letter a token of its own")
            self._letter_ids[letters] = ids
        return self._letter_ids[letters]

    def _prompt(self, query: Query, speech: str) -> str:
        messages = [{"role": "system", "content": SETTING},
                    {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": user_prompt(query, speech)}]}]
        try:
            return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:  # the template has no thinking switch
            return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def score(self, clip: np.ndarray, speech: str, query: Query) -> np.ndarray:
        """See :meth:`livecpr.models.base.Model.score`."""
        torch = self._torch
        metadata = {"fps": FRAME_RATE, "frames_indices": list(range(len(clip))), "total_num_frames": len(clip)}
        batch = self.processor(text=[self._prompt(query, speech)], videos=[clip], video_metadata=[metadata],
                               do_sample_frames=False, return_tensors="pt").to(self.model.device)
        for key in ("pixel_values", "pixel_values_videos"):
            if key in batch:
                batch[key] = batch[key].to(torch.bfloat16)
        with torch.inference_mode():
            logits = self.model(**batch, use_cache=False).logits[0, -1].float()[self._ids(query.letters)]
        return (logits[:-1] - logits[-1]).cpu().numpy()
