"""Decide whether a user turn needs the latest camera or screen image."""

import base64
import logging
import time
from pathlib import Path
from threading import Lock

import numpy as np

logger = logging.getLogger(__name__)
MAX_FRAME_AGE = 2.5


class VisionIntent:
    """Shared CPU encoder with RBF heads for intent and acknowledgements."""

    def __init__(self, directory):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128, direction="left")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.encoder = ort.InferenceSession(
            str(root / "encoder.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        with np.load(root / "intent.npz", allow_pickle=False) as head:
            self.basis = head["basis"]
            self.gamma = float(head["gamma"])
            self.weights = head["weights"]
            self.bias = head["bias"]
            self.labels = head["labels"].tolist()
        if set(self.labels) != {"visual", "follow", "text"}:
            raise ValueError("Invalid vision intent classes")
        with np.load(root / "ack.npz", allow_pickle=False) as head:
            self.ack_basis = head["basis"]
            self.ack_weights = head["weights"]
            self.ack_bias = float(head["bias"])
        self.classify("проверка")

    def _kernel(self, basis, embedding):
        # The encoder and the support vectors use unit-length embeddings.
        cosine = np.einsum("ij,j->i", basis, embedding)
        return np.exp(-2 * self.gamma * np.maximum(0, 1 - cosine))

    def classify(self, text):
        query = "query: " + text.strip().casefold().rstrip(" .!?,")
        ids = np.asarray([self.tokenizer.encode(query).ids], dtype=np.int64)
        inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        embedding = self.encoder.run(["embedding"], inputs)[0][0]
        scores = np.einsum("ij,j->i", self.weights, self._kernel(self.basis, embedding))
        label = self.labels[int(np.argmax(scores + self.bias))]
        if label == "text":
            score = np.dot(self.ack_weights, self._kernel(self.ack_basis, embedding))
            if score + self.ack_bias > 0:
                return "ack"
        return label

    def needs_image(self, text, previous_visual, previous_reply):
        label = self.classify(text)
        reply = previous_reply.rstrip()
        if label == "ack" and reply.endswith("?"):
            # A short acknowledgement can accept the assistant's last offer.
            question = (
                reply.rstrip("?").translate(str.maketrans(".!?", "\n\n\n")).rsplit("\n", 1)[-1]
            )
            label = self.classify(question)
        return label == "visual" or (label == "follow" and previous_visual)


class Frames:
    """One conversation, with a new source revision on each video reset."""

    def __init__(self, vision):
        self.vision = vision
        self._lock = Lock()
        self._revision = 0
        self._current = None
        self._selected = None
        self._previous_visual = False

    def update(self, jpeg):
        with self._lock:
            if jpeg:
                self._current = (time.monotonic(), jpeg)
            else:
                self._revision += 1
                self._selected = None
                self._current = None
                self._previous_visual = False

    def select(self, text, previous_reply=""):
        with self._lock:
            revision = self._revision
            frame = self._current
            previous = self._previous_visual
            self._previous_visual = False
        if (
            self.vision is None
            or not frame
            or not text.strip()
            or time.monotonic() - frame[0] > MAX_FRAME_AGE
        ):
            return text

        # Inference runs on the Thinker thread. Video updates must remain nonblocking.
        try:
            if not self.vision.needs_image(text, previous, previous_reply):
                logger.info("Vision: text only")
                return text
        except Exception:
            logger.exception("Vision intent inference failed")
            return text
        url = "data:image/jpeg;base64," + base64.b64encode(frame[1]).decode("ascii")
        with self._lock:
            if self._revision != revision or time.monotonic() - frame[0] > MAX_FRAME_AGE:
                return text
            self._previous_visual = True
            self._selected = frame[0]
        logger.info("Vision: text + image")
        return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": text}]

    def selection_valid(self):
        with self._lock:
            return self._selected is not None and time.monotonic() - self._selected <= MAX_FRAME_AGE
