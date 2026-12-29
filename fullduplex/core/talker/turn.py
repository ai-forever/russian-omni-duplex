"""Dialogue state and frame-level turn decisions."""

import queue
import random
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from threading import Event

from .asr import CONTEXT_MS
from .model import Control
from .stream import FRAME

FRAME_MS = round(FRAME * 1000)
WORD_PAUSE_MS = 200
_IDLE_FRAMES = round(2.0 / FRAME)
_TOOL_GAP_FRAMES = 6  # Allow 480 ms for a natural onset after the previous utterance.


@dataclass
class LoopConfig:
    lookahead: int = 1
    audio_topk: int = 3
    audio_temp: float = 0.7
    assistant_backchannel_phrases: tuple = (("угу", 0.7), ("ага", 0.3))
    bc_threshold: float | None = None
    bc_hold_s: float = 3.0
    bc_hold_gap_s: float = 0.96
    bc_min_gap_s: float = 4.0
    bc_max_s: float = 1.2
    zero_out_ms: float | None = None
    trim_after_s: float = 45.0
    trim_quiet_s: float = 2.0
    trim_idle_s: float = 20.0
    max_frames: int = 2400
    energy_db: float = -50.0


class Phase(Enum):
    LISTENING = auto()
    AWAITING_TEXT = auto()
    SPEAKING = auto()


class TurnController:
    """Consume control predictions, ASR words and thinker tokens on the frame clock."""

    def __init__(self, worker, config, tokenizer, eot_id):
        self.worker = worker
        self.config = config
        self.tokenize = tokenizer
        self.eot_id = eot_id
        self.phase = Phase.LISTENING
        self.generation = 0
        self.cancel = None
        self.tokens = deque()
        self.deferred_words = []
        self.new_words = 0
        self.pending_word = ""
        self.input_updated = False
        self.asr_end_ms = 0
        self.blank_ms = 0
        self.request_frame = None
        self.speech_start = None
        self.last_text_frame = -1
        self.last_word_frame = -1
        self.last_close = -1
        self.interrupted = False
        self.last_loud_frame = -1
        self.consumed = 0
        self.finished = False
        self.eot_pending = False
        self.backchannel_start = None
        self.backchannel_end = None
        self.backchannel_tokens = deque()
        self.user_start = None
        self.last_user_activity = None
        self.events = deque()
        self.pauses = deque()
        self.pause_start = None
        self.continuation = False

    @property
    def in_turn(self):
        return self.phase is not Phase.LISTENING

    @property
    def output_kind(self):
        if self.phase is Phase.SPEAKING:
            return "a"
        return "k" if self.backchannel_start is not None else ""

    def update_transcript(self, delta, end_ms, blank_ms):
        """Keep the last subword sequence editable until a boundary or turn start."""
        self.asr_end_ms = end_ms
        self.blank_ms = blank_ms
        if self.continuation and self.phase is Phase.AWAITING_TEXT and delta.strip():
            self._close(end_ms // FRAME_MS, "USER")
        if not delta:
            return
        frame = end_ms // FRAME_MS
        text = self.pending_word + delta
        words = text.split()
        self.pending_word = "" if text[-1].isspace() else words.pop()
        for word in words:
            self.accept_word(word, frame)
        if self.pending_word:
            self.input_updated = True
            self.last_word_frame = frame

    def accept_word(self, word, frame):
        if self.continuation and self.phase is Phase.AWAITING_TEXT:
            self._close(frame, "USER")
        self.last_word_frame = frame
        self.input_updated = True
        self.events.append((frame, "ASR", word))
        if self.cancel is None:
            self.worker.cmd.put(("push", word))
            self.new_words += 1
        else:
            self.deferred_words.append(word)

    def poll_tokens(self):
        while True:
            try:
                message = self.worker.tokens.get_nowait()
            except queue.Empty:
                return
            kind, generation, *payload = message
            if generation != self.generation or self.cancel is None:
                continue
            if kind == "tok":
                self.tokens.extend(payload[0])
            elif kind == "pause":
                self.pauses.append(self.consumed + len(self.tokens))
            elif kind == "done":
                self.finished = self.eot_pending = True

    def _try_begin(self, frame):
        if not self.new_words and not self.pending_word:
            # A short utterance can trigger BEGIN before its first recognition result.
            if self.asr_end_ms >= self.request_frame * FRAME_MS + WORD_PAUSE_MS:
                self.phase = Phase.LISTENING
                self.request_frame = None
            return
        # A pause from an earlier chunk must not end a turn while recognition lags.
        if self.asr_end_ms + CONTEXT_MS < self.request_frame * FRAME_MS:
            return
        if self.blank_ms < WORD_PAUSE_MS:
            return
        if self.pending_word:
            self.accept_word(self.pending_word, self.last_word_frame)
            self.pending_word = ""
        self.generation += 1
        self.cancel = Event()
        self.worker.cmd.put(("begin", self.generation, self.cancel))
        self.new_words = 0
        self.consumed = 0
        self.events.append((frame, "THINK", ""))

    def _close(self, frame, reason):
        # While waiting for a tool, the previous utterance has already ended.
        waiting = self.continuation and self.phase is Phase.AWAITING_TEXT
        self.last_close = self.request_frame if waiting else frame
        self.interrupted = reason in ("UBOS", "USER")
        if self.cancel is not None:
            self.cancel.set()
            self.worker.cmd.put(("end", self.consumed))
        self.cancel = None
        self.phase = Phase.LISTENING
        self.finished = self.eot_pending = False
        self.tokens.clear()
        self.pauses.clear()
        self.pause_start = None
        self.continuation = False
        for word in self.deferred_words:
            self.worker.cmd.put(("push", word))
            self.new_words += 1
        self.deferred_words.clear()
        self.events.append((frame, "EOS", reason))

    def _wait_for_continuation(self, frame, input_updated):
        """Close only the acoustic turn. The same request owns the remaining tokens."""
        # ASR runs before the control prediction, including on the last filler frame.
        if input_updated:
            self._close(frame, "USER")
            return Control.END, -1
        self.phase = Phase.AWAITING_TEXT
        self.request_frame = frame
        self.continuation = True
        self.events.append((frame, "EOS", "TOOL"))
        return Control.END, -1

    def _control(self, frame, control, probabilities):
        """Apply the configured listening window, backchannel threshold and onset timeout."""
        cfg = self.config
        if control in (
            Control.USER,
            Control.INTERRUPT,
            Control.ASSISTANT_BACKCHANNEL,
            Control.USER_BACKCHANNEL,
        ):
            if self.last_user_activity is None or frame - self.last_user_activity > max(
                1, round(cfg.bc_hold_gap_s / FRAME)
            ):
                self.user_start = frame
            self.last_user_activity = frame
        held = self.user_start is not None and frame - self.user_start < round(
            cfg.bc_hold_s / FRAME
        )
        if held and control == Control.ASSISTANT_BACKCHANNEL:
            scores = probabilities.clone()
            scores[Control.ASSISTANT_BACKCHANNEL] = -1
            control = int(scores.argmax())
        if (
            control in (Control.USER, Control.PADDING)
            and not self.in_turn
            and self.backchannel_start is None
            and (self.new_words or self.pending_word)
            and (self.interrupted or self.last_word_frame > self.last_close)
            and self.blank_ms >= WORD_PAUSE_MS
            and frame - self.last_word_frame >= _IDLE_FRAMES
        ):
            return Control.BEGIN
        if (
            not held
            and cfg.bc_threshold is not None
            and control in (Control.USER, Control.PADDING)
            and float(probabilities[Control.ASSISTANT_BACKCHANNEL]) >= cfg.bc_threshold
        ):
            return Control.ASSISTANT_BACKCHANNEL
        return control

    def _backchannel(self, frame, control):
        cfg = self.config
        if self.backchannel_start is not None:
            if control == Control.ASSISTANT_BACKCHANNEL and frame - self.backchannel_start < max(
                1, round(cfg.bc_max_s / FRAME)
            ):
                return (
                    Control.ASSISTANT_BACKCHANNEL,
                    self.backchannel_tokens.popleft() if self.backchannel_tokens else -1,
                )
            self.backchannel_end = frame
            self.backchannel_start = None
            self.backchannel_tokens.clear()
            self.events.append((frame, "BC-END", ""))
            if control == Control.ASSISTANT_BACKCHANNEL:
                return Control.USER, -1
        if control == Control.ASSISTANT_BACKCHANNEL:
            if self.in_turn or (
                self.backchannel_end is not None
                and frame - self.backchannel_end < max(1, round(cfg.bc_min_gap_s / FRAME))
            ):
                return (Control.ASSISTANT if self.phase is Phase.SPEAKING else Control.USER), -1
            phrases, weights = zip(*cfg.assistant_backchannel_phrases)
            phrase = random.choices(phrases, weights)[0]
            self.backchannel_tokens.extend(self.tokenize(phrase))
            if not self.backchannel_tokens:
                return Control.USER, -1
            self.backchannel_start = frame
            self.events.append((frame, "BC", phrase))
            return Control.ASSISTANT_BACKCHANNEL, self.backchannel_tokens.popleft()
        return control, -1

    def _end_reason(self, frame, control):
        if control == Control.INTERRUPT:
            return "UBOS"
        if control == Control.END:
            return "EOS"
        if not self.finished or self.tokens or self.eot_pending:
            return None
        if (
            control not in (Control.ASSISTANT, Control.USER_BACKCHANNEL)
            and frame - self.last_loud_frame >= 5
        ):
            return "DRIFT"
        if (
            control in (Control.ASSISTANT, Control.USER_BACKCHANNEL)
            and frame - max(self.last_loud_frame, self.last_text_frame, self.speech_start) >= 38
        ):
            return "HOLD"
        if (frame - self.speech_start) * FRAME >= 1.5 + 0.35 * self.consumed:
            return "BUDGET"
        return None

    def advance(self, frame, control, probabilities):
        """Return the control and text tokens to feed back on the next model frame."""
        input_updated, self.input_updated = self.input_updated, False
        control = self._control(frame, control, probabilities)
        control, token = self._backchannel(frame, control)
        if self.phase is Phase.LISTENING:
            if control != Control.BEGIN:
                return control, token
            self.phase = Phase.AWAITING_TEXT
            self.request_frame = frame
            self._try_begin(frame)
            return Control.PADDING, -1

        if self.phase is Phase.AWAITING_TEXT:
            if control == Control.INTERRUPT:
                self._close(frame, "UBOS")
                return control, -1
            if self.cancel is None:
                self._try_begin(frame)
            waiting_for_onset = (
                self.continuation
                and control != Control.BEGIN
                and frame - self.request_frame < _TOOL_GAP_FRAMES
            )
            if not self.tokens or waiting_for_onset:
                if self.finished and not self.tokens:
                    self._close(frame, "EMPTY")
                return (
                    Control.PADDING if control in (Control.BEGIN, Control.ASSISTANT) else control
                ), -1
            self.phase = Phase.SPEAKING
            self.speech_start = frame
            self.events.append((frame, "BOS", self.request_frame))
            control = Control.BEGIN
        else:
            # A filler and the final reply use separate acoustic turns but share a request.
            if control != Control.INTERRUPT and self.pauses and self.consumed >= self.pauses[0]:
                if self.pause_start is None:
                    self.pause_start = frame
                    if control != Control.END:
                        return control, self.eot_id
                if control == Control.END or frame - self.pause_start >= 50:
                    self.pauses.popleft()
                    self.pause_start = None
                    return self._wait_for_continuation(frame, input_updated)
                return control, -1
            if (
                control == Control.END
                and (self.continuation or self.pauses)
                and (self.tokens or not self.finished)
            ):
                return self._wait_for_continuation(frame, input_updated)
            reason = self._end_reason(frame, control)
            if reason:
                self._close(frame, reason)
                return (Control.END if reason in ("HOLD", "BUDGET") else control), -1

        if self.tokens:
            self.consumed += 1
            self.last_text_frame = frame
            token = self.tokens.popleft()
            self.events.append((frame, "TOKEN", token))
            return control, token
        if self.eot_pending:
            self.eot_pending = False
            self.last_text_frame = frame
            return control, self.eot_id
        return control, -1
