"""Streaming frame loop for one conversation."""

import numpy as np
import torch

from .model import Control
from .stream import FRAME, AudioOut, Perception
from .turn import LoopConfig, TurnController


class Loop:
    def __init__(self, talker, thinker, cfg: LoopConfig, asr, voice_ref=None, graphs=None):
        self.talker = talker
        self.config = cfg
        self.asr = asr
        self.perception = Perception(talker, cfg.lookahead, graphs=graphs)
        self.graphs = graphs
        self.audio = AudioOut(talker, zero_out_ms=cfg.zero_out_ms, graphs=graphs)
        self.turn = TurnController(thinker, cfg, talker.tok.text_to_ids, talker.eot_id)
        self.frame = 0
        self.segment_start = 0
        self.cache_size = cfg.max_frames + 512
        self.position = torch.zeros(1, dtype=torch.long, device=talker.device)
        self.caches = (
            graphs.start_session(talker, self.cache_size)
            if graphs is not None
            else talker.new_caches(self.cache_size)
        )
        self.prefix_length = 0
        self.speaker = None
        if voice_ref is not None:
            self.speaker = talker.speaker(voice_ref)
            prefix = talker.voice_prefix(voice_ref)
            if self.speaker is not None:
                prefix = prefix + self.speaker
            self.prefix_length = prefix.shape[1]
            if self.prefix_length >= self.cache_size - 8:
                raise ValueError("Reference exceeds the configured model context")
            with torch.no_grad():
                talker.run(
                    prefix, self.caches, torch.arange(self.prefix_length, device=talker.device)
                )
        self.prev_control = Control.PADDING
        self.prev_text = -1
        self.prev_audio = talker.silence
        thinker.cmd.put(("warm",))

    def _trim_context(self):
        frame = self.frame
        cfg = self.config
        age = frame - self.segment_start
        room = self.cache_size - self.prefix_length - age
        active = self.turn.in_turn or self.turn.backchannel_start is not None
        if active and age < cfg.max_frames + 400 and room > 8:
            return
        if age < cfg.max_frames and room > 8:
            if not cfg.trim_after_s or age < round(cfg.trim_idle_s / FRAME):
                return
            if self.turn.in_turn or self.turn.new_words or self.turn.pending_word:
                return
            quiet = round(cfg.trim_quiet_s / FRAME)
            recent = max(self.turn.last_word_frame, self.turn.last_close, self.turn.last_loud_frame)
            if frame - recent <= quiet or not self.perception.quiet(frame, quiet, cfg.energy_db):
                return
            if (
                age < round(cfg.trim_after_s / FRAME)
                and self.turn.last_word_frame >= self.segment_start
            ):
                return
        self.talker.rewind(self.caches, self.prefix_length)
        self.segment_start = frame
        if not active:
            self.prev_control = Control.PADDING
            self.prev_text = -1

    def _read_input(self, pcm):
        for delta, end_ms, blank_ms in self.asr.push(pcm):
            self.turn.update_transcript(delta, end_ms, blank_ms)

    def _embeddings(self, acoustic_input):
        t = self.talker
        if self.frame == self.segment_start and self.prev_text < 0:
            row = acoustic_input + t.delay_emb + t.emb_control(Control.PADDING)
        else:
            row = acoustic_input
            if self.prev_text >= 0:
                row = row + t.emb_text([self.prev_text])[:, 0]
            row = row + t.emb_audio(self.prev_audio) + t.emb_control(self.prev_control)
        row = row + t.emb_energy(self.perception.db_at(self.frame))
        if self.speaker is not None:
            row = row + self.speaker
        return row.unsqueeze(1)

    def _sample_audio(self, hidden):
        scores = self.talker.audio_logits(hidden)
        if not self.config.audio_topk:
            return scores.argmax(-1).reshape(1, -1)
        values, indices = (scores.float() / self.config.audio_temp).topk(self.config.audio_topk, -1)
        samples = torch.multinomial(values.softmax(-1), 1)
        return indices.gather(-1, samples).reshape(1, -1)

    def _frame(self, acoustic_input):
        self._trim_context()
        position = self.prefix_length + self.frame - self.segment_start
        x = self._embeddings(acoustic_input)
        self.position.fill_(position)
        if self.graphs is None:
            control, audio = self.talker.run(x, self.caches, self.position)
        else:
            control, audio = self.graphs.step(self.talker, x, self.position, position)
        probabilities = self.talker.control_probs(control)
        self.prev_control, self.prev_text = self.turn.advance(
            self.frame, int(probabilities.argmax()), probabilities
        )
        kind = self.turn.output_kind
        self.prev_audio = self._sample_audio(audio) if kind else self.talker.silence
        self.frame += 1
        return self.prev_audio, kind

    @torch.no_grad()
    def push(self, pcm):
        """Process available 80 ms frames and return waveform samples at the codec rate."""
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        self._read_input(pcm)
        self.turn.poll_tokens()
        inputs = self.perception.push(pcm, self.frame)
        if inputs is None:
            return np.empty(0, np.float32)
        codes, kinds = [], []
        for acoustic_input in inputs.unbind(1):
            audio_codes, kind = self._frame(acoustic_input)
            codes.append(audio_codes)
            kinds.append(kind)
        output, raw, _ = self.audio.push(torch.stack(codes, dim=1), kinds)
        if raw.size and 20 * np.log10(np.sqrt(np.mean(raw**2)) + 1e-9) > self.config.energy_db:
            self.turn.last_loud_frame = self.frame
        return output
