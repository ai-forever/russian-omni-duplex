"""Keep network and tool operations off the audio thread."""

import queue
import threading

from .client import Thinker
from .gigachat import GigaChat
from .openai import OpenAI
from .vllm import VLLM


class ThinkerWorker(threading.Thread):
    def __init__(self, config, tokenizer, prompt, executor, notify, *, vision, fillers=None):
        super().__init__(daemon=True)
        if config.thinker_backend == "gigachat":
            transport = GigaChat(config.thinker_model, config.thinker_settings)
        elif config.thinker_backend == "openai":
            transport = OpenAI(config.thinker_url, config.thinker_model, config.thinker_settings)
        elif config.thinker_backend == "vllm":
            transport = VLLM(config.thinker_url, config.thinker_model)
        else:
            raise ValueError("Unknown Thinker backend")
        try:
            self.th = Thinker(
                transport, prompt, tokenizer, executor, notify, vision=vision, fillers=fillers
            )
        except Exception:
            transport.close()
            raise
        self.cmd = queue.Queue()
        self.tokens = queue.Queue()
        self.stopping = threading.Event()
        self.error = None
        self.start()

    def run(self):
        try:
            while not self.stopping.is_set():
                command, *args = self.cmd.get()
                if command == "quit":
                    break
                if command == "warm":
                    self.th.warm()
                elif command == "push":
                    self.th.push_user(args[0] + " ")
                elif command == "begin":
                    generation, cancel = args

                    def cancelled(cancel=cancel):
                        return cancel.is_set() or self.stopping.is_set()

                    try:
                        for ids in self.th.answer(cancelled):
                            if cancelled():
                                break
                            kind = "pause" if ids is None else "tok"
                            self.tokens.put((kind, generation, ids))
                    except (RuntimeError, TimeoutError):
                        if not cancelled():
                            raise
                        continue
                    if not cancelled():
                        self.tokens.put(("done", generation))
                elif command == "end":
                    self.th.end_answer(args[0])
        except Exception as exc:
            self.error = exc
        finally:
            self.th.transport.close()

    def close(self):
        self.stopping.set()
        self.cmd.put(("quit",))
        # A provider may still be blocked in a socket read. Its daemon thread
        # owns the transport and will close it on return, without holding the audio slot.
        self.join(timeout=0.25)
