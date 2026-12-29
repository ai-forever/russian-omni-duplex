"""Select the tools and spoken prompts available to the demo."""

import json
from pathlib import Path

FILLERS = Path(__file__).resolve().parents[1] / "configs" / "fillers.json"


class Catalog:
    def __init__(self, harness, allowed=None):
        available = {item["function"]["name"]: item for item in harness.definitions}
        selected = set(available) if allowed is None else set(allowed)
        if unknown := selected.difference(available):
            raise ValueError(f"Unknown tools: {', '.join(sorted(unknown))}")
        self._harness = harness
        self.names = [name for name in available if name in selected]
        self.definitions = [available[name] for name in self.names]
        phrases = json.loads(FILLERS.read_text(encoding="utf-8"))
        self.fillers = {
            name: pool for name, pool in phrases.items() if name == "*" or name in selected
        }

    def execute(self, name, args):
        if name not in self.names:
            raise ValueError("Tool is not enabled")
        return self._harness.execute(name, args)
