"""
LLM Admin — Ollama-powered assistant for gesture interpretation,
text auto-correction, and command suggestions.
"""

import logging
import asyncio
from config import Config

logger = logging.getLogger(__name__)


class LLMAdmin:
    """Interface to local Ollama LLM for administrative tasks."""

    SYSTEM_PROMPT = (
        "You are the admin assistant for a hand-gesture controller prototype. "
        "Your roles:\n"
        "1. Interpret ambiguous gestures when the gesture engine is uncertain.\n"
        "2. Auto-correct typed text from sign-language recognition.\n"
        "3. Suggest commands based on the current context.\n"
        "4. Answer user questions about the system.\n"
        "Keep responses concise (1-2 sentences max)."
    )

    def __init__(self):
        self.model = Config.OLLAMA_MODEL
        self.host = Config.OLLAMA_HOST
        self._client = None
        self._available = False
        self._init_client()

    def _init_client(self):
        """Try to initialise the Ollama client."""
        try:
            import ollama
            self._client = ollama.Client(host=self.host)
            # Quick connectivity check
            self._client.list()
            self._available = True
            logger.info("Ollama connected: %s (model=%s)", self.host, self.model)
        except Exception as e:
            self._available = False
            logger.warning("Ollama not available: %s — LLM features disabled", e)

    @property
    def available(self) -> bool:
        return self._available

    def query(self, prompt: str, context: str = "") -> str:
        """
        Send a query to the LLM.

        Parameters
        ----------
        prompt : The user/system query.
        context : Optional context (e.g. recent gesture log).

        Returns
        -------
        str : The LLM response, or error message.
        """
        if not self._available:
            return "[LLM offline] Ollama not connected."

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
        ]
        if context:
            messages.append({"role": "user", "content": f"Context:\n{context}"})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self._client.chat(
                model=self.model,
                messages=messages,
            )
            return response["message"]["content"]
        except Exception as e:
            logger.error("LLM query failed: %s", e)
            return f"[LLM error] {e}"

    def autocorrect(self, text: str) -> str:
        """Ask LLM to auto-correct sign-language typed text."""
        if not text.strip():
            return text
        return self.query(
            f"Auto-correct this sign-language typed text (fix typos, "
            f"add spaces between words, return ONLY the corrected text): {text}"
        )

    def interpret_gesture(self, gesture_name: str, confidence: float,
                          recent_log: str) -> str:
        """Ask LLM to interpret an ambiguous gesture."""
        return self.query(
            f"The gesture engine detected '{gesture_name}' with confidence "
            f"{confidence:.0%}. What action should this trigger?",
            context=recent_log,
        )

    def suggest_command(self, recent_log: str) -> str:
        """Suggest next action based on recent activity."""
        return self.query(
            "Based on the recent activity, suggest a helpful next action.",
            context=recent_log,
        )

    def ensure_model(self) -> str:
        """Pull the model if not already available."""
        if not self._available:
            return "Ollama not connected."
        try:
            self._client.pull(self.model)
            return f"Model '{self.model}' ready."
        except Exception as e:
            return f"Failed to pull model: {e}"
