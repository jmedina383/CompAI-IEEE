"""
@file llm/ollama_client.py
@brief HTTP client for the local Ollama server (urllib).

One model makes two calls:
1. interpret(): extracts signals from the message as JSON (temperature 0).
2. generate(): writes the conversational reply, only in A0.

Safety decisions never depend on the model's text.

@authors
Alvin Rivera Fantauzzi
ID: S01539354
Danyael Quiñones Díaz
ID: S01405974
Jovan Medina Canals
ID: S01536054
Yean G. Bobet Torres
ID: S01539279
"""
import json
import os
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from safety.protocols import get_protocol

GENERATION_INSTRUCTIONS = get_protocol("A0")["instructions"]  ##< System prompt for call 2, defined in the A0 protocol.


def _positive_int_env(name: str, default: int) -> int:
    """
    @brief Read a positive integer from an environment variable.

    @param name Name of the environment variable.
    @param default Value used when the variable is not set.
    @return The integer value.
    @throws ValueError If the value is not an integer or is not positive.
    """
    value = int(os.getenv(name, str(default)))

    # Reject zero and negative values
    if value <= 0:
        raise ValueError(f"{name} debe ser un entero positivo")

    return value


class OllamaClient:
    """
    @brief Client for the local Ollama model.

    Settings come from the OLLAMA_* variables in .env.
    """

    def __init__(self):
        """
        @brief Read and validate the Ollama settings.

        @throws ValueError If the model is empty, the URL is not http(s),
                or a numeric setting is not a positive integer.
        """
        load_dotenv()

        ## Name of the Ollama model.
        self.model = os.getenv("OLLAMA_MODEL", "qwen3:4b-q4_K_M").strip()

        ## Base URL of the Ollama server, without a trailing slash.
        self.base_url = os.getenv(
            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        ).rstrip("/")

        ## Seconds to wait for each request.
        self.timeout_seconds = _positive_int_env("OLLAMA_TIMEOUT_SECONDS", 60)

        ## Maximum number of tokens in a generated reply.
        self.max_output_tokens = _positive_int_env("OLLAMA_MAX_OUTPUT_TOKENS", 256)

        ## Context window size, in tokens.
        self.context_length = _positive_int_env("OLLAMA_CONTEXT_LENGTH", 2048)

        ## Seconds the last generate() call took, or None before the first one.
        self.last_latency_seconds: float | None = None

        # Validate the model name and the URL scheme
        if not self.model:
            raise ValueError("OLLAMA_MODEL no puede estar vacío")
        if not (
            self.base_url.startswith("http://")
            or self.base_url.startswith("https://")
        ):
            raise ValueError("OLLAMA_BASE_URL debe comenzar con http:// o https://")

    def available_models(self) -> list[str]:
        """
        @brief List the models downloaded in Ollama.

        Sends no conversation content. The interface button uses it.

        @return The names of the downloaded models.
        @throws ConnectionError If Ollama does not answer.
        @throws RuntimeError If Ollama returns an invalid model list.
        """
        # Ask Ollama for its model list
        request = Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urlopen(request, timeout=4) as response:
                result = json.load(response)
        except (URLError, TimeoutError, OSError) as exc:
            raise ConnectionError(
                "Ollama no está respondiendo. Abre Ollama en tu computadora."
            ) from exc
        except (ValueError, TypeError) as exc:
            raise RuntimeError("Ollama devolvió una lista de modelos inválida.") from exc

        # Check the shape of the response
        if not isinstance(result, dict) or not isinstance(result.get("models"), list):
            raise RuntimeError("Ollama devolvió una lista de modelos inválida.")

        # Keep only entries that have a text name
        return [
            model["name"] for model in result["models"]
            if isinstance(model, dict) and isinstance(model.get("name"), str)
        ]

    def interpret(self, messages: list, schema: dict) -> str:
        """
        @brief Call 1: ask the model for a JSON that follows the given schema.

        The JSON is returned without validation; llm.interpreter validates it.

        @param messages Chat messages to send (system prompt and user message).
        @param schema JSON schema the reply must follow.
        @return The JSON text returned by the model.
        @throws RuntimeError If Ollama does not answer, the response is invalid, or the content is empty.
        """
        # Build the request body; temperature 0 makes the output stable
        payload = {
            "model": self.model, "messages": messages, "format": schema,
            "stream": False, "think": False, "keep_alive": "5m",
            "options": {"temperature": 0, "num_ctx": self.context_length,
                        "num_predict": max(512, self.max_output_tokens)},
        }
        req = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )

        # Send the request and read the content of the reply
        try:
            with urlopen(req, timeout=self.timeout_seconds) as response:
                result = json.load(response)
            content = result["message"]["content"]

            # Reject an empty reply
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("Interpretación vacía de Ollama")

            return content
        except (URLError, TimeoutError, OSError, ValueError, TypeError, KeyError) as exc:
            raise RuntimeError("No se pudo interpretar con Ollama") from exc

    def generate(self, history: list[dict[str, str]], message: str) -> str:
        """
        @brief Call 2: generate the conversational reply in A0.

        Uses the A0 protocol instructions as the system prompt.
        Sends the last 12 history messages and the new message.
        Updates last_latency_seconds and prints a short log line without
        any conversation text.

        @param history Previous messages, each with "role" and "content".
        @param message New message written by the user.
        @return The reply text, without surrounding spaces.
        @throws RuntimeError If the model is missing, the server returns an HTTP error,
                or the reply is empty or invalid.
        @throws ConnectionError If Ollama cannot be reached.
        @throws TimeoutError If Ollama takes longer than the timeout.
        """
        # Start with the system prompt
        messages = [{"role": "system", "content": GENERATION_INSTRUCTIONS}]

        # Add the last 12 user and assistant messages; skip any other role
        for item in history[-12:]:
            if item["role"] not in ("user", "assistant"):
                continue
            messages.append({"role": item["role"], "content": item["content"]})

        # Add the new message at the end
        messages.append({"role": "user", "content": message})

        # Build the request body
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": "5m",
            "options": {
                "num_predict": self.max_output_tokens,
                "num_ctx": self.context_length,
                "temperature": 0.4,
            },
        }

        req = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        # Start the timer; outcome is the label written to the log
        start = perf_counter()
        outcome = "ok"
        try:
            # Send the request and read the reply
            with urlopen(req, timeout=self.timeout_seconds) as response:
                result = json.load(response)
            answer = result.get("message", {}).get("content")

            # Reject an empty reply
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("Ollama devolvió una respuesta vacía.")

            return answer.strip()
        except HTTPError as exc:
            outcome = f"HTTP_{exc.code}"

            # A 404 means the model is not downloaded
            if exc.code == 404:
                raise RuntimeError(
                    f"El modelo {self.model} no está disponible. "
                    f"Descárgalo con: ollama pull {self.model}"
                ) from exc
            raise RuntimeError(
                f"El servidor de Ollama devolvió HTTP {exc.code}."
            ) from exc
        except URLError as exc:
            outcome = "conexion_fallida"
            raise ConnectionError(
                "No se pudo conectar a Ollama. Abre Ollama y verifica "
                f"que su servidor esté disponible en {self.base_url}."
            ) from exc
        except TimeoutError as exc:
            outcome = "timeout"
            raise TimeoutError(
                f"Ollama tardó más de {self.timeout_seconds} segundos. "
                "Prueba un modelo más pequeño o revisa ollama ps."
            ) from exc
        except (ValueError, TypeError, KeyError) as exc:
            outcome = "respuesta_invalida"
            raise RuntimeError("Ollama devolvió una respuesta JSON inválida.") from exc
        except Exception as exc:
            outcome = type(exc).__name__  # Any other error, such as the empty-reply RuntimeError
            raise
        finally:
            ## Seconds the last generate() call took (saved whether the call worked or failed).
            self.last_latency_seconds = perf_counter() - start

            # Minimal console log: never the conversation text
            print(
                f"[CompAI] Ollama modelo={self.model} "
                f"tiempo={self.last_latency_seconds:.2f}s resultado={outcome}",
                flush=True,
            )
