"""
LLM wrappers for Groq and Ollama
"""
import requests
from typing import Optional, Dict, Any
import time

from .config import Config


class GroqLLM:
    """Groq API wrapper for LLM inference (OpenAI-compatible chat/completions)"""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or Config.GROQ_MODEL_NAME
        self.api_url = "https://api.groq.com/openai/v1/chat/completions"
        self.headers = Config.get_groq_headers()
        self.max_retries = 3
        self.retry_delay = 1
        self.disabled_reason: Optional[str] = None
        self._warned_deprecated = False
        self._warned_unavailable = False

    def is_configured(self) -> bool:
        return bool(Config.GROQ_API_KEY and self.model_name)

    def _make_request(
        self,
        messages: list,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> Optional[str]:
        """Make Groq request with retry logic (NO 'options' field here)."""
        if not self.is_configured():
            if not self._warned_unavailable:
                print("[Groq] GROQ_API_KEY or GROQ_MODEL_NAME not set. Skipping Groq.")
                self._warned_unavailable = True
            self.disabled_reason = "missing_config"
            return None

        # ✅ Groq OpenAI-compatible payload. DO NOT send "options".
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=30,
                )

                if response.status_code == 200:
                    result = response.json()
                    choices = result.get("choices", [])
                    if choices:
                        return choices[0]["message"]["content"]
                    print(f"[Groq] Unexpected response format: {result}")
                    return None

                elif response.status_code == 429:
                    print(f"[Groq] Rate limited, retrying in {self.retry_delay}s...")
                    time.sleep(self.retry_delay)
                    continue

                elif response.status_code in (502, 503):
                    print(f"[Groq] Server error, retrying in {self.retry_delay}s...")
                    time.sleep(self.retry_delay)
                    continue

                elif response.status_code == 400:
                    # Model not found/deprecated OR bad payload
                    try:
                        error_data = response.json()
                        msg = str(error_data).lower()
                        if "model" in msg and ("not found" in msg or "decommissioned" in msg):
                            if not self._warned_deprecated:
                                print(
                                    f"[Groq] Model '{self.model_name}' not found/deprecated. "
                                    f"Update GROQ_MODEL_NAME in .env"
                                )
                                self._warned_deprecated = True
                            self.disabled_reason = "model_not_found"
                            return None
                    except Exception:
                        pass

                    print(f"[Groq] API request failed with status 400: {response.text}")
                    return None

                else:
                    print(f"[Groq] API request failed ({response.status_code}): {response.text}")
                    return None

            except requests.exceptions.RequestException as e:
                print(f"[Groq] Request error: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None

        return None

    def generate_response(self, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> Optional[str]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self._make_request(messages, temperature=temperature, max_tokens=512)

    def test_connection(self) -> bool:
        if not self.is_configured() or self.disabled_reason:
            return False
        test = self.generate_response("You are a helpful assistant.", "Say 'Hello' in one word.", temperature=0.0)
        return bool(test and test.strip())


class OllamaLLM:
    """Ollama API wrapper for local LLM inference"""

    def __init__(self, model_name: Optional[str] = None, base_url: Optional[str] = None):
        self.model_name = model_name or Config.OLLAMA_MODEL_NAME
        print(f"Ollama model being used: {self.model_name}")
        self.base_url = base_url or Config.OLLAMA_BASE_URL
        self.api_url = f"{self.base_url}/api/generate"
        self.max_retries = 2
        self.retry_delay = 2

    def _make_request(self, prompt: str, system_prompt: str = "", temperature: float = 0.7) -> Optional[str]:
        # ✅ Ollama supports "options"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 180,  # ✅ output cap for speed
            },
        }

        for attempt in range(self.max_retries):
            try:
                response = requests.post(self.api_url, json=payload, timeout=120)

                if response.status_code == 200:
                    result = response.json()
                    if "response" in result:
                        return result["response"]
                    print(f"[Ollama] Unexpected response format: {result}")
                    return None

                elif response.status_code == 404:
                    print(f"[Ollama] Model '{self.model_name}' not found.")
                    print("Tip: run `ollama list` and `ollama pull <model>` if needed.")
                    return None

                else:
                    print(f"[Ollama] API request failed ({response.status_code}): {response.text}")
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay)
                    else:
                        return None

            except requests.exceptions.ConnectionError:
                print(f"[Ollama] Cannot connect to {self.base_url}. Make sure Ollama is running.")
                return None
            except requests.exceptions.RequestException as e:
                print(f"[Ollama] Request error: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None

        return None

    def generate_response(self, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> Optional[str]:
        return self._make_request(user_prompt, system_prompt, temperature)

    def test_connection(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if r.status_code != 200:
                return False
            models = r.json().get("models", [])
            names = [m["name"].split(":")[0] for m in models]
            if self.model_name not in names:
                print(f"[Ollama] Model '{self.model_name}' not installed. Available: {names}")
                return False
            test = self.generate_response("You are a helpful assistant.", "Say 'Hello' in one word.", temperature=0.0)
            return bool(test and test.strip())
        except Exception:
            return False


class LLMManager:
    """
    Manager for Groq + Ollama.
    - generate_response(): legacy (used in your HyDE)
    - generate(): router-style (used in your retrieval.py)
    """

    def __init__(self):
        self.groq = GroqLLM()
        self.ollama = OllamaLLM()
        self._logged_groq_disabled = False

    # --- Legacy API (keep for HyDE) ---
    def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        use_groq: bool = False,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        used_llm = "none"
        answer = None
        groq_attempted = False

        if use_groq:
            if self.groq.is_configured() and not self.groq.disabled_reason:
                print("[LLM] Attempting Groq...")
                groq_attempted = True
                answer = self.groq.generate_response(system_prompt, user_prompt, temperature)
            else:
                if not self._logged_groq_disabled:
                    print("[Groq] Disabled/unavailable. Falling back to Ollama.")
                    self._logged_groq_disabled = True

            if answer:
                used_llm = "groq"
                return {"answer": answer, "used_llm": used_llm}

            if groq_attempted:
                print("[LLM] Groq failed, falling back to Ollama...")

        print("[LLM] Using Ollama...")
        answer = self.ollama.generate_response(system_prompt, user_prompt, temperature)
        used_llm = "ollama" if answer else "none"
        return {"answer": answer, "used_llm": used_llm}

    # --- Router API (used in retrieval.py) ---
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        prefer: str = "auto",
        confidence: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """
        prefer="auto": Ollama default, Groq assist only when low confidence or Ollama fails
        """
        confidence = confidence or {}
        top_sim = float(confidence.get("top_sim", 0.0))
        n_docs = int(confidence.get("n_docs", 0))

        use_groq = False
        reason = "auto:confident_default_ollama"

        # If retrieval weak, allow Groq assist
        if prefer == "auto":
            if n_docs == 0 or top_sim < 0.25:
                use_groq = True
                reason = "auto:low_retrieval_try_groq"
        elif prefer == "groq":
            use_groq = True
            reason = "forced_groq"
        else:
            use_groq = False
            reason = "forced_ollama"

        # Try Groq if chosen
        if use_groq and self.groq.is_configured() and not self.groq.disabled_reason:
            ans = self.groq.generate_response(system_prompt, user_prompt, temperature=temperature)
            if ans:
                return {"answer": ans, "used_llm": "groq", "router_reason": reason}

            # fallback
            reason = reason + " -> groq_failed_fallback_ollama"

        # Default Ollama
        ans = self.ollama.generate_response(system_prompt, user_prompt, temperature=temperature)
        if ans:
            return {"answer": ans, "used_llm": "ollama", "router_reason": reason}

        return {"answer": None, "used_llm": "none", "router_reason": "both_failed"}

    def test_connections(self) -> Dict[str, bool]:
        return {"groq": self.groq.test_connection(), "ollama": self.ollama.test_connection()}

    def get_available_backends(self) -> Dict[str, bool]:
        return self.test_connections()