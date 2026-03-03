"""
LLM wrappers for Groq and Ollama
"""
import requests
import json
from typing import Optional, Dict, Any
import time

from .config import Config


class GroqLLM:
    """Groq API wrapper for LLM inference"""
    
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
    
    def _make_request(self, messages: list, temperature: float = 0.7, max_tokens: int = 1024) -> Optional[str]:
        """Make API request with retry logic"""
        if not self.is_configured():
            if not self._warned_unavailable:
                print("[Groq] GROQ_API_KEY or GROQ_MODEL_NAME not set. Skipping Groq.")
                self._warned_unavailable = True
            self.disabled_reason = "missing_config"
            return None

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=30
                )
                
                if response.status_code == 200:
                    result = response.json()
                    if 'choices' in result and len(result['choices']) > 0:
                        return result['choices'][0]['message']['content']
                    else:
                        print(f"Unexpected Groq response format: {result}")
                        return None
                
                elif response.status_code == 429:
                    print(f"Groq rate limited, retrying in {self.retry_delay} seconds...")
                    time.sleep(self.retry_delay)
                    continue
                
                elif response.status_code == 502 or response.status_code == 503:
                    print(f"Groq server error, retrying in {self.retry_delay} seconds...")
                    time.sleep(self.retry_delay)
                    continue
                
                elif response.status_code == 400:
                    # Handle model deprecation or invalid model errors
                    try:
                        error_data = response.json()
                        if 'model_decommissioned' in str(error_data).lower() or 'model_not_found' in str(error_data).lower():
                            if not self._warned_deprecated:
                                print(f"[Groq] Model '{self.model_name}' is deprecated or not found. Update GROQ_MODEL_NAME in .env")
                                self._warned_deprecated = True
                            self.disabled_reason = "model_not_found"
                            return None
                    except:
                        pass
                    print(f"Groq API request failed with status {response.status_code}: {response.text}")
                    return None
                    
            except requests.exceptions.RequestException as e:
                print(f"Groq request error: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None
        
        return None
    
    def generate_response(self, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> Optional[str]:
        """Generate a response from the LLM"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        return self._make_request(messages, temperature)
    
    def test_connection(self) -> bool:
        """Test if the Groq API is working"""
        if not self.is_configured() or self.disabled_reason:
            return False
        test_response = self.generate_response(
            "You are a helpful assistant.",
            "Say 'Hello' in one word."
        )
        return test_response is not None and len(test_response) > 0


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
        """Make API request with retry logic"""
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        }
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    json=payload,
                    timeout=60
                )
                
                if response.status_code == 200:
                    result = response.json()
                    if 'response' in result:
                        return result['response']
                    else:
                        print(f"Unexpected Ollama response format: {result}")
                        return None
                
                elif response.status_code == 404:
                    # Get available models for helpful error message
                    try:
                        models_response = requests.get(f"{self.base_url}/api/tags", timeout=5)
                        if models_response.status_code == 200:
                            models = models_response.json().get('models', [])
                            available_models = [model['name'].split(':')[0] for model in models]
                            print(f"Ollama model '{self.model_name}' not found. Available models: {available_models}")
                        else:
                            print(f"Ollama model '{self.model_name}' not found. Could not retrieve available models.")
                    except:
                        print(f"Ollama model '{self.model_name}' not found. Please check if Ollama is running.")
                    
                    print(f"Tip:")
                    print(f"  • Run `ollama list` to see available models.")
                    print(f"  • Either pull the model with:")
                    print(f"      ollama pull {self.model_name}")
                    print(f"  • Or change OLLAMA_MODEL_NAME in your .env to one of the installed models.")
                    return None
                
                else:
                    print(f"Ollama API request failed with status {response.status_code}: {response.text}")
                    if attempt < self.max_retries - 1:
                        time.sleep(self.retry_delay)
                    else:
                        return None
                    
            except requests.exceptions.ConnectionError:
                print(f"Cannot connect to Ollama at {self.base_url}. Make sure Ollama is running.")
                return None
            except requests.exceptions.RequestException as e:
                print(f"Ollama request error: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None
        
        return None
    
    def generate_response(self, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> Optional[str]:
        """Generate a response from the LLM"""
        return self._make_request(user_prompt, system_prompt, temperature)
    
    def test_connection(self) -> bool:
        """Test if Ollama is working and model is available"""
        try:
            # First check if Ollama is running
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                return False
            
            # Check if the specific model is available
            models = response.json().get('models', [])
            model_names = [model['name'].split(':')[0] for model in models]
            
            if self.model_name not in model_names:
                print(f"Ollama model '{self.model_name}' not found. Available models: {model_names}")
                return False
            
            # Test generation
            test_response = self.generate_response(
                "You are a helpful assistant.",
                "Say 'Hello' in one word."
            )
            return test_response is not None and len(test_response) > 0
            
        except Exception:
            return False


class LLMManager:
    """Manages multiple LLM backends with fallback"""
    
    def __init__(self):
        self.groq = GroqLLM()
        self.ollama = OllamaLLM()
        self._logged_groq_disabled = False
    
    def generate_response(self, system_prompt: str, user_prompt: str, use_groq: bool = False, temperature: float = 0.7) -> Dict[str, Any]:
        """Generate response using specified backend strategy"""
        
        used_llm = "none"
        answer = None
        groq_attempted = False
        
        if use_groq:
            # Try Groq first, then fallback to Ollama
            if self.groq.is_configured() and not self.groq.disabled_reason:
                print("Attempting to generate response with Groq...")
                groq_attempted = True
                answer = self.groq.generate_response(system_prompt, user_prompt, temperature)
            else:
                if not self._logged_groq_disabled:
                    print("[Groq] Disabled due to configuration or previous errors. Falling back to Ollama.")
                    self._logged_groq_disabled = True
            
            if answer:
                print("Successfully generated response with Groq")
                used_llm = "groq"
            elif groq_attempted:
                print("Groq failed, falling back to Ollama...")
        
        # Use Ollama (either as fallback or primary choice)
        if not answer:
            print("Generating response with Ollama...")
            answer = self.ollama.generate_response(system_prompt, user_prompt, temperature)
            
            if answer:
                print("Successfully generated response with Ollama")
                used_llm = "ollama"
        
        if not answer:
            print("Both LLM backends failed")
            used_llm = "none"
            answer = None
        
        return {
            "answer": answer,
            "used_llm": used_llm
        }
    
    def test_connections(self) -> Dict[str, bool]:
        """Test connections to all LLM backends"""
        return {
            'groq': self.groq.test_connection(),
            'ollama': self.ollama.test_connection()
        }
    
    def get_available_backends(self) -> Dict[str, bool]:
        """Get status of all backends"""
        return self.test_connections()
