import os
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
class EchoLLM:
    def generate(self, prompt):
        return prompt

class GrokLLM:
    def __init__(self, model="grok-4.3"):
        self.model = model
        self.key = os.getenv("XAI_API_KEY")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def generate(self, prompt):
        response = httpx.post(
            "https://api.x.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=30,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

class GeminiLLM:
    def __init__(self, model="gemini-3.5-flash"):
        self.model = model
        self.key = os.getenv("GEMINI_API_KEY")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    
    def generate(self, prompt):
        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self.key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=30,
        )
        response.raise_for_status()
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]