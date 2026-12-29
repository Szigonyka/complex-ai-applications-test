import os
import httpx
class EchoLLM:
    def generate(self, prompt):
        return prompt

class GrokLLM:
    def __init__(self, model="grok-4.3"):
        self.model = model
        self.key = os.getenv("XAI_API_KEY")

    def generate(self, prompt):
        response = httpx.post(
            "https://api.x.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.key}"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

class GeminiLLM:
    def __init__(self, model="gemini-3.5-flash"):
        self.model = model
        self.key = os.getenv("GEMINI_API_KEY")

    def generate(self, prompt):
        response = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            headers={"x-goog-api-key": self.key},
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["candidates"][0]["content"]["parts"][0]["text"]