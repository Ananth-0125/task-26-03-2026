import google.generativeai as genai
from langchain_core.language_models import LLM
from dotenv import load_dotenv
from typing import Optional, List
import os

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

class GeminiLLM(LLM):
    model: str = "gemini-2.5-flash"
    temperature: float = 0.7

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        model = genai.GenerativeModel(self.model)
        response = model.generate_content(prompt)
        return response.text if response.text else ""

    @property
    def _identifying_params(self):
        return {
            "model": self.model,
            "temperature": self.temperature
        }

    @property
    def _llm_type(self) -> str:
        return "gemini_llm"