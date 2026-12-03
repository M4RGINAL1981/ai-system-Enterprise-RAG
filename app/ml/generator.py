import os, requests, json
from typing import Iterator

class OllamaGenerator:
    def __init__(self):
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.model = os.getenv("OLLAMA_MODEL", "qwen3:14b")

    def generate_answer(self, question: str, contexts: list[str]) -> str | None:
        if not contexts: return None 
        
        joined_contexts = "\n---\n".join(contexts)
        prompt = f"""Роль: Ты помощник по регламенту допозитория АО 'БКС Банк'. 
        Правило: Отвечай на русском языке строго на основе приведённых ниже фрагметов; 
        Не придумывай факты, которых нет в тексте. Contexts:{joined_contexts}, Qustion:{question}"""

        try:
            response = requests.post(
                f"{self.ollama_url.rstrip('/')}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "think": False,
                    "options": {
                        "num_predict": 600,
                        "temperature": 0.1,
                    },
                },
                timeout=(5, 90),
            )
            response.raise_for_status()
            payload = response.json()
            answer_text = payload.get("response", "").strip()
            if len(answer_text) == 0: return None 
            return answer_text
        except (requests.RequestException, ValueError):
            return None 

    def stream_answer(self, question: str, contexts: list[str]) -> Iterator[str]:
        if not contexts: return 

        joined_contexts = "\n---\n".join(contexts)
        prompt = f"""Роль: Ты помощник по регламенту допозитория АО 'БКС Банк'. 
        Правило: Отвечай на русском языке строго на основе приведённых ниже фрагметов; 
        Не придумывай факты, которых нет в тексте. Contexts:{joined_contexts}, Qustion:{question}"""

        try:
            with requests.post(f"{self.ollama_url.rstrip('/')}/api/generate", 
                               json={"model": self.model, 
                                    "prompt": prompt, 
                                    "stream": True, 
                                    "think": False, 
                                    "options": {
                                        "num_predict": 600, 
                                        "temperature": 0.1
                                    }}, 
                               stream=True, timeout=(5, 120)) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line: continue
                    
                    chunk = json.loads(line)
                    token_text = chunk.get("response", "")

                    if token_text: yield token_text
                    if chunk.get("done"): break

        except requests.RequestException:
            return