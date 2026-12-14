"""OpenAI-compatible text judge for ProactiveVideoQA."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os


class TextJudge:
    def __init__(self, model, system_prompt, temperature, max_tokens):
        self.model, self.instruction = model, system_prompt
        self.temperature, self.max_tokens = temperature, max_tokens

    def generate(self, message, dataset=None):
        from openai import OpenAI
        prompt = "\n".join(item["value"] for item in message)
        result = OpenAI().chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": self.instruction},
                                        {"role": "user", "content": prompt}],
            temperature=self.temperature, max_tokens=self.max_tokens, n=1)
        return result.choices[0].message.content


def build_judge(**settings):
    return TextJudge(**settings)


def judge_answers(judge, prompts, cache, workers):
    """Resume an interrupted text-judging pass using one cached result per prompt."""
    done = json.loads(cache.read_text()) if cache.exists() else {}
    pending = [(key, prompt) for key, prompt in prompts if key not in done]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(judge.generate, [{"type": "text", "value": prompt}]): key
                   for key, prompt in pending}
        for future in as_completed(futures):
            key = futures[future]
            content = future.result()
            done[key] = {"custom_id": key, "content": content}
            temporary = cache.with_name(f".{cache.name}.{os.getpid()}")
            temporary.write_text(json.dumps(done))
            temporary.replace(cache)
    return [done[key] for key, _ in prompts]
