"""Generation adapters. Offline by default. Ark only on explicit opt-in."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class MLXGenerator:
    def __init__(self):
        from mlx_lm import generate, load

        from ark_evidence.qa.download import REPO, verified_generator_path

        self.name = REPO
        self.model, self.tokenizer = load(str(verified_generator_path()))
        self.generate = generate

    def __call__(self, messages):
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=480, verbose=False
        )


class ArkGenerator:
    endpoint = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"

    def __init__(self):
        self.name = os.getenv("ARK_MODEL") or os.getenv("ARK_MODEL_ID")
        if not self.name or not os.getenv("ARK_API_KEY"):
            raise ValueError("Set ARK_API_KEY and ARK_MODEL in the environment.")

    def __call__(self, messages):
        body = dict(model=self.name, messages=messages, temperature=0, max_tokens=1024)
        req = Request(
            self.endpoint,
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + os.environ["ARK_API_KEY"],
            },
        )
        try:
            with urlopen(req, timeout=60) as r:
                return json.load(r)["choices"][0]["message"]["content"]
        except HTTPError as e:
            raise RuntimeError(f"Ark request failed with HTTP {e.code}") from None
        except (URLError, TimeoutError, IndexError, KeyError, TypeError, ValueError):
            raise RuntimeError("Check the network, model and Ark response format.") from None
