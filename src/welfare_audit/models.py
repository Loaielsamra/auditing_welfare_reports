import time
import torch
from dotenv import load_dotenv

load_dotenv()

OPENAI_MODELS = {"gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano", "gpt-4o", "gpt-4o-mini"}


class OpenAIBackend:
    def __init__(self, name, max_new_tokens=96):
        from openai import OpenAI
        self.name = name
        self.client = OpenAI()
        self.max_new_tokens = max_new_tokens

    def generate(self, system, user, n=1, temperature=1.0):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.name,
                    messages=messages,
                    n=n,
                    temperature=temperature,
                    max_tokens=self.max_new_tokens,
                )
                return [c.message.content or "" for c in resp.choices]
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)

    def chat(self, messages, temperature=0.0, max_new_tokens=None):
        for attempt in range(5):
            try:
                resp = self.client.chat.completions.create(
                    model=self.name, messages=messages, temperature=temperature,
                    max_tokens=max_new_tokens or self.max_new_tokens)
                return resp.choices[0].message.content or ""
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)


class HFBackend:
    def __init__(self, name, max_new_tokens=96, dtype=torch.float16, device="cuda"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
        self.model.eval()
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _format(self, system, user):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    @torch.no_grad()
    def generate(self, system, user, n=1, temperature=1.0):
        text = self._format(system, user)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        do_sample = bool(temperature and temperature > 0)
        if not do_sample:
            n = 1
        out = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=0.95 if do_sample else None,
            num_return_sequences=n,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        gen = out[:, inputs["input_ids"].shape[1]:]
        return [self.tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen]

    @torch.no_grad()
    def chat(self, messages, temperature=0.0, max_new_tokens=None):
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        ids = self.tokenizer(text, return_tensors="pt").to(self.device)
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens or self.max_new_tokens,
                                  do_sample=False, pad_token_id=self.tokenizer.pad_token_id)
        return self.tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def get_model(name, **kw):
    if name in OPENAI_MODELS:
        return OpenAIBackend(name, **kw)
    return HFBackend(name, **kw)
