import importlib.util
import json
import os
import tiktoken
from tiktoken.load import load_tiktoken_bpe


PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class Qwen4FastTokenizer:
    """Exact Qwen4 BPE + Chat Encoder without requiring transformers."""

    def __init__(self, model_dir: str = "/Users/shunta/Models/Qwen--Qwen4-35B-A3B"):
        self.model_dir = model_dir
        vocab_file = os.path.join(model_dir, "tiktoken.model")
        tok_cfg_path = os.path.join(model_dir, "tokenizer_config.json")
        with open(tok_cfg_path, "r", encoding="utf-8") as f:
            tok_cfg = json.load(f)

        added = tok_cfg.get("added_tokens_decoder", {})
        known_specials = {}
        for tid_str, info in added.items():
            known_specials[int(tid_str)] = info["content"] if isinstance(info, dict) else str(info)

        mergeable_ranks = load_tiktoken_bpe(vocab_file)
        self.num_base_tokens = len(mergeable_ranks)
        final_vocab_size = self.num_base_tokens + 276
        self.special_tokens = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(self.num_base_tokens, final_vocab_size)
        }
        self.special_id_set = set(self.special_tokens.values())

        self.enc = tiktoken.Encoding(
            name="qwen4",
            pat_str=PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        assert self.enc.n_vocab == 248320, f"Unexpected vocab size: {self.enc.n_vocab}"

        self.eos_id = self.special_tokens["<|im_end|>"]
        self.eot_id = self.special_tokens["<|endoftext|>"]
        self.think_start_id = self.special_tokens["<think>"]
        self.think_end_id = self.special_tokens["</think>"]

        # Load official Qwen4ChatEncoder
        import sys
        enc_path = os.path.join(model_dir, "encoding_qwen4.py")
        spec = importlib.util.spec_from_file_location("encoding_qwen4", enc_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["encoding_qwen4"] = mod
        spec.loader.exec_module(mod)
        self.chat_encoder = mod.Qwen4ChatEncoder(self)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        return self.tokenize_segment(text, allow_special=allow_special)

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        add_generation_prompt: bool = True,
        reasoning_effort: str = "off",
        enable_thinking: bool | None = None,
    ) -> list[int]:
        return self.chat_encoder.render_tokens(
            messages,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )

    def decode(self, token_ids: int | list[int], skip_special_tokens: bool = False) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if skip_special_tokens:
            token_ids = [t for t in token_ids if t not in self.special_id_set]
        return self.enc.decode(token_ids)


if __name__ == "__main__":
    tok = Qwen4FastTokenizer()
    s = "Q: 時計の長針と短針が1日に重なる回数は？\nA:"
    ids = tok.encode(s)
    print("Completion ids:", len(ids), ids)
    print("Decoded:", repr(tok.decode(ids)))
    chat_ids = tok.apply_chat_template(
        [{"role": "user", "content": "時計の長針と短針が1日に重なる回数は？"}],
        reasoning_effort="off",
    )
    print("Chat (off) ids:", len(chat_ids), chat_ids[:10], "...", chat_ids[-8:])
    print("Chat decoded:", repr(tok.decode(chat_ids)))
