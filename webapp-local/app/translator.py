"""Loads the fine-tuned NLLB model (M3) and translates sentences.

The encoding and generation steps copy `src/common.py` / `src/translate.py` from the experiment so the
website produces the same output as the evaluation did:
  * source  = [src_lang_code] + tokens + </s>
  * decoding: beam search (4 beams), first generated token forced to the target-language code,
    decoder start token = </s>, repeated 4-grams blocked (chosen on the dev set in the experiment)
  * Meitei is shown to the user in Meitei Mayek, but the model works in Bengali script (see meitei.py)
"""
import os
import threading
import time

from .languages import CODES, EN
from .meitei import to_beng, to_mtei

MODEL_ID = os.environ.get("NMT_MODEL", "AI-Coder-27/nlp-exp10-m3-nllb600m-11indic")
MAX_LEN = 128


class Translator:
    def __init__(self, demo: bool = False, model_id: str = MODEL_ID, beams: int = 4, no_repeat: int = 4):
        self.demo, self.model_id, self.beams, self.no_repeat = demo, model_id, beams, no_repeat
        self.status = "loading"
        self.message = ""
        self.device_name = "cpu"
        self._lock = threading.Lock()  # one generation at a time
        self._model = self._tok = self._torch = None

    # ── loading ──────────────────────────────────────────────────────────────
    def load(self):
        try:
            if self.demo:
                self.device_name = "demo (no model)"
                self.status = "ready"
                return
            self.message = "Importing PyTorch and Transformers…"
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._torch = torch
            if torch.cuda.is_available():
                device, dtype = "cuda", torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                self.device_name = f"cuda · {torch.cuda.get_device_name(0)}"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device, dtype = "mps", torch.float32
                self.device_name = "mps · Apple GPU"
            else:
                device, dtype = "cpu", torch.float32
                self.device_name = "cpu"
            self.device = device

            self.message = f"Downloading / loading tokenizer ({self.model_id})…"
            tok = AutoTokenizer.from_pretrained(self.model_id)
            # Same step as NllbTok in the experiment: register any language code the tokenizer lacks.
            missing = [c for c in CODES.values() if c not in tok.get_vocab()]
            if missing:
                tok.add_tokens(missing, special_tokens=True)
            self._code_ids = {c: tok.convert_tokens_to_ids(c) for c in list(CODES.values()) + [EN]}
            bad = [c for c, i in self._code_ids.items() if i is None or i == tok.unk_token_id]
            if bad:
                raise RuntimeError(f"Tokenizer does not know language codes: {bad}")

            self.message = "Downloading / loading model weights (first run can be 1-2.5 GB)…"
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, torch_dtype=dtype)
            if len(tok) > model.get_input_embeddings().num_embeddings:
                raise RuntimeError(
                    f"Tokenizer has {len(tok)} tokens but the model only {model.get_input_embeddings().num_embeddings}; "
                    "the model and tokenizer do not match.")
            model.to(device).eval()
            self._tok, self._model = tok, model
            self.status, self.message = "ready", ""
        except Exception as e:  # shown in the web UI
            self.status, self.message = "error", f"{type(e).__name__}: {e}"

    # ── translating ──────────────────────────────────────────────────────────
    def translate(self, lines, lang: str, direction: str):
        """Translate a list of non-empty lines. direction is 'en-xx' or 'xx-en'."""
        if self.demo:
            time.sleep(0.4)
            return [f"[demo mode] {t}" for t in lines]

        xx_code = CODES[lang]
        src_code, tgt_code = (EN, xx_code) if direction == "en-xx" else (xx_code, EN)
        if direction == "xx-en" and lang == "mtei":
            lines = [to_beng(t) for t in lines]  # the model sees Meitei as Bengali script

        torch, tok = self._torch, self._tok
        order = sorted(range(len(lines)), key=lambda i: len(lines[i]))
        out = [None] * len(lines)
        with self._lock, torch.no_grad():
            enc = [[self._code_ids[src_code]] + tok(lines[i], add_special_tokens=False).input_ids[: MAX_LEN - 2] + [tok.eos_token_id]
                   for i in order]
            width = max(map(len, enc))
            ids = torch.tensor([e + [tok.pad_token_id] * (width - len(e)) for e in enc], device=self._model.device)
            gen = self._model.generate(
                input_ids=ids, attention_mask=ids.ne(tok.pad_token_id), num_beams=self.beams,
                forced_bos_token_id=self._code_ids[tgt_code], decoder_start_token_id=tok.eos_token_id,
                max_new_tokens=int(MAX_LEN * 1.5), no_repeat_ngram_size=self.no_repeat)
        for i, g in zip(order, gen.tolist()):
            out[i] = tok.decode(g, skip_special_tokens=True)
        if direction == "en-xx" and lang == "mtei":
            out = [to_mtei(t) for t in out]
        return out
