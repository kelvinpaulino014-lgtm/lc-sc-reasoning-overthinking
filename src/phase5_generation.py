"""Shared Phase 5 generation for blind collection and actual GPU benchmarking."""
import hashlib
import math
import time

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PROMPT = "You are a precise math assistant. Solve the problem step by step and put your final answer inside \\boxed{}."
GENERATION = {"max_new_tokens": 384, "do_sample": True, "temperature": 0.7,
              "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.1}
SCHEMA = "phase5-real-v1"


def batch_seed(row, batch_idx, n):
    key = f"{SCHEMA}|{row['dataset']}|{row['question_id']}|{n}|{batch_idx}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


class Deadline(StoppingCriteria):
    def __init__(self, until):
        self.until = until
        self.expired = False

    def __call__(self, input_ids, scores, **kwargs):
        self.expired = time.time() >= self.until
        return self.expired


def load_model():
    model_path = snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16,
                                                 device_map="cuda", local_files_only=True).eval()
    return model, tok


def token_statistics(generated, scores):
    """Measure the actual sampling distribution following logits processors and warpers."""
    if generated.shape[1] != len(scores):
        raise ValueError("Number of score frames differs from number of generation steps")
    chunks_h, chunks_p = [], []
    for start in range(0, len(scores), 4):
        chunk = torch.stack(scores[start:start + 4]).float()
        log_p = chunk.log_softmax(dim=-1)
        picked = generated[:, start:start + len(chunk)].T.unsqueeze(-1)
        chunks_h.append(torch.special.entr(log_p.exp()).sum(dim=-1))
        chunks_p.append(log_p.gather(-1, picked).squeeze(-1))
    return torch.cat(chunks_h).T.tolist(), torch.cat(chunks_p).T.tolist()


@torch.inference_mode()
def generate_batch(model, tokenizer, row, batch_idx, n, deadline, *, telemetry=True):
    if n not in (2, 4) or batch_idx not in (0, 1) or (n == 4 and batch_idx == 1):
        raise ValueError("Batch configuration must be 2x2 or 1x4")
    if time.time() >= deadline:
        return None
    seed = batch_seed(row, batch_idx, n)
    torch.manual_seed(seed)
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": row["question"].strip()}]
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                        return_tensors="pt").to("cuda")
    stop = Deadline(deadline)
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                         **GENERATION, num_return_sequences=n,
                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                         output_scores=telemetry, return_dict_in_generate=True,
                         stopping_criteria=StoppingCriteriaList([stop]))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if stop.expired:
        return None
    generated = out.sequences[:, ids.shape[1]:]
    entropy, logprob = token_statistics(generated, out.scores) if telemetry else ([[]] * n, [[]] * n)
    traces = []
    for idx, sequence in enumerate(generated.tolist()):
        eos = tokenizer.eos_token_id in sequence
        length = sequence.index(tokenizer.eos_token_id) + 1 if eos else len(sequence)
        if not eos and length != GENERATION["max_new_tokens"]:
            raise ValueError("An unfinished sequence is shorter than the declared token budget")
        if eos and any(t != tokenizer.pad_token_id for t in sequence[length:]):
            raise ValueError("Unexpected token after first EOS")
        h, lp = entropy[idx][:length], logprob[idx][:length]
        if telemetry and (not all(math.isfinite(v) for v in h + lp) or min(h) < -1e-5 or max(lp) > 1e-5):
            raise ValueError("Invalid token telemetry")
        token_ids = sequence[:length]
        traces.append({"sample_idx": batch_idx * n + idx, "token_ids": token_ids,
                       "text": tokenizer.decode(token_ids, skip_special_tokens=True),
                       "entropies": h, "logprobs": lp, "eos": eos})
    return {"seed": seed, "traces": traces, "elapsed_sec": elapsed,
            "prompt_tokens": ids.shape[1], "batch_steps": generated.shape[1]}
