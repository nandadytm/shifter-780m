"""True 2-slot continuous batching scheduler with shared dynamic 512K KV pool.

Enabled when serve.py is launched with --num-slots 2. Owns the worker subprocess
I/O lock exclusively on one scheduler thread, interleaves chunked prefills
(default 512 tokens/chunk so a 4K prefill never stalls the other decoding slot),
and steps both active slots together via {"op": "slot_step"}.
"""
from __future__ import annotations

import collections
import queue
import threading
import time


class _SlotJob:
    def __init__(self, ids, max_tokens, stop_ids, sampling, eos_ids, on_progress=None):
        self.ids = list(ids)
        self.max_tokens = int(max_tokens)
        self.stop_ids = set(stop_ids)
        self.eos_ids = set(eos_ids)
        self.sampling = dict(sampling)
        self.on_progress = on_progress
        self.q: queue.Queue = queue.Queue()
        self.cancelled = False
        self.slot = None
        self.prompt_len = len(self.ids)
        self.prefill_idx = 0
        self.pending_tok = None
        self.generated = 0
        self.spec_rounds = 0
        self.spec_drafted = 0
        self.spec_accepted = 0
        self.t_enqueue = time.monotonic()
        self.t_prefill_start = None
        self.t_prefill_end = None
        self.t_decode_start = None
        self.t_end = None
        self.finish = "stop"
        self.error = None
        self.task_id = 0


def plan_feed_len(remaining: int, other_active: bool, chunk: int, max_chunk: int) -> int:
    """Choose tokens to feed in the next slot_feed call.

    When no other slot holds work, send up to `max_chunk` remaining tokens in one
    call (single-shot large prefill uses the fast TM=128/64/32 MoE path and reads
    each expert once). When another slot is active (decoding or prefilling),
    interleave in `chunk`-sized slices so the decoding slot stays responsive.
    """
    remaining = max(1, int(remaining))
    chunk = max(1, int(chunk))
    max_chunk = max(chunk, int(max_chunk))
    limit = chunk if other_active else max_chunk
    return min(remaining, limit)


class MultiSlotScheduler:
    """Thread-safe 2-slot scheduler driving Engine's slot_* stdio ops."""

    def __init__(self, engine, num_slots: int = 2, prefill_chunk: int = 512,
                 max_prefill_chunk: int = 2048, eos_ids=()):
        self.engine = engine
        self.num_slots = max(2, int(num_slots))
        self.prefill_chunk = max(64, int(prefill_chunk))
        self.max_prefill_chunk = max(self.prefill_chunk, int(max_prefill_chunk))
        self.eos_ids = set(eos_ids)
        self._cv = threading.Condition()
        self._pending: collections.deque[_SlotJob] = collections.deque()
        self._slots: list[_SlotJob | None] = [None] * self.num_slots
        self._last_prefill_slot = -1
        self._task_seq = 0
        self._stop = False
        pages_total = int(getattr(engine, "kv_pages_total", 0) or 0)
        self._pages_total = pages_total if pages_total > 0 else int(engine.capacity // 512)
        self._pages_free = self._pages_total
        self._thread = threading.Thread(target=self._loop, name="multislot-sched", daemon=True)
        self._thread.start()

    def stop(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()

    def status(self):
        with self._cv:
            out = []
            for s in range(self.num_slots):
                j = self._slots[s]
                out.append({
                    "id": s,
                    "is_processing": j is not None,
                    "id_task": j.task_id if j is not None else -1,
                    "n_ctx": self.engine.capacity,
                    "n_prompt_tokens": j.prompt_len if j is not None else 0,
                    "n_prompt_tokens_processed": j.prefill_idx if j is not None else 0,
                    "next_token": [{"n_decoded": j.generated if j is not None else 0,
                                    "has_next_token": j is not None}],
                })
            return {
                "slots": out,
                "pages_total": self._pages_total,
                "pages_free": self._pages_free,
                "queue_len": len(self._pending),
            }

    def any_busy(self):
        with self._cv:
            return bool(self._pending) or any(j is not None for j in self._slots)

    def _finish_job(self, s: int, j: _SlotJob, finish: str | None = None, error: Exception | None = None):
        if finish is not None:
            j.finish = finish
        if error is not None:
            j.error = error
        j.t_end = time.monotonic()
        try:
            with self.engine.lock:
                res = self.engine.call(op="slot_reset", slot=s)
                if "pages_free" in res:
                    self._pages_free = int(res["pages_free"])
        except Exception:
            pass
        with self._cv:
            if self._slots[s] is j:
                self._slots[s] = None
        if j.error is not None:
            j.q.put(("error", j.error))
        else:
            j.q.put(("done", j.finish))

    def _loop(self):
        while True:
            with self._cv:
                while (not self._stop
                       and not self._pending
                       and not any(j is not None for j in self._slots)):
                    self._cv.wait(timeout=0.5)
                if self._stop:
                    return

                # 1. Admit queued jobs into free slots if the shared dynamic KV pool fits
                def _need_pages(job):
                    # Reserve prompt + currently consumed tokens (never block on open-ended max_tokens == capacity).
                    used_tok = max(job.prompt_len, job.prefill_idx + job.generated)
                    return min(self._pages_total, (max(1, used_tok) + 511) // 512)

                for s in range(self.num_slots):
                    if self._slots[s] is not None or not self._pending:
                        continue
                    while self._pending and self._pending[0].cancelled:
                        cj = self._pending.popleft()
                        cj.q.put(("done", "stop"))
                    if not self._pending:
                        break
                    cand = self._pending[0]
                    prompt_pages = (max(1, cand.prompt_len) + 511) // 512
                    if prompt_pages > self._pages_total:
                        self._pending.popleft()
                        cand.q.put(("error", ValueError(
                            f"prompt requires {prompt_pages} pages, exceeds pool ({self._pages_total})")))
                        continue
                    active_count = sum(1 for a in self._slots if a is not None)
                    reserved = sum(_need_pages(a) for a in self._slots if a is not None)
                    need = _need_pages(cand)
                    if active_count > 0 and reserved + need > self._pages_total:
                        # Defer admission cleanly until active slot(s) free pages (no mid-prefill OOM).
                        break
                    j = self._pending.popleft()
                    self._task_seq += 1
                    j.task_id = self._task_seq
                    j.slot = s
                    self._slots[s] = j

                # 2. Drop cancelled active jobs before launching GPU work
                cancelled = [(s, self._slots[s]) for s in range(self.num_slots)
                             if self._slots[s] is not None and self._slots[s].cancelled]
                active_prefill = [s for s in range(self.num_slots)
                                  if self._slots[s] is not None and not self._slots[s].cancelled
                                  and self._slots[s].prefill_idx < self._slots[s].prompt_len - 1]
                active_decode = [s for s in range(self.num_slots)
                                 if self._slots[s] is not None and not self._slots[s].cancelled
                                 and self._slots[s].prefill_idx >= self._slots[s].prompt_len - 1]

            for s, j in cancelled:
                self._finish_job(s, j, finish="stop")

            # 3. Initialize newly admitted jobs (reset + begin)
            for s in list(active_prefill) + list(active_decode):
                j = self._slots[s]
                if j is None or j.t_prefill_start is not None:
                    continue
                if j.prompt_len > self.engine.capacity:
                    self._finish_job(s, j, error=ValueError(
                        f"prompt length ({j.prompt_len}) exceeds capacity ({self.engine.capacity})"))
                    continue
                try:
                    j.t_prefill_start = time.monotonic()
                    with self.engine.lock:
                        r = self.engine.call(op="slot_reset", slot=s)
                        if "pages_free" in r:
                            self._pages_free = int(r["pages_free"])
                        if "pages_total" in r:
                            self._pages_total = int(r["pages_total"])
                        self.engine.call(
                            op="slot_begin",
                            slot=s,
                            temperature=float(j.sampling.get("temperature", 0.0)),
                            top_k=int(j.sampling.get("top_k", 0)),
                            top_p=float(j.sampling.get("top_p", 1.0)),
                            min_p=float(j.sampling.get("min_p", 0.0)),
                            presence_penalty=float(j.sampling.get("presence_penalty", 0.0)),
                            repetition_penalty=float(j.sampling.get("repetition_penalty", 1.0)),
                            seed=j.sampling.get("seed"),
                        )
                    # If prompt length is 1, ready immediately for decode
                    if j.prompt_len <= 1:
                        j.pending_tok = j.ids[0]
                        j.t_prefill_end = time.monotonic()
                except Exception as exc:
                    self._finish_job(s, j, error=exc)

            # Recompute after any init failures
            with self._cv:
                active_prefill = [s for s in range(self.num_slots)
                                  if self._slots[s] is not None and not self._slots[s].cancelled
                                  and self._slots[s].prefill_idx < self._slots[s].prompt_len - 1]
                active_decode = [s for s in range(self.num_slots)
                                 if self._slots[s] is not None and not self._slots[s].cancelled
                                 and self._slots[s].prefill_idx >= self._slots[s].prompt_len - 1
                                 and self._slots[s].pending_tok is not None]

            # 4. Interleave ONE chunk of prefill (round-robin) so decoding slots stay responsive!
            if active_prefill:
                # Pick next slot round-robin after _last_prefill_slot
                chosen = active_prefill[0]
                for s in active_prefill:
                    if s > self._last_prefill_slot:
                        chosen = s
                        break
                self._last_prefill_slot = chosen
                j = self._slots[chosen]
                if j is not None and not j.cancelled:
                    others_active = any(self._slots[o] is not None and o != chosen
                                        and not self._slots[o].cancelled
                                        for o in range(self.num_slots))
                    remaining = j.prompt_len - 1 - j.prefill_idx
                    feed_len = plan_feed_len(remaining, others_active,
                                             self.prefill_chunk, self.max_prefill_chunk)
                    end = min(j.prompt_len - 1, j.prefill_idx + feed_len)
                    chunk = j.ids[j.prefill_idx:end]
                    try:
                        with self.engine.lock:
                            res = self.engine.call(op="slot_feed", slot=chosen, ids=chunk)
                        if "pages_free" in res:
                            self._pages_free = int(res["pages_free"])
                        j.prefill_idx = end
                        if j.on_progress is not None:
                            try:
                                j.on_progress({
                                    "processed": j.prefill_idx,
                                    "total": j.prompt_len,
                                })
                            except Exception:
                                pass
                        if j.prefill_idx >= j.prompt_len - 1:
                            j.pending_tok = j.ids[-1]
                            j.t_prefill_end = time.monotonic()
                            if chosen not in active_decode:
                                active_decode.append(chosen)
                    except Exception as exc:
                        self._finish_job(chosen, j, error=exc)
                        active_decode = [s for s in active_decode if s != chosen]

            # 5. Concurrent batched decode step across all decoding slots (B=1 or B=2!)
            active_decode = [s for s in active_decode
                             if self._slots[s] is not None and not self._slots[s].cancelled
                             and self._slots[s].pending_tok is not None]
            if not active_decode:
                continue

            spec_k = int(getattr(self.engine, "spec_k", 0) or 0)
            caps = getattr(self.engine, "caps", {}) or {}
            use_lookup = bool(caps.get("prompt_lookup"))
            use_spec = spec_k > 0 or use_lookup
            reqs = []
            for s in active_decode:
                j = self._slots[s]
                if j.t_decode_start is None:
                    j.t_decode_start = time.monotonic()
                if use_spec:
                    # Lookup drafting uses "max" as its draft cap even when spec_k == 0 (MTP off).
                    base_k = max(spec_k, 4) if use_lookup else spec_k
                    rem = (j.max_tokens - j.generated) if j.max_tokens > 0 else base_k + 1
                    k_req = max(0, min(base_k, rem - 1))
                    reqs.append({"slot": s, "tok": j.pending_tok, "max": k_req})
                else:
                    reqs.append({"slot": s, "tokens": [j.pending_tok], "want_logits": True})

            try:
                with self.engine.lock:
                    res = self.engine.call(op="slot_step_spec" if use_spec else "slot_step", reqs=reqs)
                if "pages_free" in res:
                    self._pages_free = int(res["pages_free"])
            except Exception as exc:
                for s in active_decode:
                    j = self._slots[s]
                    if j is not None:
                        self._finish_job(s, j, error=exc)
                continue

            for item in res.get("results", []):
                s = int(item["slot"])
                j = self._slots[s]
                if j is None or j.cancelled:
                    continue
                if use_spec:
                    toks = [int(t) for t in item.get("toks", [])]
                    j.spec_rounds += 1
                    j.spec_drafted += int(item.get("drafted", 0))
                    j.spec_accepted += int(item.get("accepted", 0))
                else:
                    toks = [int(item["tok"])]
                for tok in toks:
                    j.generated += 1
                    j.pending_tok = tok
                    if tok in j.eos_ids or tok in j.stop_ids:
                        self._finish_job(s, j, finish="stop")
                        break
                    j.q.put(("tok", tok))
                    if j.max_tokens > 0 and j.generated >= j.max_tokens:
                        self._finish_job(s, j, finish="length")
                        break

    def run_tokens(self, ids, tok_decoder, max_tokens, sampling, stop_ids=(),
                   on_progress=None, stats_out=None):
        """Submit a request and yield (text_delta, finish_reason) concurrently."""
        j = _SlotJob(ids, max_tokens, stop_ids, sampling, self.eos_ids, on_progress=on_progress)
        with self._cv:
            self._pending.append(j)
            self._cv.notify_all()
        emitted_ids = []
        prev_text = ""
        finish = "stop"
        try:
            while True:
                kind, val = j.q.get()
                if kind == "error":
                    raise val
                if kind == "done":
                    finish = val
                    break
                emitted_ids.append(val)
                full_text = tok_decoder(emitted_ids)
                if len(full_text) >= len(prev_text):
                    delta = full_text[len(prev_text):]
                    prev_text = full_text
                    if delta:
                        yield delta, None
                else:
                    prev_text = full_text
        finally:
            if j.t_end is None:
                j.cancelled = True
        if stats_out is not None:
            t_pf_s = max(0.0, (j.t_prefill_end or j.t_end or time.monotonic())
                         - (j.t_prefill_start or j.t_enqueue))
            t_dec_s = max(0.0, (j.t_end or time.monotonic())
                          - (j.t_decode_start or j.t_end or time.monotonic()))
            tok_s = (j.generated / t_dec_s) if t_dec_s > 0 else 0.0
            stats_out.update({
                "prompt_tokens": j.prompt_len,
                "prefilled": max(0, j.prompt_len - 1),
                "prefill_s": t_pf_s,
                "cache": "miss",
                "cached_tokens": 0,
                "completion_tokens": j.generated,
                "decode_s": t_dec_s,
                "tok_s": tok_s,
                "spec_str": (f", spec {(j.generated / j.spec_rounds):.2f}/rnd ({j.spec_accepted}/{j.spec_drafted})"
                             if j.spec_rounds > 0 and j.spec_drafted > 0 else ""),
                "spec_rounds": j.spec_rounds,
                "spec_accepted": j.spec_accepted,
                "spec_drafted": j.spec_drafted,
                "effective_prompt_tokens": j.prompt_len,
                "original_prompt_tokens": j.prompt_len,
                "compaction": None,
            })
        yield "", finish
