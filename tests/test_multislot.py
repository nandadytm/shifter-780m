import threading
import time
import unittest

from shifter_serve.multislot import MultiSlotScheduler, plan_feed_len


class FakePagedEngine:
    """Contract-faithful mock of the worker's slot_* stdio protocol."""

    def __init__(self, capacity=2048, num_slots=2, eos=(999,)):
        self.capacity = capacity
        self.page_size = 512
        self.pages_total = capacity // self.page_size
        self.num_slots = num_slots
        self.lock = threading.Lock()
        self.eos = set(eos)
        self.slots = {s: {"pos": 0, "pages": 0, "tok": 10 + s * 100} for s in range(num_slots)}
        self.calls = []
        self.fail_on_slot = set()
        self.step_gate = None
        self._lock_state = threading.Lock()

    @property
    def pages_free(self):
        return self.pages_total - sum(v["pages"] for v in self.slots.values())

    def call(self, op, **kw):
        with self._lock_state:
            self.calls.append((op, dict(kw)))
            if op == "slot_reset":
                s = kw["slot"]
                self.slots[s] = {"pos": 0, "pages": 0, "tok": 10 + s * 100}
                return {"ok": True, "slot": s, "pos": 0,
                        "pages_total": self.pages_total, "pages_free": self.pages_free}
            if op == "slot_begin":
                s = kw["slot"]
                if s in self.fail_on_slot:
                    raise RuntimeError(f"injected begin error on slot {s}")
                return {"ok": True, "slot": s}
            if op == "slot_feed":
                s = kw["slot"]
                ids = kw["ids"]
                if s in self.fail_on_slot:
                    raise RuntimeError(f"injected feed error on slot {s}")
                new_pos = self.slots[s]["pos"] + len(ids)
                need_pages = (new_pos + self.page_size - 1) // self.page_size
                other_pages = sum(v["pages"] for k, v in self.slots.items() if k != s)
                if need_pages + other_pages > self.pages_total:
                    raise RuntimeError(
                        f"KV block pool exhausted: need {need_pages} pages, free={self.pages_total - other_pages}")
                self.slots[s]["pos"] = new_pos
                self.slots[s]["pages"] = need_pages
                return {"ok": True, "slot": s, "pos": new_pos,
                        "pages": need_pages, "pages_free": self.pages_free}
            if op == "slot_step_spec":
                reqs = kw["reqs"]
                res = []
                for rq in reqs:
                    s = rq["slot"]
                    st = self.slots[s]
                    k = int(rq.get("max", 0))
                    n_emit = 1 + k
                    emitted = []
                    for _ in range(n_emit):
                        emitted.append(st["tok"])
                        st["tok"] += 1
                        st["pos"] += 1
                    res.append({"slot": s, "toks": emitted, "pos": st["pos"],
                                "drafted": k, "accepted": k})
                out = {"ok": True, "results": res, "pages_free": self.pages_free}
            elif op == "slot_step":
                reqs = kw["reqs"]
                res = []
                for rq in reqs:
                    s = rq["slot"]
                    st = self.slots[s]
                    new_pos = st["pos"] + len(rq["tokens"])
                    need_pages = (new_pos + self.page_size - 1) // self.page_size
                    other_pages = sum(v["pages"] for k, v in self.slots.items() if k != s)
                    if need_pages + other_pages > self.pages_total:
                        raise RuntimeError(f"KV block pool exhausted on slot {s}")
                    st["pos"] = new_pos
                    st["pages"] = need_pages
                    tok = st["tok"]
                    st["tok"] += 1
                    res.append({"slot": s, "pos": new_pos, "pages": need_pages, "tok": tok})
                out = {"ok": True, "results": res, "pages_free": self.pages_free}
            else:
                raise AssertionError(f"unexpected op {op}")
        if self.step_gate is not None:
            self.step_gate.wait(timeout=2.0)
        return out


def dec_tokens(toks):
    return "".join(f"[{t}]" for t in toks)


class TestPlanFeedLen(unittest.TestCase):
    def test_lone_slot_gets_up_to_max_chunk(self):
        self.assertEqual(plan_feed_len(4000, False, 512, 2048), 2048)
        self.assertEqual(plan_feed_len(1000, False, 512, 2048), 1000)
        self.assertEqual(plan_feed_len(1, False, 512, 2048), 1)

    def test_interleaved_slot_is_capped_to_chunk(self):
        self.assertEqual(plan_feed_len(4000, True, 512, 2048), 512)
        self.assertEqual(plan_feed_len(200, True, 512, 2048), 200)

    def test_max_chunk_clamped_below_chunk(self):
        self.assertEqual(plan_feed_len(4000, False, 512, 256), 512)

    def test_lone_slot_prefill_runs_single_feed(self):
        eng = FakePagedEngine(capacity=4096, num_slots=2)
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512,
                                   max_prefill_chunk=2048, eos_ids=(999,))
        try:
            out = list(sched.run_tokens(list(range(1, 1501)), dec_tokens, 2,
                                        {"temperature": 0.0}))[-1][1]
        finally:
            sched.stop()
        self.assertEqual(out, "length")
        feeds = [c for c in eng.calls if c[0] == "slot_feed"]
        self.assertEqual(len(feeds), 1, f"expected single feed for lone 1500-tok prompt, got {feeds}")
        self.assertEqual(len(feeds[0][1]["ids"]), 1499)


class TestMultiSlotScheduler(unittest.TestCase):
    def test_dynamic_page_pool_waits_instead_of_crashing_when_other_slot_holds_pages(self):
        # Total pool = 4 pages (2048 tok).
        # Slot 0 uses 3 pages (1500 tok). Slot 1 requests 2 pages (900 tok).
        # Expected: Slot 1 waits cleanly in queue until Slot 0 finishes and frees pages,
        # then completes with finish='length' (NO KV block pool exhausted error!).
        eng = FakePagedEngine(capacity=2048, num_slots=2)
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512, eos_ids=(999,))
        results = {}
        errors = {}

        def run_job(name, n_prompt, n_gen):
            try:
                stats = {}
                chunks = list(sched.run_tokens(
                    list(range(1, n_prompt + 1)), dec_tokens, n_gen,
                    {"temperature": 0.0}, stats_out=stats))
                results[name] = (chunks[-1][1], stats["completion_tokens"])
            except Exception as exc:
                errors[name] = exc

        gate = threading.Event()
        eng.step_gate = gate
        try:
            t0 = threading.Thread(target=run_job, args=("big", 1500, 5))
            t0.start()
            # Wait deterministically until big holds all 3 pages and is blocked in decode
            for _ in range(200):
                if eng.slots[0]["pages"] == 3 and eng.slots[0]["pos"] >= 1500:
                    break
                time.sleep(0.01)
            t1 = threading.Thread(target=run_job, args=("waiter", 900, 5))
            t1.start()
            time.sleep(0.15)
            gate.set()
            t0.join(timeout=5)
            t1.join(timeout=5)
        finally:
            gate.set()
            sched.stop()

        self.assertEqual(errors, {}, f"expected no exhaustion errors, got {errors}")
        self.assertEqual(results.get("big"), ("length", 5))
        self.assertEqual(results.get("waiter"), ("length", 5))

    def test_open_ended_requests_still_admit_both_slots_concurrently(self):
        # Clients omitting max_tokens pass capacity (e.g. 2048).
        # Both short prompts MUST still run concurrently in slots 0 and 1!
        eng = FakePagedEngine(capacity=2048, num_slots=2)
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512, eos_ids=(12, 112))
        both_active = threading.Event()

        gate = threading.Event()
        orig_call = eng.call
        def spy_call(op, **kw):
            if op == "slot_step" and len(kw.get("reqs", [])) == 2:
                both_active.set()
                gate.set()
            return orig_call(op, **kw)
        eng.call = spy_call
        # Hold the very first step briefly so both threads enqueue before slot 0 finishes.
        eng.step_gate = gate

        results = {}
        def run_job(name):
            chunks = list(sched.run_tokens([1, 2, 3, 4], dec_tokens, 2048, {"temperature": 0.0}))
            results[name] = chunks[-1][1]

        try:
            t0 = threading.Thread(target=run_job, args=("a",))
            t1 = threading.Thread(target=run_job, args=("b",))
            t0.start(); t1.start()
            t0.join(timeout=5); t1.join(timeout=5)
        finally:
            gate.set()
            sched.stop()

        self.assertTrue(both_active.is_set(), "open-ended short requests serialized instead of batching!")
        self.assertEqual(results, {"a": "stop", "b": "stop"})

    def test_client_cancellation_reclaims_slot_pages_and_keeps_other_slot_alive(self):
        eng = FakePagedEngine(capacity=4096, num_slots=2)
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512, eos_ids=(999,))
        res = {}

        def canceller():
            gen = sched.run_tokens(list(range(1, 600)), dec_tokens, 50, {"temperature": 0.0})
            first = next(gen)
            gen.close()
            res["cancelled_first"] = first

        def survivor():
            stats = {}
            out = list(sched.run_tokens(list(range(1, 20)), dec_tokens, 12, {"temperature": 0.0}, stats_out=stats))
            res["survivor"] = (out[-1][1], stats["completion_tokens"])

        try:
            t0 = threading.Thread(target=canceller)
            t1 = threading.Thread(target=survivor)
            t0.start(); t1.start()
            t0.join(timeout=5); t1.join(timeout=5)
            # Wait briefly for scheduler to process cancellation reset
            for _ in range(100):
                if not sched.any_busy():
                    break
                time.sleep(0.01)
        finally:
            sched.stop()

        self.assertEqual(res.get("survivor"), ("length", 12))
        self.assertEqual(eng.pages_free, eng.pages_total, "pages leaked after client cancellation!")

    def test_chunked_prefill_interleaves_with_decoding_slot(self):
        # Slot 0 starts decoding; Slot 1 arrives with a 2000-tok prompt (4 x 512 chunks).
        # Expected: Slot 0 emits decode steps BETWEEN Slot 1's slot_feed calls!
        eng = FakePagedEngine(capacity=4096, num_slots=2)
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512, eos_ids=(999,))
        trace = []
        s0_started = threading.Event()
        s1_sent = threading.Event()

        orig_call = eng.call
        def spy(op, **kw):
            if op == "slot_step" and any(r["slot"] == 0 for r in kw.get("reqs", [])):
                s0_started.set()
                trace.append("step0")
                if not s1_sent.is_set():
                    s1_sent.wait(timeout=1.0)
            elif op == "slot_feed" and kw.get("slot") == 1:
                trace.append("feed1")
            return orig_call(op, **kw)
        eng.call = spy

        out = {}
        def run0():
            out[0] = list(sched.run_tokens([1, 2, 3], dec_tokens, 8, {"temperature": 0.0}))[-1][1]
        def run1():
            s0_started.wait(timeout=2.0)
            s1_sent.set()
            out[1] = list(sched.run_tokens(list(range(1, 2001)), dec_tokens, 2, {"temperature": 0.0}))[-1][1]

        try:
            t0 = threading.Thread(target=run0)
            t1 = threading.Thread(target=run1)
            t0.start(); t1.start()
            t0.join(timeout=5); t1.join(timeout=5)
        finally:
            s1_sent.set()
            sched.stop()

        self.assertEqual(out, {0: "length", 1: "length"})
        feed_idxs = [i for i, e in enumerate(trace) if e == "feed1"]
        self.assertGreaterEqual(len(feed_idxs), 3, f"expected chunked prefill, trace={trace}")
        between = trace[feed_idxs[0]:feed_idxs[-1]]
        self.assertIn("step0", between, f"slot 0 stalled during slot 1 prefill! trace={trace}")

    def test_third_request_queues_and_all_three_complete(self):
        eng = FakePagedEngine(capacity=4096, num_slots=2)
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512, eos_ids=(999,))
        out = {}
        errors = {}
        def worker(i):
            try:
                stats = {}
                chunks = list(sched.run_tokens([1, 2, 3], dec_tokens, 5, {"temperature": 0.0}, stats_out=stats))
                out[i] = (chunks[-1][1], stats["completion_tokens"])
            except Exception as exc:
                errors[i] = exc
        try:
            ts = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
            for t in ts: t.start()
            for t in ts: t.join(timeout=5)
        finally:
            sched.stop()
        self.assertEqual(errors, {})
        self.assertEqual(out, {0: ("length", 5), 1: ("length", 5), 2: ("length", 5)})
        self.assertEqual(eng.pages_free, eng.pages_total)

    def test_error_on_one_slot_does_not_abort_the_other_slot(self):
        eng = FakePagedEngine(capacity=4096, num_slots=2)
        eng.fail_on_slot.add(1)
        gate = threading.Event()
        eng.step_gate = gate
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512, eos_ids=(999,))
        res, errs = {}, {}
        def job(name, n):
            try:
                res[name] = list(sched.run_tokens(list(range(1, n + 1)), dec_tokens, 4, {"temperature": 0.0}))[-1][1]
            except Exception as exc:
                errs[name] = exc
        try:
            t0 = threading.Thread(target=job, args=("s0", 10))
            t0.start()
            for _ in range(100):
                if eng.slots[0]["pos"] >= 10:
                    break
                time.sleep(0.01)
            t1 = threading.Thread(target=job, args=("s1", 10))
            t1.start()
            for _ in range(100):
                if errs:
                    break
                time.sleep(0.01)
            gate.set()
            t0.join(timeout=5); t1.join(timeout=5)
        finally:
            gate.set()
            sched.stop()
        self.assertTrue(len(errs) == 1 and len(res) == 1, f"expected 1 fail + 1 pass, res={res} errs={errs}")
        self.assertEqual(list(res.values())[0], "length")

    def test_stop_ids_and_max_tokens_report_exact_finish_reason(self):
        eng = FakePagedEngine(capacity=4096, num_slots=2, eos=(999,))
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512, eos_ids=(999,))
        try:
            c1 = list(sched.run_tokens([1, 2, 3], dec_tokens, 10, {"temperature": 0.0}, stop_ids=(12,)))
            self.assertEqual(c1[-1][1], "stop")
            c2 = list(sched.run_tokens([1, 2, 3], dec_tokens, 2, {"temperature": 0.0}, stop_ids=(99,)))
            self.assertEqual(c2[-1][1], "length")
        finally:
            sched.stop()

    def test_slot_step_spec_emits_multi_tokens_and_clamps_stop_and_max_tokens(self):
        eng = FakePagedEngine(capacity=4096, num_slots=2, eos=(12,))
        eng.spec_k = 3
        sched = MultiSlotScheduler(eng, num_slots=2, prefill_chunk=512, eos_ids=(12,))
        try:
            # EOS hits on 3rd emitted token (tok=12) inside the 4-token round
            st1 = {}
            c1 = list(sched.run_tokens([1, 2, 3], dec_tokens, 10, {"temperature": 0.0}, stats_out=st1))
            self.assertEqual(c1[-1][1], "stop")
            self.assertEqual(st1["completion_tokens"], 3)
            self.assertEqual(st1["spec_rounds"], 1)
            self.assertEqual(st1["spec_drafted"], 3)
            # Reset & verify max_tokens clamping (max_tokens=5 -> emits exactly 5, finish='length')
            eng.eos = set()
            sched.eos_ids = set()
            st2 = {}
            c2 = list(sched.run_tokens([1, 2, 3], dec_tokens, 5, {"temperature": 0.0}, stats_out=st2))
            self.assertEqual(c2[-1][1], "length")
            self.assertEqual(st2["completion_tokens"], 5)
        finally:
            sched.stop()


if __name__ == "__main__":
    unittest.main()
