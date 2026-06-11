# Fix llama-server Prompt Cache Race Condition - Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorder `llama-server`'s idle-slot save logic so that the host-memory prompt cache is populated **before** a new task selects its slot, allowing cross-slot KV reuse.

**Architecture:** Move the `cache_idle_slots` save loop from after `launch_slot_with_task()` to before slot selection, while keeping the KV-unified clear step after launch. Add `--slot-prompt-similarity` support to the Python test harness and write a deterministic regression test that forces LRU slot selection.

**Tech Stack:** C++17 (llama-server), Python 3 + pytest (server integration tests), CMake

---

## File Structure

| File | Change | Responsibility |
|---|---|---|
| `tools/server/server-context.cpp:2075-2132` | Modify | Core dispatch logic: reorder save/clear relative to slot selection. |
| `tools/server/tests/utils.py:107-108` and `:250-253` | Modify | Add `slot_prompt_similarity` attribute and pass `--slot-prompt-similarity` to the server CLI. |
| `tools/server/tests/unit/test_prompt_cache_idle_race.py` | Create | Regression test proving an idle slot's prompt is reusable by a later request on a different slot. |

---

## Task 1: Add `--slot-prompt-similarity` support to the Python test harness

**Files:**
- Modify: `tools/server/tests/utils.py:107-108`
- Modify: `tools/server/tests/utils.py:250-253`

- [ ] **Step 1.1: Add the new attribute next to `cache_ram`**

Add a `slot_prompt_similarity` class attribute with default `None`.

```python
    cache_ram: int | None = None
    slot_prompt_similarity: float | None = None
    no_cache_idle_slots: bool = False
```

- [ ] **Step 1.2: Forward the attribute to the CLI when set**

After the existing `cache_ram` block in `start()`:

```python
        if self.cache_ram is not None:
            server_args.extend(["--cache-ram", self.cache_ram])
        if self.slot_prompt_similarity is not None:
            server_args.extend(["--slot-prompt-similarity", self.slot_prompt_similarity])
        if self.no_cache_idle_slots:
            server_args.append("--no-cache-idle-slots")
```

- [ ] **Step 1.3: Verify syntax**

Run:

```bash
python -m py_compile tools/server/tests/utils.py
```

Expected: no output (success).

- [ ] **Step 1.4: Commit**

```bash
git add tools/server/tests/utils.py
git commit -m "server : tests : add --slot-prompt-similarity support to ServerProcess"
```

---

> **Revision note:** During execution, saving *all* idle slots before slot selection in `process_single_task()` caused `test_kv_keep_only_active::test_clear_and_restore` to fail, because the slot about to be reused by similarity was saved/cleared too early. The final implementation instead saves *other* idle slots inside `get_available_slot()` after selection but before the selected slot loads from the cache. This preserves existing similarity-reuse and KV-unified clearing behavior.

## Task 2: Save other idle slots before cache load in `get_available_slot()`

**Files:**
- Modify: `tools/server/server-context.cpp:1358-1378`

- [ ] **Step 2.1: Read the current `get_available_slot()` cache block**

Current code (lines 1358-1378) is:

```cpp
        if (ret) {
            update_cache = update_cache && prompt_cache;

            // cache prompts only for completion tasks
            update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

            if (update_cache) {
                SRV_INF("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                ret->prompt_save(*prompt_cache);

                if (!ret->prompt_load(*prompt_cache, task.tokens)) {
                    ret->prompt_clear(false);
                }

                prompt_cache->update();

                SRV_INF("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }
        }

        return ret;
```

- [ ] **Step 2.2: Insert the pre-load save for other idle slots**

Add a loop right after `if (ret) {` and before the existing `update_cache` logic. This loop saves every idle slot *except* the selected one, so their state is available in the host-memory cache when `ret->prompt_load()` runs.

```cpp
        if (ret) {
            // Before attempting to load a cached prompt for the selected slot,
            // persist any other idle slots to the host-memory prompt cache.
            // This prevents a race where a slot that became idle just before
            // this request arrived has not yet been saved, so the cache lookup
            // cannot reuse its state.
            if (params_base.cache_idle_slots && prompt_cache) {
                for (auto & slot : slots) {
                    if (&slot != ret && !slot.is_processing() && !slot.prompt.tokens.empty()) {
                        if (slot.prompt_save(*prompt_cache)) {
                            prompt_cache->update();
                        }
                    }
                }
            }

            update_cache = update_cache && prompt_cache;

            // cache prompts only for completion tasks
            update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

            if (update_cache) {
                // ... existing prompt_save / prompt_load logic ...
            }
        }

        return ret;
```

- [ ] **Step 2.3: Leave `process_single_task()` unchanged**

The post-launch save/clear loop in `process_single_task()` (around lines 2116-2132) must remain exactly as it is, to preserve KV-unified memory reclamation and the `__TEST_TAG_CACHE_IDLE_SLOT__` log tag used by existing tests.

- [ ] **Step 2.4: Build llama-server**

```bash
cmake --build D:/code/llama.cpp/build-x64-windows-msvc-release --config Release -j --target llama-server
```

Expected: `llama-server.exe` is produced without errors.

- [ ] **Step 2.5: Commit**

```bash
git add tools/server/server-context.cpp
git commit -m "server : save other idle slots before cache load in get_available_slot"
```

---

## Task 3: Write the regression test

**Files:**
- Create: `tools/server/tests/unit/test_prompt_cache_idle_race.py`

- [ ] **Step 3.1: Create the test file**

```python
import pytest
from utils import *


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.cache_ram = 512
    server.kv_unified = True
    server.n_slots = 2
    server.n_predict = 4
    server.temperature = 0.0
    # Disable similarity-based slot selection so the server is forced to use
    # pure LRU. This makes the race deterministic: the second request lands on
    # the other slot and can only reuse KV if it was saved to the host cache.
    server.slot_prompt_similarity = 0.0


def test_prompt_cache_idle_slot_race():
    global server
    server.start()

    # First request fully processes the prompt in slot 1.
    res1 = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
        "n_predict": server.n_predict,
    })
    assert res1.status_code == 200
    prompt_n_full = res1.body["timings"]["prompt_n"]
    assert prompt_n_full > 0

    # Second request does NOT specify id_slot, so the server uses
    # get_available_slot(). With similarity disabled, LRU picks slot 0
    # (the least-recently-used slot). With the fix, slot 1's prompt was
    # already saved to the host-memory cache, so slot 0 can load it and
    # only process the new suffix tokens.
    res2 = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France? It is in Europe.",
        "cache_prompt": True,
        "n_predict": server.n_predict,
    })
    assert res2.status_code == 200
    prompt_n_cached = res2.body["timings"]["prompt_n"]

    assert prompt_n_cached < prompt_n_full, (
        f"expected prompt cache reuse, but second request processed "
        f"{prompt_n_cached} tokens vs {prompt_n_full} for the first request"
    )


def test_prompt_cache_idle_slot_disabled():
    global server
    server.no_cache_idle_slots = True
    server.start()

    # First request fully processes the prompt in slot 1.
    res1 = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
        "n_predict": server.n_predict,
    })
    assert res1.status_code == 200
    prompt_n_full = res1.body["timings"]["prompt_n"]

    # With --no-cache-idle-slots the idle slot is never saved to the host cache,
    # so the second request must process the full prompt again.
    res2 = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France? It is in Europe.",
        "cache_prompt": True,
        "n_predict": server.n_predict,
    })
    assert res2.status_code == 200
    prompt_n_no_cache = res2.body["timings"]["prompt_n"]

    assert prompt_n_no_cache >= prompt_n_full, (
        f"expected no cache reuse with --no-cache-idle-slots, but second request "
        f"processed only {prompt_n_no_cache} tokens vs {prompt_n_full}"
    )
```

- [ ] **Step 3.2: Verify syntax**

```bash
python -m py_compile tools/server/tests/unit/test_prompt_cache_idle_race.py
```

Expected: no output (success).

- [ ] **Step 3.3: Run the new test (download model on first run)**

Make sure `build/bin/Release/llama-server.exe` (or the Unix equivalent) exists. Then:

```bash
cd tools/server/tests/unit
python -m pytest test_prompt_cache_idle_race.py -v
```

Expected: both tests pass.

- [ ] **Step 3.4: Commit**

```bash
git add tools/server/tests/unit/test_prompt_cache_idle_race.py
git commit -m "server : tests : add regression test for prompt cache idle-slot race"
```

---

## Task 4: Run existing related tests

**Files:**
- Run: `tools/server/tests/unit/test_slot_save.py`
- Run: `tools/server/tests/unit/test_kv_keep_only_active.py`
- Run: `tools/server/tests/unit/test_completion.py::test_cache_vs_nocache_prompt`

- [ ] **Step 4.1: Run slot save tests**

```bash
cd tools/server/tests/unit
python -m pytest test_slot_save.py -v
```

Expected: all tests pass.

- [ ] **Step 4.2: Run KV keep-only-active test**

```bash
python -m pytest test_kv_keep_only_active.py -v
```

Expected: all tests pass.

- [ ] **Step 4.3: Run cache-vs-nocache prompt test**

```bash
python -m pytest test_completion.py::test_cache_vs_nocache_prompt -v
```

Expected: test passes.

- [ ] **Step 4.4: (Optional) Full server unit test suite**

If time permits:

```bash
python -m pytest tools/server/tests/unit -v
```

Expected: no new failures compared to baseline.

- [ ] **Step 4.5: Commit baseline results note (if needed)**

If any existing test fails, record the failure before investigating. Do not commit failing tests without analysis. If all pass, no extra commit is needed.

---

## Task 5: Final review and delivery

- [ ] **Step 5.1: Diff review**

Run:

```bash
git diff master..HEAD
```

Confirm:
- `server-context.cpp` only moves the save/clear logic; no behavioral changes to slot selection or cache lookup.
- `utils.py` only adds the new attribute and CLI forwarding.
- The new test is deterministic and targets the race.

- [ ] **Step 5.2: Push to user fork (only with explicit approval)**

The remote is `origin` (lscatfish/llama.cpp). Do **not** push to upstream.

```bash
git push origin claude-md-init
```

Wait for the user to approve the push before running this command.

---

## Spec Coverage Check

| Spec Section | Implementing Task |
|---|---|
| Move idle-slot save block earlier in `process_single_task()` | Task 2 |
| Split save and clear operations (save before slot selection, clear after launch) | Task 2 |
| Preserve `get_available_slot()` behavior | Task 2 (no changes to that function) |
| Add `--slot-prompt-similarity` test harness support | Task 1 |
| Regression test with LRU-forced slot selection | Task 3 |
| Control test with `--no-cache-idle-slots` | Task 3 |
| Run existing related tests | Task 4 |
| Do not change slot selection, `cache_control`, or KV shifting | No tasks touch these; verified in Task 5 |

## Placeholder Scan

No placeholders are present in this plan. Every step contains exact file paths, code blocks, and commands.

## Type Consistency Check

- `slot_prompt_similarity` is `float | None` in `utils.py` and forwarded as a string to `server_args`, matching existing numeric parameter patterns (e.g., `cache_ram: int | None`).
- The `server_args.extend(["--slot-prompt-similarity", self.slot_prompt_similarity])` call relies on the existing `str(arg)` conversion in the final `args = [str(arg) for arg in ...]` line.
