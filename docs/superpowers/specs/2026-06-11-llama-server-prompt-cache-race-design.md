# Design: Fix llama-server Prompt Cache Race Condition

**Date:** 2026-06-11  
**Author:** Claude (Assisted-by)  
**Status:** Draft  
**Related PRs/Issues:** llama.cpp PR #16391 (host-memory prompt caching), PR #21741 (`--cache-idle-slots`)

## Problem

When `llama-server` runs with `--cache-ram` and `--cache-idle-slots` (both enabled by default in LMStudio's bundled backend), idle slots are saved to the host-memory prompt cache **after** a new task has already selected its slot and started processing. This creates a race condition where the immediate next request cannot reuse the previous slot's KV state, even though the state is saved microseconds later.

Observed symptom in LMStudio logs:

```text
00:40:16  selected slot by LRU, t_last = -1
00:40:16  cache state: 0 prompts, 0.000 MiB
00:40:16  launch_slot_: id  2 | task 1241
00:40:16  saving idle slot to prompt cache
00:40:16  cache state: 1 prompts, 214.857 MiB
```

The prompt cache is empty when the new task starts, so the task re-processes the full prompt from scratch.

## Root Cause

In `tools/server/server-context.cpp`, `process_single_task()` currently executes:

1. `get_available_slot(task)` — selects a slot and tries to load from the prompt cache.
2. `launch_slot_with_task(...)` — starts the new task.
3. `cache_idle_slots` loop — saves any idle slots to the prompt cache.

Because step 3 runs after step 2, a slot that became idle just before the new request arrived has not yet been persisted to the cache when step 1 looks it up.

Additionally, `--cache-reuse` / `n_cache_reuse` cannot help here because many model contexts (e.g., multimodal or recurrent/hybrid memory) do not support KV cache shifting, so the warning `cache reuse is not supported - ignoring n_cache_reuse = N` is emitted and that path is skipped.

## Goal

Reorder the server task dispatch logic so that idle slots are saved to the host-memory prompt cache **before** the new task's slot is selected. This allows the next request to load and reuse the previous request's KV state across different slots.

## Scope

This is a **minimal fix** (Option A from brainstorming):

- Keep the idle-slot save/clear block in `process_single_task()` in its existing location (after launch).
- Inside `get_available_slot()`, persist any *other* idle slots to the host-memory prompt cache **before** the selected slot attempts to load a cached prompt.
- Keep `get_available_slot()`'s own `prompt_save` / `prompt_load` logic otherwise unchanged.
- Do **not** change slot selection strategy, Anthropic `cache_control` semantics, or KV shifting behavior.

## Proposed Change

### File: `tools/server/server-context.cpp`

The current ordering in `process_single_task()` is preserved:

1. `get_available_slot(task)` — selects a slot.
2. `launch_slot_with_task(...)` — starts the new task.
3. `cache_idle_slots` loop — saves any idle slots to the prompt cache and clears them when `kv_unified` is enabled.

The race condition is fixed inside `get_available_slot()`. After a slot `ret` has been selected but before `ret` attempts to load from the prompt cache, all *other* non-processing slots with cached tokens are saved to the prompt cache:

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
```

Notes:

- The selected slot `ret` is intentionally excluded from the pre-load save, preserving the existing behavior that a slot chosen by similarity keeps its in-slot KV and is not cleared/saved before reuse.
- The post-launch save/clear loop in `process_single_task()` remains unchanged, so KV-unified memory reclamation behavior is preserved.
- `prompt_cache::alloc` already deduplicates fully-contained prompts, so duplicate writes are harmless.
- A save failure in the pre-load loop is ignored; the new task still launches.

## Testing

### Test framework support

`ServerProcess` in `tools/server/tests/utils.py` does not currently expose `--slot-prompt-similarity`. Add a `slot_prompt_similarity` attribute and pass `--slot-prompt-similarity` to the server command line when set.

### New test file: `tools/server/tests/unit/test_prompt_cache_idle_race.py`

**Scenario:** Verify that a prompt cached by an idle slot is available to a subsequent request on a different slot.

To make the test deterministic, disable similarity-based slot selection (`--slot-prompt-similarity 0.0`) so the server is forced to use pure LRU. This guarantees the second request lands on the other slot.

```python
def test_prompt_cache_idle_slot_race():
    server = ServerPreset.tinyllama2()
    server.cache_ram = 512
    server.kv_unified = True
    server.n_slots = 2
    server.slot_prompt_similarity = 0.0  # force LRU selection
    server.start()

    # First request fully processes the prompt in slot 1.
    res1 = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France?",
        "id_slot": 1,
        "cache_prompt": True,
        "n_predict": 1,
    })
    assert res1.status_code == 200
    prompt_n_full = res1.body["timings"]["prompt_n"]

    # Second request does NOT specify id_slot, so the server uses
    # get_available_slot(). With similarity disabled, LRU picks slot 0
    # (the least-recently-used slot). With the fix, slot 1's prompt was
    # already saved to the host-memory cache, so slot 0 can load it and
    # only process the new suffix tokens.
    res2 = server.make_request("POST", "/completion", data={
        "prompt": "What is the capital of France? It is in Europe.",
        "cache_prompt": True,
        "n_predict": 1,
    })
    assert res2.status_code == 200
    prompt_n_cached = res2.body["timings"]["prompt_n"]

    assert prompt_n_cached < prompt_n_full
```

**Control test:** With `--no-cache-idle-slots`, the second request should process the full prompt again because no idle slot is saved to the host-memory cache.

### Existing tests to run

- `tools/server/tests/unit/test_slot_save.py`
- `tools/server/tests/unit/test_kv_keep_only_active.py`
- `tools/server/tests/unit/test_completion.py::test_cache_vs_nocache_prompt`

## Expected Behavior

After the fix, LMStudio/Claude Code logs should show:

```text
selected slot by LCP similarity, sim_best = 0.97..., f_keep = 0.98...
prompt eval time = XXX ms / 少量 tokens
```

instead of repeated `selected slot by LRU` with full prompt re-evaluation.

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Slight increase in request startup latency because other idle slots are saved before the cache load. | The save work was already being done on every new request; it is now done slightly earlier and scoped to slots other than the selected one. If no other slots are idle, the overhead is zero. |
| `prompt_save` failure could block task launch. | The pre-load save loop ignores failures; the task still launches. |
| Double save of an idle slot (pre-load save in `get_available_slot` + post-launch save in `process_single_task`). | `server_prompt_cache::alloc` already deduplicates fully-contained prompts, so duplicate writes are harmless. |
| Breaking similarity-based slot reuse or KV-unified memory reclamation. | The selected slot is excluded from the pre-load save, and the post-launch save/clear loop remains unchanged. |

## Non-Goals

- Implement Anthropic `cache_control: {type: "ephemeral"}` semantics.
- Change `--slot-prompt-similarity` default or slot selection algorithm.
- Enable KV cache shifting for models that do not support it.
- Modify the file-based `--prompt-cache` mechanism in `llama-cli`.
