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
