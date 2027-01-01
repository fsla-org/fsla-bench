"""Shared independent sampling settings for synthetic and learned workloads."""

#: WHAT A SESSION NEEDS of its platform (Blake, 2026-11-29: measurements declare their needs like tests): a timing
#: session and a memory pass the card they measure, the B200 (a measurement of one card names its model, which names
#: its architecture), and the device to themselves. None needs a clock lock (each runs at the card's own clocks, which
#: it records), and none reads the counters
TIMING_NEEDS = ["card_b200", "gpu_exclusive"]

#: Two independent passes in opposite configuration orders. Each worker runs its own sampling budget.
PROCESSES = 2
ROUNDS = 8
REPS = 11
ACTIONS = 1

#: Device tests, training actions and sessions use the same pinned CPython headers for Triton.
PYTHON_HEADERS = "@python_3_11_x86_64-unknown-linux-gnu//:python_headers"
