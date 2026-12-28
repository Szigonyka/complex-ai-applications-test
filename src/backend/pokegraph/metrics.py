from prometheus_client import Counter, Histogram

STAGE_SECONDS = Histogram(
    "pokegraph_stage_seconds",
    "Time spent in each stage of answering a question",
    ["stage", "mode"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30],
)

ANSWERS = Counter(
    "pokegraph_answers_total",
    "Number of answered and refused questions",
    ["mode", "result"],
)