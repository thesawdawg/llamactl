"""Native System One performance workloads, independent of text generation."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Callable

from .goals import TuningGoals
from .measure import ERR_CANCELLED, ERR_OOM, WorkloadMeasurement

DECISION_HELP = (
    "Decision models answer typed questions through /v1/systemone; they generate no tokens. "
    "Tune the largest tested state + schema context within a request-latency limit "
    "(milliseconds, 0 = off). Input TPS here is input tokens / wall time, including the "
    "decision head and local HTTP overhead. Sampling and generation TPS do not apply. "
    "Quick tests a short state; Normal adds a ~2k request; Full tests 5/25/50/75/95% "
    "of context. Full is the default for decision profiles to check near-ceiling latency. "
    "Each workload uses one four-option choice, one active request and the "
    "median of three requests after a discarded warmup. No cached-prefix priming. "
    "Reported input counts are API usage; causal decision heads may reuse template tokens. "
    "These are text-only performance probes; test decision accuracy, confidence calibration, "
    "larger question/option schemas, images and concurrency on your own data. "
    "Clef needs the whole request to fit batch-size and ubatch-size. Larger microbatches "
    "raise working memory; use the batch adjustment control or edit both sizes. "
    "The GGUF limit is a capacity ceiling, not validated decision quality at that length."
)


class DecisionBenchmark:
    """Measure typed choice latency without completion or KV-prefix requests.

    Args:
        client: HTTP client connected to the isolated trial server.
        clock: Monotonic clock, injectable for deterministic tests.
        cancel: Optional cancellation predicate checked between requests.
    """

    def __init__(self, client: Any, clock: Callable[[], float],
                 cancel: Callable[[], bool] | None = None) -> None:
        self.client, self.clock, self.cancel = client, clock, cancel
        self.sequence: int = 0

    def _json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        """Post one request and retain actionable server errors.

        Args:
            path: Relative endpoint.
            body: JSON request.

        Returns:
            Parsed response object.

        Raises:
            ValueError: On cancellation, HTTP failure or malformed response.
        """
        if self.cancel and self.cancel():
            raise ValueError(f"{ERR_CANCELLED}: stopped between decision requests")
        response = self.client.request("POST", path, json=body, timeout=300)
        try:
            data = response.json()
        except ValueError as error:
            raise ValueError(f"{path} HTTP {response.status_code}: invalid JSON response; "
                             "check that this llama.cpp build supports /v1/systemone") from error
        if response.status_code != 200:
            detail = str(data.get("error", data))[:500] if isinstance(data, dict) else str(data)[:500]
            prefix = (f"{ERR_OOM}: " if response.status_code in (400, 413, 500)
                      and any(s in detail.lower() for s in
                              ("batch size", "physical batch", "context size", "out of memory")) else "")
            raise ValueError(f"{prefix}System One HTTP {response.status_code}: {detail}. "
                             "A compatible llama.cpp build with /v1/systemone is required.")
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a JSON object")
        return data

    def _tokenize(self, text: str) -> list[int]:
        """Read actual token IDs without assuming repeated text tokenizes additively.

        Args:
            text: State text to tokenize.

        Returns:
            Validated token IDs, including any tokenizer boundary effects.

        Raises:
            ValueError: If the server does not return a list of integer token IDs.
        """
        tokens = self._json("/tokenize", {"content": text, "add_special": False}).get("tokens")
        if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
            raise ValueError("decision tokenizer did not return integer token IDs")
        return tokens

    def _request(self, state: str, label: str) -> WorkloadMeasurement:
        """Time a four-option choice and validate its probability distribution.

        Args:
            state: Synthetic text state.
            label: Workload label.

        Returns:
            End-to-end latency and input throughput, with zero generated tokens.

        Raises:
            ValueError: On malformed answers, counts or elapsed time.
        """
        criteria = {"billing": "Payments or invoices", "technical": "Bugs or outages",
                    "shipping": "Deliveries", "other": "None of these"}
        # Change the start of the state so repeated causal-head requests cannot
        # benchmark an identical cached state. Native templates may still be reused.
        self.sequence += 1
        started = self.clock()
        data = self._json("/v1/systemone", {"state": f"{self.sequence}: {state}", "questions": {
            "route": {"type": "choice", "instructions": "Which team should handle this?",
                      "criteria": criteria}}})
        elapsed = self.clock() - started
        usage, answers = data.get("usage"), data.get("answers")
        if not isinstance(usage, dict) or not isinstance(answers, dict):
            raise ValueError("System One returned invalid usage or answers")
        answer = answers.get("route")
        if not isinstance(answer, dict) or not isinstance(answer.get("probabilities"), dict):
            raise ValueError("System One returned invalid choice probabilities")
        count = usage.get("input_tokens")
        probs = answer.get("probabilities", {})
        if (type(count) is not int or count <= 0 or usage.get("output_tokens") != 0
                or not math.isfinite(elapsed) or elapsed <= 0
                or answer.get("choice") not in criteria or set(probs) != set(criteria)
                or any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1
                       for p in probs.values()) or abs(sum(probs.values()) - 1) > 0.02):
            raise ValueError("System One returned invalid usage, latency or choice probabilities")
        return WorkloadMeasurement(label=label, prompt_tokens=count, request_s=elapsed,
                                   prompt_tps=count / elapsed)

    def run(self, context: int, goals: TuningGoals) -> tuple[WorkloadMeasurement, ...]:
        """Measure short and increasingly large complete decision requests.

        Args:
            context: Available tokens per request, including the question and options.
            goals: Requested coverage level.

        Returns:
            Median latency samples with actual server-reported token counts.

        Raises:
            ValueError: If tokenization, inference or coverage validation fails.
        """
        seed = "A customer reports that checkout is failing and orders are blocked. "
        # The discarded native request measures template/schema overhead as well as
        # warming the head. No completion requests or generated warmup tokens are used.
        warm = self._request(seed, "Decision warmup")
        seed_tokens = self._tokenize(seed)
        overhead = max(0, warm.prompt_tokens - len(seed_tokens)) + 32
        available = context - overhead
        if available < 1:
            raise ValueError(f"{ERR_OOM}: decision schema leaves no room for state in {context} tokens")
        requested = [("Decision short", 256)]
        if goals.benchmark == "normal":
            requested.append(("Decision 2k", 2048))
        elif goals.benchmark == "full":
            requested = [(f"Decision {pct}% context", max(1, int(context * pct / 100)))
                         for pct in (5, 25, 50, 75, 95)]
        maximum = max(min(available, max(1, wanted - overhead)) for _, wanted in requested)
        text = seed * (maximum // max(1, len(seed_tokens)) + 2)
        tokens: list[int] = []
        # Joining repeated text can merge boundary tokens. Grow from observed token
        # counts, as the generation benchmark does, rather than rejecting a valid tokenizer.
        for _ in range(8):
            tokens = self._tokenize(text)
            if len(tokens) >= maximum:
                break
            text += text
        if len(tokens) < maximum:
            raise ValueError(f"decision tokenizer returned only {len(tokens)} token IDs; "
                             f"needed {maximum} after expanding the benchmark input")
        results: list[WorkloadMeasurement] = []
        for label, wanted in requested:
            count = min(available, max(1, wanted - overhead))
            if count + overhead < wanted:
                label += f" (reduced to fit {context} context)"
            state = self._json("/detokenize", {"tokens": tokens[:count]})["content"]
            samples = [self._request(state, label) for _ in range(3)]
            if any(w.prompt_tokens > context or w.prompt_tokens < count // 2 for w in samples):
                raise ValueError("decision context coverage was truncated or exceeded the allocation")
            median = sorted(samples, key=lambda w: w.request_s)[1]
            results.append(replace(median, samples=3))
        return tuple(results)
