"""Layered context assembly with a hard token budget."""
from __future__ import annotations

import json
import logging

from .budget import hard_budget
from .compress import compress_retrieval, compress_text, compression_ratio
from .history import history_pair_to_drop
from .tokens import count_tokens, join_sentences, sentence_aligned, split_sentences

LOGGER = logging.getLogger("packages.context")
FILL_ORDER = ("system", "summary", "turns", "retrieval")


class ContextBudgetExceeded(ValueError):
    """Raised when pinned content cannot fit inside the hard budget."""


def _as_message(item, default_role):
    if isinstance(item, str):
        return {"role": default_role, "content": item}
    if isinstance(item, dict) and isinstance(item.get("content"), str):
        role = item.get("role") or default_role
        if not isinstance(role, str) or not role:
            raise ValueError("message role must be a non-empty string")
        return {"role": role, "content": item["content"]}
    raise TypeError("message must be a string or mapping with content")


def render_context(system_prompt, summary, turns, snippets):
    parts = [f"system: {system_prompt.strip()}"]
    if summary:
        parts.append(f"summary: {summary.strip()}")
    for turn in turns:
        parts.append(f"{turn['role']}: {turn['content'].strip()}")
    for snippet in snippets:
        parts.append(f"retrieval: {snippet['text'].strip()}")
    return "\n".join(parts)


class ContextResult:
    def __init__(
        self,
        *,
        prompt,
        messages,
        summary,
        snippets,
        hard_budget,
        prompt_tokens,
        retrieval_tokens,
        raw_retrieval_tokens,
        compression_ratio,
        decisions,
        warning_metrics,
        dropped_turns,
        compressed_turns,
        dropped_snippets,
        compressed_snippets,
        fill_order,
    ):
        self.prompt = prompt
        self.messages = messages
        self.summary = summary
        self.snippets = snippets
        self.hard_budget = hard_budget
        self.prompt_tokens = prompt_tokens
        self.retrieval_tokens = retrieval_tokens
        self.raw_retrieval_tokens = raw_retrieval_tokens
        self.compression_ratio = compression_ratio
        self.decisions = decisions
        self.warning_metrics = warning_metrics
        self.dropped_turns = dropped_turns
        self.compressed_turns = compressed_turns
        self.dropped_snippets = dropped_snippets
        self.compressed_snippets = compressed_snippets
        self.fill_order = fill_order

    def usage_fields(self):
        return {
            "prompt_tokens": self.prompt_tokens,
            "retrieval_tokens": self.retrieval_tokens,
            "compression_ratio": self.compression_ratio,
        }


class ContextBuilder:
    """Assemble cached system prompt, summary, last N turns, and retrieval."""

    def __init__(self, last_n_turns=6, retrieval_token_cap=64, top_k=4, logger=None, *, relevant_history=False):
        if type(last_n_turns) is not int or last_n_turns < 0:
            raise ValueError("last_n_turns must be a non-negative integer")
        if type(retrieval_token_cap) is not int or retrieval_token_cap < 0:
            raise ValueError("retrieval_token_cap must be a non-negative integer")
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be a non-negative integer")
        self.last_n_turns = last_n_turns
        self.retrieval_token_cap = retrieval_token_cap
        self.top_k = top_k
        self.logger = logger or LOGGER
        self.relevant_history = relevant_history

    def build(
        self,
        *,
        system_prompt,
        current_user,
        history=(),
        summary="",
        snippets=(),
        query="",
        model_context_window,
        max_output_tokens,
        safety_margin,
    ):
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt is required")
        if not isinstance(current_user, str) or not current_user.strip():
            raise ValueError("current_user is required")
        budget = hard_budget(model_context_window, max_output_tokens, safety_margin)
        history_messages = [_as_message(item, "user") for item in history or ()]
        last_n = history_messages[-self.last_n_turns :] if self.last_n_turns else []
        ranked = list(snippets or ())[: self.top_k] if self.top_k else []
        compressed, raw_retrieval, retrieval_tokens, ratio, retrieval_changed = compress_retrieval(
            ranked, self.retrieval_token_cap, query=query or current_user
        )

        state = {
            "system": system_prompt.strip(),
            "summary": summary.strip() if isinstance(summary, str) else "",
            "turns": list(last_n) + [{"role": "user", "content": current_user.strip()}],
            "snippets": compressed,
            "pinned_tail": 1,
        }
        decisions = []
        warnings = []
        dropped_turns = 0
        compressed_turns = 0
        dropped_snippets = 0
        compressed_snippets = 1 if retrieval_changed and compressed else 0
        if retrieval_changed:
            self._record(
                decisions,
                warnings,
                action="compress_retrieval",
                layer="retrieval",
                tokens_before=raw_retrieval,
                tokens_after=retrieval_tokens,
                hard_budget=budget,
            )

        def current_tokens():
            return count_tokens(
                render_context(state["system"], state["summary"], state["turns"], state["snippets"])
            )

        if count_tokens(render_context(state["system"], "", [state["turns"][-1]], [])) > budget:
            self._record(
                decisions,
                warnings,
                action="reject_pinned_overflow",
                layer="pinned",
                tokens_before=current_tokens(),
                tokens_after=current_tokens(),
                hard_budget=budget,
            )
            raise ContextBudgetExceeded("pinned system prompt and current user exceed hard_budget")

        guard = 0
        while current_tokens() > budget:
            guard += 1
            if guard > 10000:
                raise ContextBudgetExceeded("context reduction exceeded safety iteration cap")
            before = current_tokens()
            if self._compress_oldest_snippet(state, query or current_user):
                compressed_snippets += 1
                self._record(
                    decisions, warnings, "compress_snippet", "retrieval", before, current_tokens(), budget
                )
                continue
            if state["snippets"]:
                state["snippets"].pop(0)
                dropped_snippets += 1
                self._record(
                    decisions, warnings, "drop_snippet", "retrieval", before, current_tokens(), budget
                )
                continue
            if self.relevant_history:
                pair_index = history_pair_to_drop(state["turns"][:-state["pinned_tail"]], current_user)
                if pair_index is not None:
                    del state["turns"][pair_index:pair_index + 2]
                    dropped_turns += 2
                    self._record(decisions, warnings, "drop_pair", "turns", before, current_tokens(), budget)
                    continue
            if self._compress_oldest_turn(state):
                compressed_turns += 1
                self._record(
                    decisions, warnings, "compress_turn", "turns", before, current_tokens(), budget
                )
                continue
            if len(state["turns"]) > state["pinned_tail"]:
                state["turns"].pop(0)
                dropped_turns += 1
                self._record(
                    decisions, warnings, "drop_turn", "turns", before, current_tokens(), budget
                )
                continue
            if self._compress_summary(state):
                self._record(
                    decisions, warnings, "compress_summary", "summary", before, current_tokens(), budget
                )
                continue
            if state["summary"]:
                state["summary"] = ""
                self._record(
                    decisions, warnings, "drop_summary", "summary", before, current_tokens(), budget
                )
                continue
            self._record(
                decisions,
                warnings,
                action="reject_unreducible",
                layer="pinned",
                tokens_before=before,
                tokens_after=before,
                hard_budget=budget,
            )
            raise ContextBudgetExceeded("assembled context exceeds hard_budget")

        prompt = render_context(state["system"], state["summary"], state["turns"], state["snippets"])
        prompt_tokens = count_tokens(prompt)
        if prompt_tokens > budget:
            raise ContextBudgetExceeded("assembled context exceeds hard_budget")
        retrieval_tokens = sum(count_tokens(item["text"]) for item in state["snippets"])
        ratio = compression_ratio(retrieval_tokens, raw_retrieval)
        self._assert_sentence_safety(history_messages, last_n, ranked, state)
        messages = [{"role": "system", "content": state["system"]}]
        if state["summary"]:
            messages.append({"role": "system", "content": state["summary"]})
        messages.extend(state["turns"])
        fill_order = ["system"]
        if state["summary"]:
            fill_order.append("summary")
        fill_order.append("turns")
        if state["snippets"]:
            fill_order.append("retrieval")
        return ContextResult(
            prompt=prompt,
            messages=messages,
            summary=state["summary"],
            snippets=state["snippets"],
            hard_budget=budget,
            prompt_tokens=prompt_tokens,
            retrieval_tokens=retrieval_tokens,
            raw_retrieval_tokens=raw_retrieval,
            compression_ratio=ratio,
            decisions=decisions,
            warning_metrics=warnings,
            dropped_turns=dropped_turns,
            compressed_turns=compressed_turns,
            dropped_snippets=dropped_snippets,
            compressed_snippets=compressed_snippets,
            fill_order=tuple(fill_order),
        )

    def _compress_oldest_snippet(self, state, query):
        if not state["snippets"]:
            return False
        snippet = state["snippets"][0]
        sentences = split_sentences(snippet["text"])
        if len(sentences) <= 1:
            return False
        target = max(count_tokens(sentences[0]), count_tokens(snippet["text"]) - 1)
        compressed, used, changed = compress_text(snippet["text"], target, query=query)
        if not changed or used == 0 or compressed == snippet["text"]:
            # Drop the oldest sentence to guarantee progress without mid-sentence cuts.
            remaining = join_sentences(sentences[1:])
            if not remaining:
                return False
            snippet["text"] = remaining
            return True
        snippet["text"] = compressed
        return True

    def _compress_oldest_turn(self, state):
        reducible = len(state["turns"]) - state["pinned_tail"]
        if reducible <= 0:
            return False
        turn = state["turns"][0]
        sentences = split_sentences(turn["content"])
        if len(sentences) <= 1:
            return False
        turn["content"] = join_sentences(sentences[1:])
        return True

    def _compress_summary(self, state):
        sentences = split_sentences(state["summary"])
        if len(sentences) <= 1:
            return False
        state["summary"] = join_sentences(sentences[1:])
        return True

    def _record(self, decisions, warnings, action, layer, tokens_before, tokens_after, hard_budget):
        decision = {
            "action": action,
            "layer": layer,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "hard_budget": hard_budget,
        }
        decisions.append(decision)
        metric = "context_budget_pressure"
        if metric not in warnings:
            warnings.append(metric)
        self.logger.info("context_budget_decision %s", json.dumps(decision, sort_keys=True))
        self.logger.warning("metric=%s action=%s layer=%s", metric, action, layer)

    def _assert_sentence_safety(self, history_messages, last_n, ranked, state):
        sources = [item["content"] for item in history_messages]
        sources.extend(item["content"] for item in last_n)
        if state["summary"]:
            sources.append(state["summary"])
        for snippet in ranked:
            text = snippet if isinstance(snippet, str) else snippet.get("text", "")
            sources.append(text)
        assembled_bits = [state["summary"]] + [turn["content"] for turn in state["turns"][:-1]]
        assembled_bits.extend(item["text"] for item in state["snippets"])
        for bit in assembled_bits:
            if not bit:
                continue
            if not any(sentence_aligned(source, bit) or bit in source for source in sources if source):
                # Compressed extractive output is a subset of source sentences.
                source_sentences = set()
                for source in sources:
                    source_sentences.update(split_sentences(source))
                if not all(sentence in source_sentences for sentence in split_sentences(bit)):
                    raise RuntimeError("context builder produced a mid-sentence fragment")
