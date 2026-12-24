"""Assistant-only loss labels: mask system and user tokens, supervise the answer and closing token."""
from __future__ import annotations

IGNORE_INDEX = -100
START = "<|im_start|>"
END = "<|im_end|>"

def render_chat(messages):
    return "".join(f"{START}{message['role']}\n{message['content']}{END}\n" for message in messages)

def assistant_spans(messages):
    spans, offset = [], 0
    for message in messages:
        prefix = f"{START}{message['role']}\n"
        end = offset + len(prefix) + len(message["content"]) + len(END)
        if message["role"] == "assistant":
            spans.append((offset + len(prefix), end))
        offset = end + 1
    return spans

def labels_from_offsets(input_ids, offsets, spans, eos_token_id, special_ids):
    labels, eos_count, content_count = [], [0] * len(spans), [0] * len(spans)
    for token, (left, right) in zip(input_ids, offsets, strict=True):
        span_idx = next((i for i, (start, stop) in enumerate(spans) if start <= left < right <= stop), None)
        labels.append(IGNORE_INDEX if span_idx is None else token)
        if span_idx is not None:
            if token == eos_token_id:
                eos_count[span_idx] += 1
            elif token in special_ids:
                raise ValueError("Unexpected special token in supervised answer")
            else:
                content_count[span_idx] += 1
    if not spans or any(count != 1 for count in eos_count) or any(count == 0 for count in content_count):
        raise ValueError("Incomplete assistant supervision")
    return labels

def encode_assistant_only(tokenizer, messages):
    rendered = render_chat(messages)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = list(encoded.input_ids)
    offsets = list(encoded.offset_mapping)
    if len(input_ids) != len(offsets):
        raise ValueError("Tokenizer did not return aligned offsets")
    labels = labels_from_offsets(
        input_ids, offsets, assistant_spans(messages), tokenizer.eos_token_id, set(tokenizer.all_special_ids)
    )
    return input_ids, labels

def supervised_positions(labels):
    return [index for index, value in enumerate(labels) if value != IGNORE_INDEX]
