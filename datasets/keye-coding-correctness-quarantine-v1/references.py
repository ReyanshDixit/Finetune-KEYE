def sorted_roster(rows):
    return [dict(row) for row in sorted(rows, key=lambda row: row["rank"])]


def append_label(labels, section, label):
    result = {name: list(values) for name, values in labels.items()}
    result.setdefault(section, []).append(label)
    return result


def marker_offsets(text, marker):
    if not marker:
        raise ValueError("empty marker")
    offsets = []
    start = 0
    while True:
        found = text.find(marker, start)
        if found == -1:
            return offsets
        offsets.append(found)
        start = found + len(marker)


def prefix_for_bytes(text, limit):
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a nonnegative integer")
    used = 0
    for index, char in enumerate(text):
        used += len(char.encode("utf-8"))
        if used > limit:
            return text[:index]
    return text


def inventory(fetch):
    import json

    try:
        status, body = fetch(timeout=3)
    except OSError as error:
        raise RuntimeError("inventory unavailable") from error
    if status != 200:
        raise RuntimeError("unexpected inventory status")
    try:
        value = json.loads(body)
    except (ValueError, UnicodeError) as error:
        raise ValueError("invalid inventory JSON") from error
    if not isinstance(value, list):
        raise ValueError("inventory must be a list")
    return value


def retry_read(fetch):
    for attempt in range(2):
        try:
            return fetch(timeout=2)
        except TimeoutError:
            if attempt == 1:
                raise
