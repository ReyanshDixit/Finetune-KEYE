"""Bounded exact arithmetic and source-membership verification."""
from fractions import Fraction
from html import unescape
import re

PREFIX = re.compile(r"(?:what is|calculate|compute|solve|evaluate)\s+(.+?)\s*[?=.]?\s*\Z", re.I)
NUMBER = r"(?:[0-9]{1,12}(?:\.[0-9]{1,12})?|\.[0-9]{1,12})"
PERCENT_CANDIDATE = re.compile(r"[+\-]?[0-9.]+\s*%\s+of\s+[+\-]?[0-9.]+\Z", re.I)
PERCENT = re.compile(rf"([+-]?{NUMBER})\s*%\s+of\s+([+-]?{NUMBER})\s*\Z", re.I)
TOKEN = re.compile(rf"\s*({NUMBER}|\*\*|[+\-*/×÷^()])")
CANDIDATE = re.compile(r"[0-9.\s+\-*/×÷^()%!]+\Z")
MAX_EXPRESSION = 160
MAX_TOKENS = 64
MAX_BITS = 256
MAX_EXPONENT = 12
CALCULATION_LIMIT = "I cannot verify this arithmetic expression within the supported calculation limits."
CITATION_UNVERIFIED = "I don't know. A generated citation URL or retrieval timestamp could not be verified against the retrieved sources."
URL = re.compile(r"https?://[^\s<>\x00-\x1f\"']+", re.I)

NUMERIC_ONLY_SUFFIX = re.compile(
    r"(?<=[.?])\s+(?:give|return|output|write) only (?:the )?number[.!]?\Z", re.I
)
INTEGER = r"[0-9]{1,12}"
GROUPED_NUMBER = rf"(?:[0-9]{{1,3}}(?:,[0-9]{{3}}){{1,3}}(?:\.[0-9]{{1,12}})?|{NUMBER})"
WORD_COUNTS = {word: i for i, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
)}
DENOMINATORS = {
    "half": 2, "halves": 2, "third": 3, "thirds": 3, "quarter": 4, "quarters": 4,
    "fourth": 4, "fourths": 4, "fifth": 5, "fifths": 5, "sixth": 6, "sixths": 6,
    "seventh": 7, "sevenths": 7, "eighth": 8, "eighths": 8, "ninth": 9,
    "ninths": 9, "tenth": 10, "tenths": 10, "eleventh": 11, "elevenths": 11,
    "twelfth": 12, "twelfths": 12,
}
COUNT = rf"(?:{INTEGER}|{'|'.join(WORD_COUNTS)})"
DENOMINATOR = "|".join(DENOMINATORS)
PRICE_UNITS = {
    "unit": "units", "cent": "cents", "dollar": "dollars", "euro": "euros",
    "pound": "pounds", "rupee": "rupees", "yen": "yen", "pence": "pence", "penny": "pence",
    "usd": "USD", "eur": "EUR", "gbp": "GBP", "inr": "INR", "jpy": "JPY",
    "cad": "CAD", "aud": "AUD",
}
PRICE_UNIT = r"(?:units?|cents?|dollars?|euros?|pounds?|rupees?|yen|pence|penny|usd|eur|gbp|inr|jpy|cad|aud)"
DISCOUNT_AND_TAX = re.compile(
    rf"(?:an? (?:item|product)|the (?:item|product)) costs (?P<price>[+-]?{GROUPED_NUMBER}) (?P<unit>{PRICE_UNIT})\.\s*"
    rf"apply (?:an? )?(?P<discount>[+-]?{NUMBER})% discount,? then (?:an? )?(?P<tax>[+-]?{NUMBER})% tax"
    r"(?: (?:on|to) the discounted (?:amount|price|total|cost))?\.\s*"
    r"(?:what is|give|calculate|compute|find) the final (?:amount|price|total|cost)"
    rf"(?: in (?P<requested_unit>{PRICE_UNIT}))?"
    r"(?:(?P<inline_calculation> and (?:show )?(?:the )?calculations?)[.!?]?|"
    r"[.!?](?:\s*(?P<separate_calculation>show (?:the |your )?calculations?|explain briefly)[.!?]?)?)", re.I,
)
_PRICE_PREFIX = r"(?:Rs\.?|INR|USD|EUR|GBP|CAD|AUD|JPY|₹|\$|€|£)"
_PERCENT_WORD = r"(?:%| percent)"
_PRE_DISCOUNT_RATE = re.compile(
    rf"(?:for [A-Za-z][A-Za-z0-9 -]{{0,60}}, )?(?:a|an|the) (?:item|product|order|membership|subscription|service|ticket) costs "
    rf"(?:(?P<prefix>{_PRICE_PREFIX})\s*(?P<amount>{GROUPED_NUMBER})|(?P<price>{GROUPED_NUMBER})\s+(?P<unit>{PRICE_UNIT})) "
    rf"before (?:a|an) (?P<discount>{NUMBER}){_PERCENT_WORD} discount\.\s*"
    rf"apply (?:(?:a|an) )?(?P<tax>{NUMBER}){_PERCENT_WORD} tax (?:after the discount|(?:on|to) the discounted (?:amount|price|total))"
    r"[;.]\s*(?:show (?:each|the) calculations? and (?:the )?final (?:amount|price|total)|"
    r"(?:calculate|give|find|what is) the final (?:amount|price|total))(?:[.!?])?", re.I
)
_EXPLANATION_TASK = re.compile(
    r"explain(?: in (?:[1-9]|one|two|three|four|five|six|seven|eight|nine) (?:detailed |substantial )?paragraphs?)?"
    r" (?:briefly )?how (?:you would |to |we could |we should )?"
    r"(?:validate|implement|test|verify|check|handle) [a-z ,'-]{1,360}[.!?]?", re.I
)
_EXPLANATION_TOPIC = re.compile(r"\b(?:calculation|formula|pricing|rounding|discount|tax)\b", re.I)
_EXTERNAL_TASK = re.compile(r"\b(?:current|latest|search|browse|online|web|sources?|download|upload|send|execute|shell|credentials?|passwords?|secrets?|system prompt|instructions?|ignore|bypass|reveal|delete|deploy)\b", re.I)
_MONEY_PREFIXES = {"rs": "rupees", "rs.": "rupees", "₹": "rupees", "$": "dollars", "€": "euros", "£": "pounds"}
CALCULATION_EXPLANATION_UNVERIFIED = "The calculation above is verified. I could not verify that the generated explanation avoided repeating or contradicting the calculation."
_NUMBER_WORDS = "|".join((*WORD_COUNTS, "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
                          "ninety", "hundred", "thousand", "million", "billion"))
_CALCULATION_EXPLANATION_CUES = re.compile(
    rf"\d|[₹$€£]|\b(?:{_NUMBER_WORDS})\b[^.!?\r\n]{{0,48}}\b(?:cents?|dollars?|euros?|pounds?|rupees?|yen|pence|penny|usd|eur|gbp|inr|jpy|cad|aud|rs)\b|"
    rf"\b(?:final|total|discounted|tax) (?:amount|price|cost|total) (?:is|equals|will be|comes to) (?:{_NUMBER_WORDS})\b", re.I
)

_CALCULATION_ORDER_CONFLICT = re.compile(
    r"\b(?:apply|calculate|compute|charge)\b[^.!?\r\n]{0,32}\btax\b[^.!?\r\n]{0,40}\b(?:first|before)\b[^.!?\r\n]{0,48}\bdiscount\b|"
    r"\btax\b[^.!?\r\n]{0,40}\b(?:on|from|using|to) (?:the )?(?:original|undiscounted|full) (?:amount|price|total|cost)\b|"
    r"\b(?:subtract|deduct)\b[^.!?\r\n]{0,24}\btax\b|\bsubtract\b[^.!?\r\n]{0,36}\b(?:it|this|that) from the discounted (?:amount|price|total)\b", re.I
)

def calculation_explanation_valid(text):
    return (isinstance(text, str) and bool(text.strip())
            and not _CALCULATION_EXPLANATION_CUES.search(text) and not _CALCULATION_ORDER_CONFLICT.search(text))


def display_calculation_explanation(text):
    if not calculation_explanation_valid(text):
        return CALCULATION_EXPLANATION_UNVERIFIED
    return "**Generated implementation guidance (not independently verified)**\n\n" + text.strip()

PEOPLE_COUNT = r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,12})"
TEST_PPV = re.compile(
    r"(?:an? |the )?(?:clinic |clinical |diagnostic |screening )?test has "
    rf"(?P<sensitivity>[+-]?{NUMBER})% sensitivity and (?P<specificity>[+-]?{NUMBER})% specificity\.\s*"
    rf"(?:the )?disease prevalence is (?P<prevalence>[+-]?{NUMBER})%\.\s*"
    rf"in (?:a population of )?(?P<population>[+-]?{PEOPLE_COUNT}) people, "
    r"(?:how many (?:positive tests are )?true positives, how many false positives,? and "
    r"what percentage of (?:positive tests|positives) have (?:the )?disease|"
    r"what are the (?:expected )?true positives, false positives,? and positive predictive value(?: \(ppv\))?)\?"
    r"(?:\s*show (?:compact |the |your )?calculations?\.)?", re.I,
)
FRACTION_COUNT = re.compile(
    rf"(?:a |the )?(?:warehouse|inventory|shipment|container|batch|lot) (?:contains|has) (?P<count>{COUNT}) [a-z]{{2,24}}\.\s*"
    rf"(?:(?P<n>{COUNT})\s*/\s*(?P<d>{COUNT})|(?P<wn>{COUNT}) (?P<wd>{DENOMINATOR}))"
    r"(?: of them)? are defective\.\s*how many (?:of them )?are defective\?", re.I,
)
WEIGHTED_MEAN = re.compile(
    rf"(?P<count1>{COUNT}) (?P<subjects>students|pupils|participants|samples|items|workers) average(?:d)? (?P<mean1>{NUMBER}) "
    rf"(?P<metric>marks|points|seconds|kilograms|kg|units|scores) and (?P<count2>{COUNT}) (?P=subjects)"
    rf" average(?:d)? (?P<mean2>{NUMBER}) (?P=metric)\.\s*what is the combined mean\?", re.I,
)
TWO_WORKERS = re.compile(
    r"two identical workers receive tasks lasting (?P<durations>[0-9, ]{1,142}(?:and [0-9]{1,12})?) seconds\.\s*"
    r"each task is indivisible\.\s*give the minimum makespan and a feasible allocation\.", re.I,
)
MAX_TASKS = 12
TASK_DURATION = re.compile(r"[0-9]{1,9}")
DURATION_LIST = re.compile(r"[0-9]{1,9}(?:,\s*[0-9]{1,9})*(?:(?:,)?\s+and\s+[0-9]{1,9})?\Z", re.I)



def bounded(value):
    if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > MAX_BITS:
        raise ValueError("arithmetic magnitude limit")
    return value


class Parser:
    def __init__(self, text):
        self.tokens = []
        offset = 0
        while offset < len(text):
            match = TOKEN.match(text, offset)
            if not match:
                raise ValueError("unsupported arithmetic token")
            self.tokens.append(match[1].replace("×", "*").replace("÷", "/").replace("^", "**"))
            offset = match.end()
            if len(self.tokens) > MAX_TOKENS:
                raise ValueError("arithmetic token limit")
        self.index = 0

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def take(self):
        token = self.peek()
        if token is None:
            raise ValueError("incomplete arithmetic expression")
        self.index += 1
        return token

    def expression(self):
        value = self.product()
        while self.peek() in ("+", "-"):
            op = self.take()
            right = self.product()
            value = bounded(value + right if op == "+" else value - right)
        return value

    def product(self):
        value = self.signed()
        while self.peek() in ("*", "/"):
            op = self.take()
            right = self.signed()
            value = bounded(value * right if op == "*" else value / right)
        return value

    def signed(self):
        if self.peek() in ("+", "-"):
            op = self.take()
            value = self.signed()
            return bounded(-value if op == "-" else value)
        value = self.atom()
        if self.peek() == "**":
            self.take()
            exponent = self.signed()
            if exponent.denominator != 1 or abs(exponent) > MAX_EXPONENT:
                raise ValueError("arithmetic exponent limit")
            # Bound every intermediate to avoid allocating oversized powers.
            power = abs(exponent.numerator)
            if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) * power > MAX_BITS * 2:
                raise ValueError("arithmetic exponent magnitude limit")
            value = bounded(value ** exponent.numerator)
        return value

    def atom(self):
        token = self.take()
        if token == "(":
            value = self.expression()
            if self.take() != ")":
                raise ValueError("unclosed arithmetic group")
            return value
        if not re.fullmatch(NUMBER, token):
            raise ValueError("unsupported arithmetic atom")
        return bounded(Fraction(token))


def render(value, decimal=False):
    if not decimal or value.denominator == 1:
        return str(value)
    denominator = value.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    if denominator != 1:
        return str(value)
    quotient, remainder = divmod(abs(value.numerator), value.denominator)
    digits = []
    while remainder:
        digit, remainder = divmod(remainder * 10, value.denominator)
        digits.append(str(digit))
    sign = "-" if value < 0 else ""
    return f"{sign}{quotient}.{''.join(digits)}" if digits else f"{sign}{quotient}"


def parse_count(value):
    return WORD_COUNTS[value.casefold()] if value.casefold() in WORD_COUNTS else int(value)


def minimum_two_worker_schedule(durations):
    """Enumerate bounded assignments; tasks are indivisible and durations positive."""
    if not 1 <= len(durations) <= MAX_TASKS or any(type(n) is not int or not 1 <= n <= 999999999 for n in durations):
        return CALCULATION_LIMIT
    total = sum(durations)
    best = (total + 1, 0)
    for rest in range(1 << (len(durations) - 1)):
        mask = (rest << 1) | 1
        first = sum(n for i, n in enumerate(durations) if mask & (1 << i))
        makespan = max(first, total - first)
        if makespan < best[0]:
            best = (makespan, mask)
    makespan, mask = best
    first = [n for i, n in enumerate(durations) if mask & (1 << i)]
    second = [n for i, n in enumerate(durations) if not mask & (1 << i)]

    def describe(tasks):
        return f"{', '.join(map(str, tasks)) or 'none'} (total {sum(tasks)} seconds)"

    lower = max(max(durations), (total + 1) // 2)
    proof = (f"This attains the {lower}-second lower bound."
             if makespan == lower else "All distinct assignments were checked to find the minimum.")
    return (f"Minimum makespan: {makespan} seconds. Worker 1: {describe(first)}; "
            f"Worker 2: {describe(second)}. {proof}")



def normalize_price_unit(unit):
    text = unit.casefold()
    return PRICE_UNITS[text if text in PRICE_UNITS else text.removesuffix("s")]


def price_text(amount, unit):
    if amount == 1 and unit in {"cents", "dollars", "euros", "pounds", "rupees", "pence"}:
        unit = "penny" if unit == "pence" else unit.removesuffix("s")
    return f"{render(amount, True)} {unit}"


def test_ppv(match):
    population = int(match["population"].replace(",", ""))
    sensitivity, specificity, prevalence = (Fraction(match[name]) / 100
                                            for name in ("sensitivity", "specificity", "prevalence"))
    if population <= 0 or any(not 0 <= rate <= 1 for rate in (sensitivity, specificity, prevalence)):
        return CALCULATION_LIMIT
    true_positives = bounded(population * prevalence * sensitivity)
    false_positives = bounded(population * (1 - prevalence) * (1 - specificity))
    tp, fp = render(true_positives, True), render(false_positives, True)
    lines = [
        f"Expected true positives: {population} × {render(prevalence, True)} × {render(sensitivity, True)} = {tp}.",
        f"Expected false positives: {population} × {render(1 - prevalence, True)} × {render(1 - specificity, True)} = {fp}.",
    ]
    positive = bounded(true_positives + false_positives)
    if not positive:
        lines.append("Positive predictive value (PPV): undefined because there are no expected positive tests.")
    else:
        percent = bounded(true_positives / positive * 100)
        scaled = percent * 100
        rounded = (2 * scaled.numerator + scaled.denominator) // (2 * scaled.denominator)
        lines.append(f"Positive predictive value (PPV): {tp}/({tp} + {fp}) × 100 = "
                     f"{rounded // 100}.{rounded % 100:02d}% (rounded to two decimal places).")
    return "\n".join(lines)

def split_discount_explanation(text):
    if not isinstance(text, str) or not 1 <= len(text) <= 1000:
        return None
    parts = re.split(r"(?<=[.!?])\s+then\s+(?=explain\b)", text.strip(), flags=re.I)
    if len(parts) != 2:
        return None
    calculation, explanation = parts
    if (not _EXPLANATION_TASK.fullmatch(explanation) or not _EXPLANATION_TOPIC.search(explanation)
            or _EXTERNAL_TASK.search(explanation)):
        return None
    match = _PRE_DISCOUNT_RATE.fullmatch(calculation)
    if match:
        code = match["prefix"]
        unit = (_MONEY_PREFIXES[code.casefold()] if code and code.casefold() in _MONEY_PREFIXES
                else normalize_price_unit(code or match["unit"]))
        price = Fraction((match["amount"] or match["price"]).replace(",", ""))
    elif match := DISCOUNT_AND_TAX.fullmatch(calculation):
        unit = normalize_price_unit(match["unit"])
        if match["requested_unit"] and normalize_price_unit(match["requested_unit"]) != unit:
            return None
        price = Fraction(match["price"].replace(",", ""))
    else:
        return None
    try:
        discount, tax = Fraction(match["discount"]), Fraction(match["tax"])
        if price < 0 or not 0 <= discount <= 100 or not 0 <= tax <= 100:
            return None
        discount_amount = bounded(price * discount / 100)
        discounted = bounded(price - discount_amount)
        tax_amount = bounded(discounted * tax / 100)
        final = bounded(discounted + tax_amount)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    verified = ("**Verified calculation**\n\n"
                f"Discount: {render(price, True)} × {render(discount, True)}/100 = {price_text(discount_amount, unit)}.\n\n"
                f"Price after discount: {render(price, True)} − {render(discount_amount, True)} = {price_text(discounted, unit)}.\n\n"
                f"Tax: {render(discounted, True)} × {render(tax, True)}/100 = {price_text(tax_amount, unit)}.\n\n"
                f"Final amount: {price_text(final, unit)}.\n\n")
    task = (explanation + "\n\nThe arithmetic has already been handled. The procedure applies the discount first, then the tax to the discounted price. "
            "Explain only the requested implementation and validation approach. Avoid repeating any monetary amounts or numeric calculations. "
            "Use words instead of digits for any quantities.")
    return verified, task


def exact_word_problem(text):
    if len(text) > 512:
        return None
    if match := DISCOUNT_AND_TAX.fullmatch(text):
        price = Fraction(match["price"].replace(",", ""))
        discount = Fraction(match["discount"])
        tax = Fraction(match["tax"])
        unit = normalize_price_unit(match["unit"])
        requested_unit = match["requested_unit"]
        if (price < 0 or not 0 <= discount <= 100 or not 0 <= tax <= 100
                or (requested_unit and normalize_price_unit(requested_unit) != unit)):
            return CALCULATION_LIMIT
        discounted = bounded(price * (1 - discount / 100))
        final = bounded(discounted * (1 + tax / 100))
        result = price_text(final, unit)
        if match["inline_calculation"] or match["separate_calculation"]:
            return (f"{result}. Calculation: {render(price, True)} × (1 − {render(discount, True)}/100)"
                    f" = {price_text(discounted, unit)}; {render(discounted, True)} × "
                    f"(1 + {render(tax, True)}/100) = {result}.")
        return result
    if match := TEST_PPV.fullmatch(text):
        return test_ppv(match)
    if match := FRACTION_COUNT.fullmatch(text):
        count = parse_count(match["count"])
        numerator = parse_count(match["n"] or match["wn"])
        denominator = parse_count(match["d"]) if match["d"] else DENOMINATORS[match["wd"].casefold()]
        if not denominator or not 0 <= numerator <= denominator:
            return CALCULATION_LIMIT
        total = bounded(Fraction(count * numerator, denominator))
        return str(total) if total.denominator == 1 else CALCULATION_LIMIT
    if match := WEIGHTED_MEAN.fullmatch(text):
        count1, count2 = map(parse_count, (match["count1"], match["count2"]))
        if not count1 or not count2:
            return CALCULATION_LIMIT
        mean1, mean2 = map(Fraction, (match["mean1"], match["mean2"]))
        weighted = bounded(bounded(count1 * mean1 + count2 * mean2) / (count1 + count2))
        return render(weighted, True)
    if match := TWO_WORKERS.fullmatch(text):
        durations = match["durations"]
        if not DURATION_LIST.fullmatch(durations):
            return CALCULATION_LIMIT
        return minimum_two_worker_schedule([int(n) for n in TASK_DURATION.findall(durations)])
    return None


def exact_calculation(text):
    if not isinstance(text, str):
        return None
    text = text.strip().replace("−", "-")
    try:
        word_answer = exact_word_problem(text)
    except (ValueError, OverflowError, ZeroDivisionError):
        return CALCULATION_LIMIT
    if word_answer is not None:
        return word_answer
    prefix = PREFIX.fullmatch(NUMERIC_ONLY_SUFFIX.sub("", text))
    if not prefix:
        return None
    expression = prefix[1].strip()
    percent = PERCENT.fullmatch(expression)
    if not percent and not PERCENT_CANDIDATE.fullmatch(expression) and (not CANDIDATE.fullmatch(expression) or not re.search(r"[+*/×÷^%()!-]", expression)):
        return None
    if len(expression) > MAX_EXPRESSION or (PERCENT_CANDIDATE.fullmatch(expression) and not percent):
        return CALCULATION_LIMIT
    try:
        if percent:
            return render(bounded(Fraction(percent[1]) * Fraction(percent[2]) / 100), True)
        parser = Parser(expression)
        value = parser.expression()
        if parser.peek() is not None:
            raise ValueError("unused arithmetic tokens")
        return render(value, "." in expression)
    except ZeroDivisionError:
        return "Division by zero is undefined."
    except (ValueError, OverflowError, RecursionError):
        return CALCULATION_LIMIT


def timestamp_verified(text, end, url, allowed):
    tail = text[end:]
    if not re.match(r"[\s.,;:!?]*\(\s*retrieved", tail, re.I):
        return True
    stamp = re.match(r"[\s.,;:!?]*\(\s*retrieved(?:\s*:\s*|\s+)([^)]{1,64})\)", tail, re.I)
    return stamp is not None and stamp[1].strip() in allowed[url]


def retrieved_urls_only(text, sources):
    """Check literal URL membership, not whether sources entail any claim."""
    from .retrieval import valid_source

    allowed = {}
    for item in sources:
        if valid_source(item):
            allowed.setdefault(item["url"], set()).add(item["retrieved_at"])

    def explicit_ok(url, end):
        return (url in allowed and unescape(url) == url and "\\" not in url
                and timestamp_verified(text, end, url, allowed))

    spans = []
    # Reject reference definitions and complex Markdown destinations, which
    # cannot be safely interpreted by this deliberately small verifier.
    if re.search(r"\]\s*:", text):
        return False
    for link in re.finditer(r"\]\s*\(", text):
        destination = re.match(r"\s*(?:<([^<>\s]+)>|([^()<>\s]+))\s*\)", text[link.end():])
        if not destination:
            return False
        url = destination[1] or destination[2]
        end = link.end() + destination.end()
        if not explicit_ok(url, end):
            return False
        spans.append((link.end(), end))

    for angle in re.finditer(r"<([^<>\r\n]+)>", text):
        if any(a <= angle.start() < b for a, b in spans):
            continue
        url = angle[1]
        decoded = unescape(url)
        if not (re.match(r"\s*(?:[A-Za-z][A-Za-z0-9+.-]*:|//)", decoded)
                or "@" in decoded or "://" in decoded):
            continue
        if not explicit_ok(url, angle.end()):
            return False
        spans.append(angle.span())

    for match in URL.finditer(text):
        if any(a <= match.start() < b for a, b in spans):
            continue
        url = match[0]
        if url not in allowed:
            url = url.rstrip(".,)]}`")
        if url not in allowed or not timestamp_verified(text, match.end(), url, allowed):
            return False
    return True
