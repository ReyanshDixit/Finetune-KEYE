"""Bounded exact arithmetic and source-membership verification."""
from fractions import Fraction
import re

PREFIX = re.compile(r"(?:what is|calculate|compute|solve|evaluate)\s+(.+?)\s*[?!=.]?\s*\Z", re.I)
NUMBER = r"(?:[0-9]{1,12}(?:\.[0-9]{1,12})?|\.[0-9]{1,12})"
PERCENT_CANDIDATE = re.compile(r"[+\-]?[0-9.]+\s*%\s+of\s+[+\-]?[0-9.]+\Z", re.I)
PERCENT = re.compile(rf"([+-]?{NUMBER})\s*%\s+of\s+([+-]?{NUMBER})\s*\Z", re.I)
TOKEN = re.compile(rf"\s*({NUMBER}|\*\*|[+\-*/×÷^()])")
CANDIDATE = re.compile(r"[0-9.\s+\-*/×÷^()%]+\Z")
MAX_EXPRESSION = 160
MAX_TOKENS = 64
MAX_BITS = 256
MAX_EXPONENT = 12
CALCULATION_LIMIT = "I cannot verify this arithmetic expression within the supported calculation limits."
CITATION_UNVERIFIED = "I don't know. A generated citation URL or retrieval timestamp could not be verified against the retrieved sources."
URL = re.compile(r"https?://[^\s<>\x00-\x1f\"']+", re.I)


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


def exact_calculation(text):
    if not isinstance(text, str):
        return None
    prefix = PREFIX.fullmatch(text.strip())
    if not prefix:
        return None
    expression = prefix[1].strip()
    percent = PERCENT.fullmatch(expression)
    if not percent and not PERCENT_CANDIDATE.fullmatch(expression) and (not CANDIDATE.fullmatch(expression) or not re.search(r"[+*/×÷^%()-]", expression)):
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


def retrieved_urls_only(text, sources):
    """Check URL membership, not whether a cited source entails any claim."""
    from .retrieval import valid_source

    allowed = {}
    for item in sources:
        if valid_source(item):
            allowed.setdefault(item["url"], set()).add(item["retrieved_at"])
    for match in URL.finditer(text):
        url = match[0]
        if url not in allowed:
            url = url.rstrip(".,)]}`")
        if url not in allowed:
            return False
        stamp = re.match(r"\s*\(retrieved\s+([^)]{1,64})\)", text[match.end():], re.I)
        if stamp and stamp[1] not in allowed[url]:
            return False
    return True
