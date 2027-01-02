"""ISO 6346 container code format and check digit.

An ISO 6346 code is 11 characters:
  - Positions 0-2: owner code (3 uppercase letters)
  - Position 3:    category identifier (U, J, or Z)
  - Positions 4-9: serial number (6 digits)
  - Position 10:   check digit (1 digit, computed from positions 0-9)

Check digit algorithm:
  Each letter maps to a numeric value (10 onward, skipping multiples of 11).
  Each of the 10 characters is multiplied by 2**position, summed, mod 11, mod 10.

Reading a code from OCR text is in backend/container_codes/recovery.py.
"""

from dataclasses import dataclass


# --- Letter-to-value table (ISO 6346 spec) ---
# Values start at 10 and skip 11, 22, 33 (multiples of 11)
def _build_letter_values() -> dict[str, int]:
    values: dict[str, int] = {}
    skip = {11, 22, 33}
    v = 10
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        while v in skip:
            v += 1
        values[ch] = v
        v += 1
    return values


LETTER_VALUES = _build_letter_values()
VALID_CATEGORIES = frozenset({"U", "J", "Z"})


def _char_value(ch: str) -> int:
    """Return numeric value of a character per ISO 6346."""
    if ch.isalpha():
        return LETTER_VALUES[ch]
    return int(ch)


def compute_check_digit(code10: str) -> int:
    """Compute the check digit for the first 10 characters of an ISO 6346 code.

    Raises ValueError if input is malformed.
    """
    if len(code10) != 10:
        raise ValueError(f"Expected 10 characters, got {len(code10)}")
    code10 = code10.upper()
    if not code10[:4].isalpha() or not code10[4:].isdigit():
        raise ValueError(f"Malformed code prefix: {code10}")

    total = sum(_char_value(ch) * (2 ** i) for i, ch in enumerate(code10))
    return (total % 11) % 10


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a candidate ISO 6346 code."""
    code: str
    is_valid: bool
    reason: str = ""    # populated when is_valid is False


def validate(code: str) -> ValidationResult:
    """Validate a complete 11-character ISO 6346 code."""
    if not isinstance(code, str):
        return ValidationResult(str(code), False, "not a string")

    code = code.strip().upper()

    if len(code) != 11:
        return ValidationResult(code, False, f"length {len(code)} != 11")
    if not code[:4].isalpha():
        return ValidationResult(code, False, "first 4 chars must be letters")
    if code[3] not in VALID_CATEGORIES:
        return ValidationResult(code, False, f"category {code[3]} not in U/J/Z")
    if not code[4:].isdigit():
        return ValidationResult(code, False, "last 7 chars must be digits")

    expected = compute_check_digit(code[:10])
    actual = int(code[10])
    if expected != actual:
        return ValidationResult(
            code, False, f"check digit {actual} != expected {expected}"
        )
    return ValidationResult(code, True)
