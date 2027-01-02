"""Tests for the ISO 6346 format and check digit."""

import sys
from pathlib import Path

import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from src.iso6346 import LETTER_VALUES, compute_check_digit, validate


class TestLetterValues:
    def test_skip_multiples_of_eleven(self):
        # 11, 22, 33 must not appear in the table.
        assert 11 not in LETTER_VALUES.values()
        assert 22 not in LETTER_VALUES.values()
        assert 33 not in LETTER_VALUES.values()

    def test_known_values(self):
        # Spot-checks from the ISO 6346 specification.
        assert LETTER_VALUES["A"] == 10
        assert LETTER_VALUES["B"] == 12     # 11 is skipped
        assert LETTER_VALUES["K"] == 21     # 22 would be next, skipped
        assert LETTER_VALUES["L"] == 23
        assert LETTER_VALUES["Z"] == 38


class TestCheckDigit:
    def test_known_valid_code(self):
        # CSQU3054383 is a canonical example from the ISO spec.
        assert compute_check_digit("CSQU305438") == 3

    def test_invalid_length_raises(self):
        with pytest.raises(ValueError):
            compute_check_digit("TOOSHORT")


class TestValidate:
    def test_canonical_valid_code(self):
        result = validate("CSQU3054383")
        assert result.is_valid
        assert result.reason == ""

    def test_lowercase_accepted(self):
        # Validation should normalise case before checking.
        assert validate("csqu3054383").is_valid

    def test_whitespace_stripped(self):
        assert validate("  CSQU3054383  ").is_valid

    def test_wrong_length(self):
        result = validate("CSQU305438")
        assert not result.is_valid
        assert "length" in result.reason

    def test_invalid_category(self):
        # 'X' is not in {U, J, Z}.
        result = validate("CSQX3054383")
        assert not result.is_valid
        assert "category" in result.reason

    def test_digits_in_letter_positions(self):
        result = validate("12QU3054383")
        assert not result.is_valid

    def test_wrong_check_digit(self):
        # Change last digit to break the check.
        result = validate("CSQU3054384")
        assert not result.is_valid
        assert "check digit" in result.reason
