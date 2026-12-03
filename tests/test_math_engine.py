"""Comprehensive unit tests for the deterministic SymPy math validation engine."""

import pytest

from backend.math_engine.arithmetic_prog import ArithmeticProgressionValidator
from backend.math_engine.linear_equations import LinearEquationsValidator
from backend.math_engine.parser import (
    MathParseError,
    UnsafeExpressionError,
    ValidationStatus,
    parse_expression,
)
from backend.math_engine.quadratic import QuadraticValidator


# --- Safe Parser & Security Tests ---


def test_parser_rejects_unsafe_expressions():
    """Unsafe tokens and arbitrary Python code must be rejected."""
    for bad in ("__import__('os')", "eval('1+1')", "lambda x: x", "os.system('ls')", "x; y"):
        with pytest.raises((UnsafeExpressionError, MathParseError)):
            parse_expression(bad)


def test_parser_rejects_division_by_zero_and_malformed():
    """Division by zero and empty/malformed expressions must raise MathParseError."""
    with pytest.raises(MathParseError):
        parse_expression("1 / 0")
    with pytest.raises(MathParseError):
        parse_expression("2 / (3 - 3)")
    with pytest.raises(MathParseError):
        parse_expression("")
    with pytest.raises(MathParseError):
        parse_expression("2x + * 3")


# --- Linear Equations Tests ---


def test_linear_correct_transformations_substitution_and_elimination():
    """Both substitution and elimination steps are accepted without forcing one method."""
    validator = LinearEquationsValidator()
    system = ["2x + y = 7", "x - y = 2"]

    # Substitution: x = y + 2 from eq2, then 2(y + 2) + y = 7
    res_iso = validator.validate_step("x - y = 2", "x = y + 2")
    assert res_iso.is_valid is True

    res_sub = validator.validate_step("2x + y = 7", "2(y + 2) + y = 7", context_equations=system)
    assert res_sub.is_valid is True

    # Elimination: adding eq1 and eq2 -> 3x = 9
    res_elim = validator.validate_step("2x + y = 7", "3x = 9", context_equations=system)
    assert res_elim.is_valid is True


def test_linear_sign_and_arithmetic_errors():
    """Sign errors and arithmetic errors are caught."""
    validator = LinearEquationsValidator()

    # Sign error: x - y = 2 -> x = 2 - y (forgot to flip -y to +y)
    res_sign = validator.validate_step("x - y = 2", "x = 2 - y")
    assert res_sign.is_valid is False
    assert res_sign.status == ValidationStatus.INVALID

    # Arithmetic error in 2(x + 3) = 14 -> x + 3 = 14
    res_arith = validator.validate_step("2(x + 3) = 14", "x + 3 = 14")
    assert res_arith.is_valid is False


def test_linear_final_answer_validation():
    """Valid and invalid final answers for a pair of linear equations."""
    validator = LinearEquationsValidator()
    system = ["2x + y = 7", "x - y = 2"]

    ok = validator.validate_final_answer(system, {"x": "3", "y": "1"})
    assert ok.is_valid is True

    wrong = validator.validate_final_answer(system, {"x": "2", "y": "3"})
    assert wrong.is_valid is False


def test_linear_division_by_zero_in_step():
    """Division by zero in a submitted step is safely rejected."""
    validator = LinearEquationsValidator()
    res = validator.validate_step("2x + y = 7", "x = 7 / 0")
    assert res.is_valid is False
    assert res.status == ValidationStatus.INVALID


# --- Quadratic Equations Tests ---


def test_quadratic_factorization_and_alternative_methods():
    """Factorization and equivalent rearrangements are both accepted."""
    validator = QuadraticValidator()
    eq = "x^2 - 5x + 6 = 0"

    assert validator.validate_step(eq, "(x - 2)(x - 3) = 0").is_valid is True
    assert validator.validate_step(eq, "x^2 - 2x - 3x + 6 = 0").is_valid is True
    assert validator.validate_step(eq, "x = 2, x = 3").is_valid is True


def test_quadratic_sign_error_and_incorrect_roots():
    """Wrong factorization signs and wrong final roots are rejected."""
    validator = QuadraticValidator()
    eq = "x^2 - 5x + 6 = 0"

    assert validator.validate_step(eq, "(x + 2)(x - 3) = 0").is_valid is False
    assert validator.validate_final_answer(eq, ["-2", "3"]).is_valid is False
    assert validator.validate_final_answer(eq, ["2", "3"]).is_valid is True


def test_quadratic_exact_symbolic_roots_and_nature():
    """Exact radical roots and nature of roots via discriminant are validated."""
    validator = QuadraticValidator()
    eq = "x^2 - 2 = 0"

    assert validator.validate_final_answer(eq, ["sqrt(2)", "-sqrt(2)"]).is_valid is True
    assert validator.validate_discriminant("x^2 - 5x + 6 = 0", "D = 1").is_valid is True
    assert validator.validate_discriminant("x^2 - 5x + 6 = 0", "D = -1").is_valid is False

    assert validator.validate_nature_of_roots("x^2 - 4x + 4 = 0", "two equal real roots").is_valid is True
    assert validator.validate_nature_of_roots("x^2 + 1 = 0", "no real roots").is_valid is True
    assert validator.validate_nature_of_roots("x^2 + 1 = 0", "two distinct real roots").is_valid is False


# --- Arithmetic Progressions Tests ---


def test_ap_common_difference_and_sign_error():
    """Validate common difference including fractions and catch sign flip."""
    validator = ArithmeticProgressionValidator()

    assert validator.validate_common_difference(["2", "5", "8", "11"], "3").is_valid is True
    assert validator.validate_common_difference(["1/2", "1", "3/2"], "1/2").is_valid is True

    sign_err = validator.validate_common_difference(["2", "5", "8"], "-3")
    assert sign_err.is_valid is False
    assert "sign error" in sign_err.reason.lower()

    non_ap = validator.validate_common_difference(["1", "2", "4"], "1")
    assert non_ap.status == ValidationStatus.UNSUPPORTED


def test_ap_nth_term_and_sum():
    """Validate nth term and sum of first n terms, plus off-by-one detection."""
    validator = ArithmeticProgressionValidator()

    # a=2, d=3, n=10 -> a_10 = 2 + 9*3 = 29
    assert validator.validate_nth_term("2", "3", "10", "29").is_valid is True
    off_by_one = validator.validate_nth_term("2", "3", "10", "32")
    assert off_by_one.is_valid is False
    assert "(n - 1)" in off_by_one.reason

    # S_10 = (10/2)*(4 + 27) = 155
    assert validator.validate_sum("2", "3", "10", "155").is_valid is True
    assert validator.validate_sum("2", "3", "10", "150").is_valid is False

    # Intermediate AP step equivalence
    assert validator.validate_step("2 + (10 - 1)*3", "29").is_valid is True
    assert validator.validate_step("2 + (10 - 1)*3", "30").is_valid is False
