"""Deterministic validator for Arithmetic Progressions (AP)."""

import sympy as sp

from backend.math_engine.parser import (
    MathParseError,
    UnsafeExpressionError,
    ValidationResult,
    ValidationStatus,
    are_equations_equivalent,
    are_expressions_equivalent,
    parse_equation,
    parse_expression,
)


class ArithmeticProgressionValidator:
    """Validates common difference, nth term, and sum of first n terms."""

    def validate_common_difference(
        self,
        sequence: list[str],
        student_d: str,
    ) -> ValidationResult:
        """Verify common difference d from a given sequence of terms."""
        if len(sequence) < 2:
            return ValidationResult(
                status=ValidationStatus.UNSUPPORTED,
                is_valid=False,
                reason="At least two terms are required to determine the common difference.",
            )

        try:
            terms = [parse_expression(t) for t in sequence]
            d_student = parse_expression(student_d)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
            )

        diffs = [sp.simplify(terms[i + 1] - terms[i]) for i in range(len(terms) - 1)]
        if not all(sp.simplify(diff - diffs[0]) == 0 for diff in diffs):
            return ValidationResult(
                status=ValidationStatus.UNSUPPORTED,
                is_valid=False,
                reason="The given sequence does not have a constant common difference (not an AP).",
            )

        true_d = diffs[0]
        if are_expressions_equivalent(d_student, true_d):
            return ValidationResult(
                status=ValidationStatus.VALID,
                is_valid=True,
                reason="Common difference is correct.",
                normalized_expr=str(true_d),
            )

        if are_expressions_equivalent(d_student, -true_d):
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason="Sign error in common difference (d = a_2 - a_1, not a_1 - a_2).",
                error_hint="Subtract the first term from the second term: d = a_2 - a_1.",
            )

        return ValidationResult(
            status=ValidationStatus.INVALID,
            is_valid=False,
            reason="Common difference does not match the sequence.",
            error_hint="Compute d = second term - first term.",
        )

    def validate_nth_term(
        self,
        a: str,
        d: str,
        n: str,
        student_value: str,
    ) -> ValidationResult:
        """Validate a_n = a + (n - 1)d symbolically or numerically."""
        try:
            a_expr = parse_expression(a)
            d_expr = parse_expression(d)
            n_expr = parse_expression(n)
            student_expr = parse_expression(student_value)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
            )

        if n_expr.is_number and (n_expr <= 0 or not n_expr.is_integer):
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason="Term position n must be a positive integer.",
            )

        true_nth = sp.simplify(a_expr + (n_expr - 1) * d_expr)
        if are_expressions_equivalent(student_expr, true_nth):
            return ValidationResult(
                status=ValidationStatus.VALID,
                is_valid=True,
                reason="nth term value is correct.",
                normalized_expr=str(true_nth),
            )

        # Common mistake: using a + n*d instead of a + (n - 1)*d
        off_by_one = sp.simplify(a_expr + n_expr * d_expr)
        if are_expressions_equivalent(student_expr, off_by_one):
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason="Used n*d instead of (n - 1)*d in the nth term formula.",
                error_hint="Remember the formula is a_n = a + (n - 1)d.",
            )

        return ValidationResult(
            status=ValidationStatus.INVALID,
            is_valid=False,
            reason="nth term calculation is incorrect.",
            error_hint="Check your substitution into a_n = a + (n - 1)d.",
        )

    def validate_sum(
        self,
        a: str,
        d: str,
        n: str,
        student_value: str,
    ) -> ValidationResult:
        """Validate S_n = (n/2) * (2a + (n - 1)d)."""
        try:
            a_expr = parse_expression(a)
            d_expr = parse_expression(d)
            n_expr = parse_expression(n)
            student_expr = parse_expression(student_value)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
            )

        if n_expr.is_number and (n_expr <= 0 or not n_expr.is_integer):
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason="Number of terms n must be a positive integer.",
            )

        true_sum = sp.simplify(sp.Rational(1, 2) * n_expr * (2 * a_expr + (n_expr - 1) * d_expr))
        if are_expressions_equivalent(student_expr, true_sum):
            return ValidationResult(
                status=ValidationStatus.VALID,
                is_valid=True,
                reason="Sum of first n terms is correct.",
                normalized_expr=str(true_sum),
            )

        return ValidationResult(
            status=ValidationStatus.INVALID,
            is_valid=False,
            reason="Sum calculation is incorrect.",
            error_hint="Check S_n = (n/2)[2a + (n - 1)d] and your arithmetic.",
        )

    def validate_step(self, prev_step: str, next_step: str) -> ValidationResult:
        """Validate an intermediate AP equation or expression transformation."""
        try:
            if "=" in prev_step and "=" in next_step:
                prev_eq = parse_equation(prev_step)
                next_eq = parse_equation(next_step)
                if are_equations_equivalent(prev_eq, next_eq):
                    return ValidationResult(
                        status=ValidationStatus.VALID,
                        is_valid=True,
                        reason="AP step equation is algebraically equivalent.",
                    )
                return ValidationResult(
                    status=ValidationStatus.INVALID,
                    is_valid=False,
                    reason="AP step equation is not equivalent to the previous step.",
                    error_hint="Recheck your arithmetic or formula simplification.",
                )

            if "=" not in prev_step and "=" not in next_step:
                prev_expr = parse_expression(prev_step)
                next_expr = parse_expression(next_step)
                if are_expressions_equivalent(prev_expr, next_expr):
                    return ValidationResult(
                        status=ValidationStatus.VALID,
                        is_valid=True,
                        reason="AP expression simplification is valid.",
                    )
                return ValidationResult(
                    status=ValidationStatus.INVALID,
                    is_valid=False,
                    reason="Simplified expression does not match the previous expression.",
                )
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
            )

        return ValidationResult(
            status=ValidationStatus.UNCERTAIN,
            is_valid=False,
            reason="Cannot compare an expression directly with an equation.",
        )
