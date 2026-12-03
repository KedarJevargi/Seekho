"""Deterministic validator for Quadratic Equations."""

import re
import sympy as sp

from backend.math_engine.parser import (
    MathParseError,
    UnsafeExpressionError,
    ValidationResult,
    ValidationStatus,
    are_equations_equivalent,
    parse_equation,
    parse_expression,
)


def _extract_quadratic_coefficients(
    eq: tuple[sp.Expr, sp.Expr],
) -> tuple[sp.Symbol, sp.Expr, sp.Expr, sp.Expr] | None:
    """Return (var, a, b, c) if eq is a univariate quadratic equation, else None."""
    expr = sp.expand(eq[0] - eq[1])
    free_vars = sorted(expr.free_symbols, key=lambda s: s.name)
    if len(free_vars) != 1:
        return None
    var = free_vars[0]
    try:
        poly = sp.Poly(expr, var)
    except sp.PolynomialError:
        return None
    if poly.degree() != 2:
        return None
    a, b, c = poly.all_coeffs()
    return var, a, b, c


def _split_multi_roots(raw: str) -> list[str]:
    """Split student root responses such as 'x = 2, x = 3' or 'x = 2 or x = 3'."""
    parts = re.split(r",|\bor\b", raw, flags=re.IGNORECASE)
    return [p.strip() for p in parts if p.strip()]


class QuadraticValidator:
    """Validates factorization, quadratic formula, discriminant, and nature of roots."""

    def validate_step(
        self,
        prev_step: str,
        next_step: str,
        original_equation: str | None = None,
    ) -> ValidationResult:
        """Validate a step in solving a quadratic equation."""
        # Handle discriminant step like "D = 1" or "b^2 - 4ac = 1"
        if next_step.strip().startswith("D") and "=" in next_step and original_equation:
            return self.validate_discriminant(original_equation, next_step)

        # Handle multi-root step like "x = 2, x = 3"
        if ("," in next_step or " or " in next_step.lower()) and "=" in next_step:
            target_eq = original_equation or prev_step
            roots = _split_multi_roots(next_step)
            return self.validate_final_answer(target_eq, roots)

        try:
            prev_eq = parse_equation(prev_step)
            next_eq = parse_equation(next_step)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
                error_hint="Check that both steps are valid equations.",
            )

        if are_equations_equivalent(prev_eq, next_eq):
            return ValidationResult(
                status=ValidationStatus.VALID,
                is_valid=True,
                reason="Step is algebraically equivalent to the previous quadratic equation.",
                normalized_expr=f"{sp.simplify(next_eq[0])} = {sp.simplify(next_eq[1])}",
            )

        # Check if next_eq is a single valid root (e.g., x = 2) of prev_eq
        next_diff = sp.expand(next_eq[0] - next_eq[1])
        prev_diff = sp.expand(prev_eq[0] - prev_eq[1])
        free_vars = sorted(prev_diff.free_symbols, key=lambda s: s.name)
        if len(free_vars) == 1:
            var = free_vars[0]
            next_roots = sp.solve(sp.Eq(next_diff, 0), var)
            prev_roots = sp.solve(sp.Eq(prev_diff, 0), var)
            if len(next_roots) == 1 and next_roots[0] in prev_roots:
                return ValidationResult(
                    status=ValidationStatus.VALID,
                    is_valid=True,
                    reason="Identified a valid root of the quadratic equation.",
                )

        return ValidationResult(
            status=ValidationStatus.INVALID,
            is_valid=False,
            reason="The step is not equivalent to the previous quadratic equation.",
            error_hint="Check your signs, factorization, or quadratic formula substitution.",
        )

    def validate_discriminant(self, equation: str, student_step: str) -> ValidationResult:
        """Verify discriminant calculation D = b^2 - 4ac."""
        try:
            eq = parse_equation(equation)
            d_lhs, d_rhs = parse_equation(student_step)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
            )

        coeffs = _extract_quadratic_coefficients(eq)
        if coeffs is None:
            return ValidationResult(
                status=ValidationStatus.UNSUPPORTED,
                is_valid=False,
                reason="Original equation is not a standard univariate quadratic equation.",
            )

        _, a, b, c = coeffs
        true_d = sp.simplify(b**2 - 4 * a * c)
        student_d = sp.simplify(d_rhs if str(d_lhs) == "D" else d_lhs)

        if sp.simplify(student_d - true_d) == 0:
            return ValidationResult(
                status=ValidationStatus.VALID,
                is_valid=True,
                reason="Discriminant calculation is correct.",
                normalized_expr=f"D = {true_d}",
            )

        return ValidationResult(
            status=ValidationStatus.INVALID,
            is_valid=False,
            reason="Discriminant value is incorrect.",
            error_hint="Use D = b^2 - 4ac carefully, paying attention to signs.",
        )

    def validate_nature_of_roots(self, equation: str, student_nature: str) -> ValidationResult:
        """Validate student's classification of the nature of roots."""
        try:
            eq = parse_equation(equation)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
            )

        coeffs = _extract_quadratic_coefficients(eq)
        if coeffs is None:
            return ValidationResult(
                status=ValidationStatus.UNSUPPORTED,
                is_valid=False,
                reason="Original equation is not a standard univariate quadratic equation.",
            )

        _, a, b, c = coeffs
        true_d = sp.simplify(b**2 - 4 * a * c)
        if not true_d.is_real:
            return ValidationResult(
                status=ValidationStatus.UNCERTAIN,
                is_valid=False,
                reason="Cannot determine real nature of roots for non-real coefficients.",
            )

        text = student_nature.lower()
        if "distinct" in text or "two real" in text or "unequal" in text:
            claimed = "distinct"
        elif "equal" in text or "coincident" in text:
            claimed = "equal"
        elif "no real" in text or "imaginary" in text or "complex" in text:
            claimed = "no_real"
        else:
            return ValidationResult(
                status=ValidationStatus.UNCERTAIN,
                is_valid=False,
                reason="Could not interpret the stated nature of roots.",
            )

        if true_d > 0:
            actual = "distinct"
        elif true_d == 0:
            actual = "equal"
        else:
            actual = "no_real"

        if claimed == actual:
            return ValidationResult(
                status=ValidationStatus.VALID,
                is_valid=True,
                reason="Nature of roots matches the discriminant.",
            )

        return ValidationResult(
            status=ValidationStatus.INVALID,
            is_valid=False,
            reason="Nature of roots does not match the discriminant sign.",
            error_hint="Check whether D > 0 (two distinct real), D = 0 (two equal real), or D < 0 (no real roots).",
        )

    def validate_final_answer(
        self,
        equation: str,
        student_roots: list[str],
    ) -> ValidationResult:
        """Independently solve the quadratic equation and verify exact root set."""
        try:
            eq = parse_equation(equation)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
            )

        coeffs = _extract_quadratic_coefficients(eq)
        if coeffs is None:
            return ValidationResult(
                status=ValidationStatus.UNSUPPORTED,
                is_valid=False,
                reason="Original equation is not a standard univariate quadratic equation.",
            )

        var, _, _, _ = coeffs
        true_roots = set(sp.solve(sp.Eq(eq[0], eq[1]), var))

        parsed_student_roots: set[sp.Expr] = set()
        for raw_root in student_roots:
            try:
                if "=" in raw_root:
                    lhs, rhs = parse_equation(raw_root)
                    val = rhs if lhs == var else lhs
                else:
                    val = parse_expression(raw_root)
                parsed_student_roots.add(sp.simplify(val))
            except (MathParseError, UnsafeExpressionError) as exc:
                return ValidationResult(
                    status=ValidationStatus.INVALID,
                    is_valid=False,
                    reason=str(exc),
                )

        # Compare symbolically
        if len(parsed_student_roots) != len(true_roots):
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason="Number of distinct roots does not match the equation's solution set.",
                error_hint="Check whether the equation has one repeated root or two distinct roots.",
            )

        for s_root in parsed_student_roots:
            if not any(sp.simplify(s_root - t_root) == 0 for t_root in true_roots):
                return ValidationResult(
                    status=ValidationStatus.INVALID,
                    is_valid=False,
                    reason=f"Root '{s_root}' does not satisfy the original quadratic equation.",
                    error_hint="Substitute your root back into the original equation to verify.",
                )

        return ValidationResult(
            status=ValidationStatus.VALID,
            is_valid=True,
            reason="All roots match the exact solution of the quadratic equation.",
        )
