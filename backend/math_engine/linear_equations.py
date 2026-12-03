"""Deterministic validator for Pair of Linear Equations in Two Variables."""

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


def _is_implied_by_system(
    system_eqs: list[tuple[sp.Expr, sp.Expr]],
    candidate_eq: tuple[sp.Expr, sp.Expr],
) -> bool:
    """Return True if candidate_eq is a valid non-trivial consequence of system_eqs."""
    e1 = sp.expand(system_eqs[0][0] - system_eqs[0][1])
    e2 = sp.expand(system_eqs[1][0] - system_eqs[1][1])
    e_cand = sp.expand(candidate_eq[0] - candidate_eq[1])

    if e_cand == 0:
        return False

    # Check if candidate is a linear combination c1*e1 + c2*e2 = e_cand
    c1, c2 = sp.symbols("_c1 _c2")
    variables = sorted((e1.free_symbols | e2.free_symbols | e_cand.free_symbols), key=lambda s: s.name)
    if not variables:
        return False

    poly_diff = sp.Poly(c1 * e1 + c2 * e2 - e_cand, *variables)
    coeff_eqs = [sp.Eq(coeff, 0) for coeff in poly_diff.coeffs()]
    sol = sp.solve(coeff_eqs, [c1, c2], dict=True)
    if sol:
        return True

    # Fallback: check if unique solution of the system satisfies candidate_eq
    sys_sol = sp.solve([sp.Eq(e1, 0), sp.Eq(e2, 0)], variables, dict=True)
    if len(sys_sol) == 1:
        substituted = sp.simplify(e_cand.subs(sys_sol[0]))
        return substituted == 0

    return False


class LinearEquationsValidator:
    """Validates substitution, elimination, and general linear equation steps."""

    def validate_step(
        self,
        prev_step: str,
        next_step: str,
        context_equations: list[str] | None = None,
    ) -> ValidationResult:
        """Validate whether next_step is a valid transition from prev_step or system context."""
        try:
            next_eq = parse_equation(next_step)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
                error_hint="Check that your step is a valid mathematical equation.",
            )

        if context_equations and len(context_equations) == 2:
            try:
                sys_eqs = [parse_equation(eq) for eq in context_equations]
            except (MathParseError, UnsafeExpressionError) as exc:
                return ValidationResult(
                    status=ValidationStatus.INVALID,
                    is_valid=False,
                    reason=str(exc),
                )

            if _is_implied_by_system(sys_eqs, next_eq):
                return ValidationResult(
                    status=ValidationStatus.VALID,
                    is_valid=True,
                    reason="Step is a valid substitution or elimination step from the given system.",
                    normalized_expr=f"{sp.simplify(next_eq[0])} = {sp.simplify(next_eq[1])}",
                )

        try:
            prev_eq = parse_equation(prev_step)
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
                error_hint="Check that both steps are valid mathematical equations.",
            )

        if are_equations_equivalent(prev_eq, next_eq):
            return ValidationResult(
                status=ValidationStatus.VALID,
                is_valid=True,
                reason="Step is algebraically equivalent to the previous equation.",
                normalized_expr=f"{sp.simplify(next_eq[0])} = {sp.simplify(next_eq[1])}",
            )

        # Check for common sign error (e.g., forgetting to flip sign when transposing)
        diff_prev = sp.expand(prev_eq[0] - prev_eq[1])
        diff_next = sp.expand(next_eq[0] - next_eq[1])
        if sp.simplify(diff_prev + diff_next) != 0:
            # Heuristic: check if moving a term kept the same sign
            if sp.simplify((prev_eq[0] + prev_eq[1]) - (next_eq[0] - next_eq[1])) == 0:
                return ValidationResult(
                    status=ValidationStatus.INVALID,
                    is_valid=False,
                    reason="Sign error detected when transposing a term across '='.",
                    error_hint="Remember to change the sign of a term when moving it to the other side.",
                )

        return ValidationResult(
            status=ValidationStatus.INVALID,
            is_valid=False,
            reason="The new equation is not mathematically equivalent to the previous step or system.",
            error_hint="Recheck your arithmetic, signs, and substitution/elimination.",
        )

    def validate_final_answer(
        self,
        equations: list[str],
        student_answer: dict[str, str],
    ) -> ValidationResult:
        """Independently solve the system and verify the student's solution values."""
        if len(equations) != 2:
            return ValidationResult(
                status=ValidationStatus.UNSUPPORTED,
                is_valid=False,
                reason="Exactly two linear equations are required.",
            )

        try:
            eq1 = parse_equation(equations[0])
            eq2 = parse_equation(equations[1])
            parsed_ans = {
                sp.Symbol(k, real=True): parse_expression(v)
                for k, v in student_answer.items()
            }
        except (MathParseError, UnsafeExpressionError) as exc:
            return ValidationResult(
                status=ValidationStatus.INVALID,
                is_valid=False,
                reason=str(exc),
            )

        variables = sorted(
            (eq1[0] - eq1[1]).free_symbols | (eq2[0] - eq2[1]).free_symbols,
            key=lambda s: s.name,
        )
        if len(variables) != 2:
            return ValidationResult(
                status=ValidationStatus.UNCERTAIN,
                is_valid=False,
                reason="Could not identify two distinct variables in the system.",
            )

        true_sol = sp.solve([sp.Eq(eq1[0], eq1[1]), sp.Eq(eq2[0], eq2[1])], variables, dict=True)
        if not true_sol:
            return ValidationResult(
                status=ValidationStatus.UNSUPPORTED,
                is_valid=False,
                reason="The system has no unique solution (parallel or inconsistent lines).",
            )
        if len(true_sol) > 1 or any(len(s) < 2 for s in true_sol):
            return ValidationResult(
                status=ValidationStatus.UNCERTAIN,
                is_valid=False,
                reason="The system has infinitely many solutions; cannot verify a single point.",
            )

        for eq in (eq1, eq2):
            lhs_val = sp.simplify(eq[0].subs(parsed_ans))
            rhs_val = sp.simplify(eq[1].subs(parsed_ans))
            if sp.simplify(lhs_val - rhs_val) != 0:
                return ValidationResult(
                    status=ValidationStatus.INVALID,
                    is_valid=False,
                    reason="Submitted values do not satisfy both original equations.",
                    error_hint="Substitute your values back into both equations to check.",
                )

        return ValidationResult(
            status=ValidationStatus.VALID,
            is_valid=True,
            reason="Final answer satisfies both original linear equations.",
        )
