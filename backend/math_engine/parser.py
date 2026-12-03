"""Safe mathematical expression parser and shared validation types using SymPy.

Never uses eval() or exec(). Restricts identifiers and syntax before parsing.
"""

from enum import Enum
import re
from pydantic import BaseModel
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


class ValidationStatus(str, Enum):
    """Outcome of deterministic mathematical validation."""

    VALID = "valid"
    INVALID = "invalid"
    UNCERTAIN = "uncertain"
    UNSUPPORTED = "unsupported"


class ValidationResult(BaseModel):
    """Structured result returned by all math_engine validators."""

    status: ValidationStatus
    is_valid: bool
    reason: str
    error_hint: str | None = None
    normalized_expr: str | None = None


class MathParseError(ValueError):
    """Raised when an expression is malformed or mathematically undefined."""


class UnsafeExpressionError(ValueError):
    """Raised when an expression contains disallowed tokens or syntax."""


_FORBIDDEN_SUBSTRINGS = (
    "__",
    "import",
    "eval",
    "exec",
    "lambda",
    "open",
    "os.",
    "sys.",
    ";",
    "'",
    '"',
    "`",
    "{",
    "}",
    "[",
    "]",
    "~",
    "\\",
)

_ALLOWED_FUNCTIONS = {"sqrt"}
_ALLOWED_VARIABLES = {
    "x",
    "y",
    "z",
    "a",
    "b",
    "c",
    "d",
    "n",
    "k",
    "l",
    "D",
    "S",
    "a_n",
    "S_n",
    "t_n",
}

_LOCAL_DICT: dict[str, object] = {
    "sqrt": sp.sqrt,
    **{name: sp.Symbol(name, real=True) for name in _ALLOWED_VARIABLES},
}

_GLOBAL_DICT: dict[str, object] = {
    "__builtins__": {},
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Symbol": sp.Symbol,
}

_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _normalize_text(raw: str) -> str:
    """Normalize common Unicode math symbols into ASCII equivalents."""
    text = raw.strip()
    replacements = {
        "−": "-",
        "–": "-",
        "×": "*",
        "·": "*",
        "÷": "/",
        "²": "**2",
        "³": "**3",
        "√": "sqrt",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def _validate_safety(text: str) -> None:
    """Reject empty, oversized, or potentially unsafe expressions."""
    if not text:
        raise MathParseError("Expression cannot be empty.")
    if len(text) > 500:
        raise UnsafeExpressionError("Expression exceeds maximum allowed length.")

    lowered = text.lower()
    for token in _FORBIDDEN_SUBSTRINGS:
        if token in lowered:
            raise UnsafeExpressionError(f"Disallowed token '{token}' in expression.")

    # Check all identifiers against the strict allowlist
    for ident in _IDENT_RE.findall(text):
        if ident not in _ALLOWED_FUNCTIONS and ident not in _ALLOWED_VARIABLES:
            raise UnsafeExpressionError(f"Unsupported identifier '{ident}' in expression.")


def _has_undefined_value(expr: sp.Basic) -> bool:
    """Return True if expression contains division by zero, infinity, or NaN."""
    if expr in (sp.zoo, sp.nan, sp.oo, -sp.oo):
        return True
    if expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
        return True
    return False


def parse_expression(raw_expr: str) -> sp.Expr:
    """Safely parse a mathematical expression into a SymPy Expr.

    Raises UnsafeExpressionError for disallowed syntax/identifiers and
    MathParseError for malformed expressions or division by zero.
    """
    text = _normalize_text(raw_expr)
    _validate_safety(text)

    if "=" in text:
        raise MathParseError("Expected an expression, not an equation containing '='.")

    try:
        expr = parse_expr(
            text,
            local_dict=_LOCAL_DICT,
            global_dict=_GLOBAL_DICT,
            transformations=_TRANSFORMATIONS,
            evaluate=True,
        )
    except ZeroDivisionError as exc:
        raise MathParseError("Division by zero is undefined.") from exc
    except Exception as exc:
        raise MathParseError(f"Could not parse expression: {raw_expr}") from exc

    if not isinstance(expr, sp.Expr):
        raise MathParseError(f"Parsed result is not a valid mathematical expression: {raw_expr}")

    if _has_undefined_value(expr):
        raise MathParseError("Expression evaluates to an undefined value (e.g., division by zero).")

    return expr


def parse_equation(raw_eq: str) -> tuple[sp.Expr, sp.Expr]:
    """Safely parse an equation 'LHS = RHS' into a (lhs, rhs) SymPy tuple."""
    text = _normalize_text(raw_eq)
    _validate_safety(text)

    parts = text.split("=")
    if len(parts) != 2:
        raise MathParseError(f"Expected a single '=' in equation: {raw_eq}")

    lhs = parse_expression(parts[0])
    rhs = parse_expression(parts[1])
    return lhs, rhs


def are_expressions_equivalent(expr1: sp.Expr, expr2: sp.Expr) -> bool:
    """Return True if two SymPy expressions are symbolically equivalent."""
    return sp.simplify(expr1 - expr2) == 0


def are_equations_equivalent(
    eq1: tuple[sp.Expr, sp.Expr],
    eq2: tuple[sp.Expr, sp.Expr],
) -> bool:
    """Return True if two equations have the exact same solution set (non-zero scalar or set equality)."""
    diff1 = sp.expand(eq1[0] - eq1[1])
    diff2 = sp.expand(eq2[0] - eq2[1])

    if diff1 == 0 and diff2 == 0:
        return True
    if diff1 == 0 or diff2 == 0:
        return False

    # Check if diff1 is a non-zero constant multiple of diff2
    ratio = sp.simplify(diff1 / diff2)
    if ratio.is_number and ratio != 0 and not _has_undefined_value(ratio):
        return True

    # Fallback for univariate equations (e.g. factored vs expanded, isolated root)
    free_vars = sorted(diff1.free_symbols | diff2.free_symbols, key=lambda s: s.name)
    if len(free_vars) == 1:
        var = free_vars[0]
        try:
            sol1 = sp.solveset(sp.Eq(diff1, 0), var, domain=sp.S.Complexes)
            sol2 = sp.solveset(sp.Eq(diff2, 0), var, domain=sp.S.Complexes)
            return sol1 == sol2
        except Exception:
            return False

    return False
