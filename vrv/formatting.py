"""Indian price formatting (lakh / crore)."""
from __future__ import annotations

import math


def inr(amount: float, digits: int = 2) -> str:
    """Format rupees as '₹18.25 lakh' or '₹1.20 crore'."""
    if amount is None or (isinstance(amount, float) and math.isnan(amount)):
        return "—"
    sign = "-" if amount < 0 else ""
    a = abs(float(amount))
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:.{digits}f} crore"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:.{digits}f} lakh"
    if a >= 1e3:
        return f"{sign}₹{a / 1e3:.0f} thousand"
    return f"{sign}₹{a:.0f}"
