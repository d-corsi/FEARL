"""ANSI colours and training-specific print helpers."""

from __future__ import annotations


# ─────────────────────────────────────────────────────────────────────────────
#  ANSI colour codes
# ─────────────────────────────────────────────────────────────────────────────

class C:
    RST      = "\033[0m"
    BOLD     = "\033[1m"
    DIM      = "\033[2m"
    RED      = "\033[31m"
    GREEN    = "\033[32m"
    YELLOW   = "\033[33m"
    MAGENTA  = "\033[35m"
    CYAN     = "\033[36m"
    BRED     = "\033[91m"
    BGREEN   = "\033[92m"
    BYELLOW  = "\033[93m"
    BMAGENTA = "\033[95m"
    BCYAN    = "\033[96m"
    BWHITE   = "\033[97m"


# ─────────────────────────────────────────────────────────────────────────────
#  Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

BOX_W = 52


def progress_bar(current: int, total: int, width: int = 20) -> str:
    filled = int(width * current / max(total, 1))
    return "█" * filled + "░" * (width - filled)


def acc_color(acc: float) -> str:
    if acc >= 0.70: return C.BGREEN
    if acc >= 0.45: return C.BYELLOW
    return C.BRED


# ─────────────────────────────────────────────────────────────────────────────
#  Print helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_header(title: str, color: str = C.BCYAN) -> None:
    bar = "═" * BOX_W
    print(f"\n{color}{C.BOLD}╔{bar}╗")
    print(f"║{title.center(BOX_W)}║")
    print(f"╚{bar}╝{C.RST}\n")


def print_eval_box(ep: int, successes: int, collisions: int, timeouts: int, total: int) -> None:
    rate = successes / max(total, 1)
    rc   = acc_color(rate)
    w    = BOX_W - 2
    print(f"\n  {C.BGREEN}╔{'═' * w}╗{C.RST}")
    print(f"  {C.BGREEN}║  {C.BOLD}{'Eval @ ep ' + str(ep):<{w - 2}}{C.RST}{C.BGREEN}║{C.RST}")
    print(f"  {C.BGREEN}╟{'─' * w}╢{C.RST}")
    for row in [
        f"  success   {rc}{C.BOLD}{successes:>3}/{total}  ({rate * 100:5.1f}%){C.RST}",
        f"  collision {C.BRED}{collisions:>3}/{total}{C.RST}",
        f"  timeout   {C.BYELLOW}{timeouts:>3}/{total}{C.RST}",
    ]:
        print(f"  {C.BGREEN}║{C.RST}{row}")
    print(f"  {C.BGREEN}╚{'═' * w}╝{C.RST}\n")
