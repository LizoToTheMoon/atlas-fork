"""Seeds: every world comes from one 64-bit number, so there are 2^64 (about 18 quintillion) different worlds.

A seed can be typed as a number (0 .. 18446744073709551615) or as any text ("ayaan", "castle", a whole sentence):
text is turned into a number with SHA-256, so the same words always give the same world, on any computer.
"""
import hashlib
import secrets

SEED_BITS = 64
SEED_MAX = (1 << SEED_BITS) - 1


def seed_from_text(text) -> int:
    """The 64-bit seed for a number or any text (whitespace at the ends ignored)."""
    if isinstance(text, int):
        return text & SEED_MAX
    text = str(text).strip()
    if text.isdigit():
        return int(text) & SEED_MAX   # (bigger numbers wrap round)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")


def random_seed() -> int:
    return secrets.randbits(SEED_BITS)
