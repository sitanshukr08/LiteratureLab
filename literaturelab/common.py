"""Shared dependency-free primitives and policy constants."""
import re
import unicodedata

INDEX_POLICY_VERSION = 'v2-appendix-evidence'


class InputError(ValueError):
    pass


def normalize(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', text)).strip()
