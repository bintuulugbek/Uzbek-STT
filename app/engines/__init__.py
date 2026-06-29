"""The engine seam: the ``Engine`` abstraction and its concrete impls.

ML libraries (``torch`` / ``transformers``) are imported ONLY inside concrete
engine modules in this package — never above it. See ``base.py`` for the rule.
"""
