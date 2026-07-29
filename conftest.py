"""Put the repository root on ``sys.path`` for the test run.

``tests/`` has no ``__init__.py``, so pytest would otherwise add ``tests/``
itself rather than the root, and ``from gui.utils import ...`` would fail. The
presence of this file at the root is what makes the root the inserted path.
"""
