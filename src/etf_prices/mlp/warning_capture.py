"""Thread-local capture for sklearn convergence warnings during parallel fits.

``warnings.catch_warnings`` mutates process-global warning state when
``context_aware_warnings`` is disabled. The model fits are independent threads,
so capture with a temporary process-wide router and a thread-local message sink
instead. The router and filter are installed for the duration of all active
captures and restored after the final fit exits.
"""
from contextlib import contextmanager
import threading
import warnings

from sklearn.exceptions import ConvergenceWarning


_LOCK = threading.RLock()
_LOCAL = threading.local()
_ACTIVE_CAPTURES = 0
_ORIGINAL_SHOWWARNING = None
_ORIGINAL_FILTERS = None


def _showwarning(message, category, filename, lineno, file=None, line=None):
    sink = getattr(_LOCAL, "messages", None)
    if sink is not None and issubclass(category, ConvergenceWarning):
        sink.append(f"{category.__name__}: {message}")
        return
    original = _ORIGINAL_SHOWWARNING
    if original is not None:
        original(message, category, filename, lineno, file=file, line=line)


@contextmanager
def capture_convergence_warnings():
    """Capture all convergence warnings emitted by this thread's fit only."""
    global _ACTIVE_CAPTURES, _ORIGINAL_FILTERS, _ORIGINAL_SHOWWARNING
    messages = []
    with _LOCK:
        if _ACTIVE_CAPTURES == 0:
            _ORIGINAL_SHOWWARNING = warnings.showwarning
            _ORIGINAL_FILTERS = list(warnings.filters)
            warnings.showwarning = _showwarning
            warnings.filterwarnings("always", category=ConvergenceWarning)
        _ACTIVE_CAPTURES += 1
    previous_sink = getattr(_LOCAL, "messages", None)
    _LOCAL.messages = messages
    try:
        yield messages
    finally:
        if previous_sink is None:
            try:
                del _LOCAL.messages
            except AttributeError:
                pass
        else:
            _LOCAL.messages = previous_sink
        with _LOCK:
            _ACTIVE_CAPTURES -= 1
            if _ACTIVE_CAPTURES == 0:
                warnings.showwarning = _ORIGINAL_SHOWWARNING
                warnings.filters[:] = _ORIGINAL_FILTERS
                filters_mutated = getattr(warnings, "_filters_mutated", None)
                if filters_mutated is not None:
                    filters_mutated()
                _ORIGINAL_SHOWWARNING = None
                _ORIGINAL_FILTERS = None
