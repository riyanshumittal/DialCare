"""Domain errors mapped to HTTP responses in app.main."""


class CallNotFoundError(LookupError):
    """No active call exists for the supplied id."""


class CallStateError(RuntimeError):
    """The requested action is not valid for the call's current state."""


class InvalidKeyError(ValueError):
    """A key outside the dial pad set was sent."""
