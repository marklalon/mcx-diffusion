"""The error type for unusable user input, as opposed to an internal failure."""


class InputError(ValueError):
    """An input file or value that cannot be used (malformed or unsupported).

    Its message is written for the user and can be shown as it is. It is a ``ValueError``, so existing handlers of that type still catch it.
    """
