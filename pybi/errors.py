"""The single exception type used for problems the user can fix."""


class PyBIError(ValueError):
    """A problem with a friendly message. The UI shows it instead of crashing."""
