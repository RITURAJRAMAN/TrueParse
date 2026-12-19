class TrueParseError(Exception):
    """Base class for failures that can safely be presented without a traceback."""


class InputError(TrueParseError):
    """Invalid input, unsupported encryption, or exceeded input budget."""


class InvalidDocumentError(InputError):
    """The source cannot be read as a PDF."""


class EncryptedDocumentError(InputError):
    """The PDF requires a password or uses unsupported encryption."""


class InvalidPageSelectionError(InputError):
    """The requested pages are invalid for the document."""


class ResourceLimitError(InputError):
    """The source exceeds a configured extraction budget."""


class StorageLimitError(ResourceLimitError):
    """Job artifacts exceed the configured storage budget."""


class ResultExpiredError(TrueParseError):
    """The job record survived expiration of its artifacts."""


class ExportError(TrueParseError, OSError):
    """An output could not be written."""


class QueueFullError(TrueParseError):
    """Submission would exceed the configured outstanding-job limit."""


class IdempotencyConflictError(TrueParseError):
    """An existing submission key was reused with different input."""


class BackendUnavailableError(TrueParseError):
    """Requested adapter or verified local model assets are unavailable."""


class BackendPolicyError(TrueParseError):
    """Request exceeds the explicitly selected or operator-configured model policy."""


class PartialResultError(TrueParseError):
    def __init__(self, result):
        super().__init__("Extraction is partial; inspect exception.result for preserved content.")
        self.result = result

    def __reduce__(self):
        return type(self), (self.result,)
