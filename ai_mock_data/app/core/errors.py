"""Domain error types. A failure is never reported as an empty result."""
from __future__ import annotations


class AppError(Exception):
    """Base class for application errors."""


class VectorStoreError(AppError):
    """The vector database could not be reached or answered with an error.

    Distinct from an empty result: callers must treat this as `failed`, not `nothing found`.
    """


class CatalogError(AppError):
    """The SQLite document catalog failed."""


class DocumentValidationError(AppError):
    """A source document has missing or invalid front matter."""


class InvalidFilterError(AppError, ValueError):
    """A caller-supplied search filter is malformed."""
