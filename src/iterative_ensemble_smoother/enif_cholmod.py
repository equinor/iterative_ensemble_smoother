"""Use the private wheel extension or the sparse extra on source installs."""

try:
    from ._cholmod import cholesky
except ModuleNotFoundError:
    from sksparse.cholmod import cholesky

__all__ = ["cholesky"]
