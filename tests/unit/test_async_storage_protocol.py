import pytest

from agentguard.storage import (
    AsyncQueryableStorage,
    AsyncStorageBackend,
    RetryPolicy,
    SQLiteStorageBackend,
    StorageClosedError,
    StorageError,
    StorageQueueFullError,
    WriteBehindStorage,
)


def test_synchronous_storage_is_not_asynchronous() -> None:
    with SQLiteStorageBackend() as storage:
        for protocol in (AsyncStorageBackend, AsyncQueryableStorage, WriteBehindStorage):
            assert not isinstance(storage, protocol)


def test_errors_are_storage_errors() -> None:
    assert issubclass(StorageClosedError, StorageError)
    assert issubclass(StorageQueueFullError, StorageError)


def test_delays_grow_up_to_the_limit() -> None:
    assert list(RetryPolicy().delays()) == [0.1, 0.2, 0.4, 0.8]
    assert list(RetryPolicy(4, 1, 10, 5).delays()) == [1, 5, 5]
    assert list(RetryPolicy(3, 9, 1, 5).delays()) == [5, 5]
    assert list(RetryPolicy(max_attempts=1).delays()) == []


@pytest.mark.parametrize(
    "values",
    [
        {"max_attempts": 0},
        {"max_attempts": 1.5},
        {"initial_delay": -1},
        {"initial_delay": float("nan")},
        {"max_delay": float("inf")},
        {"multiplier": 0.5},
        {"multiplier": float("inf")},
    ],
)
def test_invalid_policies_are_rejected(values) -> None:
    with pytest.raises(ValueError, match=next(iter(values))):
        RetryPolicy(**values)
