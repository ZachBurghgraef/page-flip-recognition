"""Ending an MLflow run the way its work ended."""

import contextlib
from collections.abc import Iterator

from mlflow import MlflowClient


@contextlib.contextmanager
def terminating(
    client: MlflowClient,
    run_id: str,
    *,
    finished_on: tuple[type[BaseException], ...] = (),
) -> Iterator[None]:
    """Mark run `run_id` finished when the block ends, or failed if it raises.

    An exception of a type in `finished_on` is not a failure: the run is
    marked finished and the exception goes on. Every exception is re-raised.
    """
    try:
        yield
    except finished_on:
        client.set_terminated(run_id)
        raise
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    client.set_terminated(run_id)
