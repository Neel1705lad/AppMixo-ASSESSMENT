"""Helpers for printing the start and result of each unit test function."""

from functools import wraps


def print_test_status(test_function):
    @wraps(test_function)
    def wrapped(*args, **kwargs):
        test_name = test_function.__name__
        print(f"\n[START] {test_name}", flush=True)
        try:
            result = test_function(*args, **kwargs)
        except Exception as error:
            print(f"[FAILED] {test_name}: {type(error).__name__}", flush=True)
            raise

        print(f"[SUCCESS] {test_name}", flush=True)
        return result

    return wrapped
