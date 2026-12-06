"""Disk caching for expensive API calls. Adapted from jataware_dkps."""

import asyncio
import hashlib
import inspect
import os
import pickle
from functools import wraps


def disk_cache(cache_dir=".cache", verbose=False, ignore_fields=None):
    """
    Decorator that caches function results to disk via pickle.
    Works with both synchronous and asynchronous functions.

    Args:
        cache_dir: Directory to store cache files.
        verbose: Whether to print cache hit/miss messages.
        ignore_fields: Parameter names to exclude from the cache key
            (e.g., client objects that aren't serializable).
    """
    os.makedirs(cache_dir, exist_ok=True)

    def decorator(func):
        def _get_cache_info(args, kwargs):
            sig = inspect.signature(func)
            params = {}
            for param_name, param in sig.parameters.items():
                if param.default is not param.empty:
                    params[param_name] = param.default
            positional_params = list(sig.parameters.keys())
            for i, arg in enumerate(args):
                if i < len(positional_params):
                    params[positional_params[i]] = arg
            params.update(kwargs)
            if ignore_fields:
                for field in ignore_fields:
                    params.pop(field, None)
            cache_str = "-> ".join([func.__name__, str(sorted(params.items()))])
            cache_key = hashlib.md5(cache_str.encode()).hexdigest()
            cache_path = os.path.join(cache_dir, f"{cache_key}.pkl")
            return cache_str, cache_path

        def _try_load(cache_path):
            if os.path.exists(cache_path):
                try:
                    with open(cache_path, "rb") as f:
                        return pickle.load(f), True
                except Exception as e:
                    if verbose:
                        print(f"disk_cache: error loading {cache_path}: {e}")
            return None, False

        def _save(result, cache_path):
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump(result, f)
            except Exception as e:
                if verbose:
                    print(f"disk_cache: error saving {cache_path}: {e}")

        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            _, cache_path = _get_cache_info(args, kwargs)
            result, hit = _try_load(cache_path)
            if hit:
                return result
            result = await func(*args, **kwargs)
            _save(result, cache_path)
            return result

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            _, cache_path = _get_cache_info(args, kwargs)
            result, hit = _try_load(cache_path)
            if hit:
                return result
            result = func(*args, **kwargs)
            _save(result, cache_path)
            return result

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator
