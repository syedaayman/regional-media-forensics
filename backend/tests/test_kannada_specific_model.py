import pytest

pytestmark = pytest.mark.skip(
    reason="Manual model experiment; execute explicitly for model-heavy testing."
)
