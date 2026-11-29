import pytest

pytestmark = pytest.mark.skip(
    reason="Manual transcription script; use real FastAPI integration tests separately."
)
