import pytest

from app.modules.voice_detection import gemini_transcription


def test_missing_gemini_key(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(gemini_transcription, "_client", None)
    monkeypatch.setattr(gemini_transcription.os, "getenv", lambda _name: None)

    with pytest.raises(
        gemini_transcription.GeminiConfigurationError,
        match="not configured",
    ):
        gemini_transcription.get_gemini_client()


def test_empty_gemini_audio(tmp_path) -> None:
    audio_path = tmp_path / "empty.wav"
    audio_path.write_bytes(b"")

    with pytest.raises(ValueError, match="empty"):
        gemini_transcription.transcribe_audio(audio_path)


def test_missing_gemini_file() -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        gemini_transcription.transcribe_audio("missing.wav")


def test_mocked_gemini_success(monkeypatch, tmp_path) -> None:
    from google.genai import types

    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(
        b"RIFF" + b"\x00" * 8 + b"WAVE" + b"\x00" * 20
    )

    monkeypatch.setattr(
        types.Part,
        "from_bytes",
        staticmethod(lambda data, mime_type: object()),
    )

    class Models:
        def generate_content(self, **kwargs):
            class Response:
                text = "ಮೋಕ್ಡ್ ಕನ್ನಡ ಪಠ್ಯ"
            return Response()

    class Client:
        models = Models()

    monkeypatch.setattr(
        gemini_transcription,
        "get_gemini_client",
        lambda: Client(),
    )

    assert gemini_transcription.transcribe_audio(audio_path) == "ಮೋಕ್ಡ್ ಕನ್ನಡ ಪಠ್ಯ"