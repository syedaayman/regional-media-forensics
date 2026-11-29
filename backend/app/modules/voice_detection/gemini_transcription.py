import os
from pathlib import Path

MODEL_NAME = "gemini-3.5-transcribe"
_client = None


class GeminiConfigurationError(RuntimeError):
    pass


def get_gemini_client():
    global _client
    if _client is not None:
        return _client

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise GeminiConfigurationError(
            "Gemini transcription is not configured."
        )

    try:
        from google import genai
        _client = genai.Client(api_key=api_key)
        return _client
    except ImportError as error:
        raise GeminiConfigurationError(
            "Gemini dependencies are not installed."
        ) from error


def transcribe_audio(audio_path):
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError("Audio file not found.")

    audio_bytes = path.read_bytes()
    if not audio_bytes:
        raise ValueError("Audio file is empty.")

    try:
        from google.genai import types
    except ImportError as error:
        raise GeminiConfigurationError(
            "Gemini dependencies are not installed."
        ) from error

    mime_type = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".m4a": "audio/mp4",
        ".webm": "audio/webm",
    }.get(path.suffix.lower(), "application/octet-stream")

    client = get_gemini_client()
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Part.from_bytes(
                    data=audio_bytes,
                    mime_type=mime_type,
                )
            ],
            config=types.GenerateContentConfig(
                audio_transcription_config=types.AudioTranscriptionConfig(
                    mode="VERBATIM"
                )
            ),
        )
    except Exception as error:
        status_code = getattr(error, "status_code", None)
        if status_code == 429:
            raise RuntimeError(
                "Gemini transcription is temporarily rate limited."
            ) from error
        raise RuntimeError(
            "Gemini transcription request failed."
        ) from error

    transcript = getattr(response, "text", None)
    if not transcript:
        raise RuntimeError("Gemini returned an empty transcription.")
    return transcript


if __name__ == "__main__":
    print("Gemini transcription module is ready.")