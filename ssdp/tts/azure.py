"""
Azure Speech TTS provider for Egyptian Arabic.

Why Azure: it has *real* Egyptian Arabic voices (ar-EG-SalmaNeural and
ar-EG-ShakirNeural) — not most providers. These voices were trained on
Egyptian speakers, so they pronounce ج as g, ق as ʔ, etc. natively.

We use the REST API (not the Speech SDK) because:
1. The SDK is heavy and platform-specific.
2. REST is trivial to retry / cache.
3. SSML support is the same.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ssdp.tts.base import SynthesisRequest, SynthesisResult

log = logging.getLogger(__name__)


class AzureTTSError(RuntimeError):
    pass


# Output format: 16kHz mono PCM WAV, which is what STT training wants.
# See: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/rest-text-to-speech
OUTPUT_FORMAT = "riff-16khz-16bit-mono-pcm"


class AzureTTS:
    """Azure Cognitive Services TTS — REST API client."""

    name = "azure"

    def __init__(
        self,
        *,
        region: str | None = None,
        api_key: str | None = None,
        min_interval_s: float = 0.3,
    ):
        self.region = region or os.environ.get("AZURE_SPEECH_REGION", "westeurope")
        self.api_key = api_key or os.environ.get("AZURE_SPEECH_KEY")
        if not self.api_key:
            raise RuntimeError(
                "Azure Speech key not found. Set AZURE_SPEECH_KEY env var. "
                "Create a free Speech resource at https://portal.azure.com (Free F0 tier)."
            )
        self._client = httpx.Client(
            base_url=f"https://{self.region}.tts.speech.microsoft.com",
            timeout=httpx.Timeout(60.0, connect=10.0),
        )
        self._min_interval_s = min_interval_s
        self._last_request_at: float = 0.0

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "AzureTTS":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self._min_interval_s:
            time.sleep(self._min_interval_s - elapsed)
        self._last_request_at = time.monotonic()

    def _build_ssml(self, req: SynthesisRequest) -> str:
        """Build SSML with prosody adjustments.

        Egyptian Arabic note: Azure's ar-EG voices respect xml:lang="ar-EG"
        and produce native Egyptian phonology. Setting xml:lang="ar-SA" by
        mistake would force MSA pronunciation.
        """
        rate_pct = int(round((req.rate - 1.0) * 100))
        rate_str = f"{rate_pct:+d}%" if rate_pct != 0 else "0%"
        pitch_str = f"{req.pitch_st:+.1f}st" if req.pitch_st != 0 else "0st"
        text = xml_escape(req.text)
        return (
            '<speak version="1.0" xml:lang="ar-EG" '
            'xmlns="http://www.w3.org/2001/10/synthesis">'
            f'<voice xml:lang="ar-EG" name="{req.voice_id}">'
            f'<prosody rate="{rate_str}" pitch="{pitch_str}">{text}</prosody>'
            "</voice></speak>"
        )

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, AzureTTSError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        reraise=True,
    )
    def synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if req.output_path is None:
            raise ValueError("output_path is required")
        self._throttle()
        ssml = self._build_ssml(req)
        headers = {
            "Ocp-Apim-Subscription-Key": self.api_key,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": OUTPUT_FORMAT,
            "User-Agent": "ssdp/0.1",
        }
        resp = self._client.post(
            "/cognitiveservices/v1",
            headers=headers,
            content=ssml.encode("utf-8"),
        )
        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After", "5")
            try:
                time.sleep(min(float(retry_after), 30.0))
            except ValueError:
                time.sleep(5.0)
            raise AzureTTSError(f"Azure rate limited; retrying after {retry_after}s")
        if resp.status_code != 200:
            raise AzureTTSError(
                f"Azure TTS {resp.status_code}: {resp.text[:300]}"
            )

        req.output_path.parent.mkdir(parents=True, exist_ok=True)
        data = resp.content
        req.output_path.write_bytes(data)
        return SynthesisResult(
            output_path=req.output_path,
            voice_id=req.voice_id,
            bytes_written=len(data),
        )
