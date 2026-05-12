"""
Streamlit review UI for SSDP.

Run with:
    streamlit run ssdp/review/app.py -- --config configs/default.yaml

Goals:
- Surface samples the agent judge flagged as `borderline` first (human attention
  goes where confidence is lowest).
- Show the original Egyptian text alongside Whisper's ASR drift — reviewer can
  see *why* WER is high (often: ASR MSA-ified the dialect — actually a good
  signal we preserved Egyptian phonology).
- Capture human verdicts to data/reviewed/human_labels.jsonl. Idempotent.
- The final exported dataset = (judge=accept OR human=accept) AND (human != reject).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

# Allow running with `streamlit run ssdp/review/app.py` from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ssdp.config import load_config
from ssdp.jobs.qa_runner import _read_quality_manifest
from ssdp.jobs.tts_runner import _read_audio_manifest


# ---------------------------------------------------------------- helpers


def _config_path_from_args() -> str | None:
    """Streamlit eats sys.argv; allow `-- --config foo.yaml`."""
    if "--config" in sys.argv:
        i = sys.argv.index("--config")
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


@st.cache_data(show_spinner=False)
def _load_data(_cfg_path: str | None) -> dict:
    cfg = load_config(_cfg_path)
    data_dir = cfg.data_dir
    audio_jobs = _read_audio_manifest(data_dir / "audio" / "manifest.jsonl")
    quality_records = _read_quality_manifest(data_dir / "quality" / "manifest.jsonl")
    audio_by_id = {j.id: j for j in audio_jobs}
    return {
        "cfg": cfg,
        "data_dir": data_dir,
        "audio_by_id": audio_by_id,
        "quality": quality_records,
    }


def _load_human_labels(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    labels: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            labels[row["audio_job_id"]] = row
    return labels


def _save_human_label(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _verdict_badge(verdict: str) -> str:
    color = {"accept": "#16a34a", "reject": "#dc2626", "borderline": "#d97706"}.get(verdict, "#6b7280")
    return f'<span style="background:{color};color:white;padding:2px 8px;border-radius:6px;font-size:0.85rem">{verdict}</span>'


# ---------------------------------------------------------------- main


def main() -> None:
    st.set_page_config(page_title="SSDP Review", layout="wide")
    cfg_path = _config_path_from_args()
    data = _load_data(cfg_path)
    cfg = data["cfg"]
    audio_by_id = data["audio_by_id"]
    quality = data["quality"]
    labels_path = data["data_dir"] / "reviewed" / "human_labels.jsonl"
    human_labels = _load_human_labels(labels_path)

    st.title("SSDP — Egyptian Arabic Synthetic Speech Review")
    st.caption(
        "Final acceptance = (Judge=accept OR Human=accept) AND (Human≠reject). "
        "Whisper is MSA-biased; high WER can mean Egyptian preserved — not necessarily bad."
    )

    if not quality:
        st.warning("No QA records yet. Run `ssdp tts run` then `ssdp qa run` first.")
        return

    # ---------------------------------------------- sidebar filters
    with st.sidebar:
        st.header("Filter")
        verdicts = sorted({r.verdict for r in quality})
        categories = sorted({audio_by_id[r.audio_job_id].category for r in quality if r.audio_job_id in audio_by_id})
        filter_verdict = st.multiselect("Judge verdict", verdicts, default=verdicts)
        filter_category = st.multiselect("Category", categories, default=categories)
        sort_mode = st.selectbox(
            "Sort",
            ["borderline first", "highest WER", "lowest WER", "shortest duration", "longest duration"],
        )
        show_only_unreviewed = st.checkbox("Only unreviewed", value=False)
        st.divider()
        st.markdown(f"**Total QA records:** {len(quality)}")
        st.markdown(f"**Human-reviewed:** {len(human_labels)}")
        accepts = sum(1 for r in quality if r.verdict == "accept")
        rejects = sum(1 for r in quality if r.verdict == "reject")
        borders = sum(1 for r in quality if r.verdict == "borderline")
        st.markdown(f"Judge: accept={accepts} reject={rejects} borderline={borders}")

    filtered = [
        r for r in quality
        if r.verdict in filter_verdict
        and audio_by_id.get(r.audio_job_id) is not None
        and audio_by_id[r.audio_job_id].category in filter_category
        and ((not show_only_unreviewed) or r.audio_job_id not in human_labels)
    ]
    if sort_mode == "borderline first":
        filtered.sort(key=lambda r: (r.verdict != "borderline", -r.wer))
    elif sort_mode == "highest WER":
        filtered.sort(key=lambda r: -r.wer)
    elif sort_mode == "lowest WER":
        filtered.sort(key=lambda r: r.wer)
    elif sort_mode == "shortest duration":
        filtered.sort(key=lambda r: r.duration_s)
    else:
        filtered.sort(key=lambda r: -r.duration_s)

    if not filtered:
        st.info("No records match the filters.")
        return

    # idx lives in session_state so we can auto-advance after a save
    if "review_idx" not in st.session_state:
        st.session_state.review_idx = 0
    # Clamp in case the filter shrunk
    if st.session_state.review_idx >= len(filtered):
        st.session_state.review_idx = 0

    cnav1, cnav2, cnav3 = st.columns([1, 1, 4])
    if cnav1.button("◀ Prev"):
        st.session_state.review_idx = max(0, st.session_state.review_idx - 1)
        st.rerun()
    if cnav2.button("Next ▶"):
        st.session_state.review_idx = min(len(filtered) - 1, st.session_state.review_idx + 1)
        st.rerun()
    cnav3.markdown(f"**Sample {st.session_state.review_idx + 1} of {len(filtered)}**")

    idx = st.session_state.review_idx
    rec = filtered[int(idx)]
    audio_job = audio_by_id.get(rec.audio_job_id)
    if audio_job is None:
        st.error("Audio job missing.")
        return

    # ---------------------------------------------- main card
    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Egyptian Arabic prompt")
        st.markdown(
            f"<div style='font-size:1.4rem;direction:rtl;text-align:right;"
            f"padding:14px;background:#0f172a;color:#f8fafc;border-radius:8px'>{rec.prompt_text}</div>",
            unsafe_allow_html=True,
        )
        audio_file = data["data_dir"] / audio_job.audio_path
        if audio_file.exists():
            st.audio(str(audio_file), format=f"audio/wav")
        else:
            st.error(f"Audio file missing: {audio_file}")

        st.subheader("Whisper ASR (MSA-biased)")
        st.markdown(
            f"<div style='font-size:1.1rem;direction:rtl;text-align:right;"
            f"padding:12px;background:#1e293b;color:#cbd5e1;border-radius:8px'>{rec.asr_text or '(empty)'}</div>",
            unsafe_allow_html=True,
        )

    with col2:
        st.subheader("Agent judge")
        st.markdown(_verdict_badge(rec.verdict), unsafe_allow_html=True)
        st.markdown(f"**Reason:** `{rec.primary_reason}`")
        st.markdown(f"**Confidence:** {rec.confidence:.2f}")
        if rec.note:
            st.markdown(f"_{rec.note}_")
        st.divider()
        st.subheader("Signals")
        st.markdown(f"- WER: **{rec.wer:.3f}** · CER: **{rec.cer:.3f}**")
        st.markdown(f"- Duration: **{rec.duration_s:.2f} s**")
        st.markdown(f"- RMS: **{rec.rms:.4f}**")
        st.markdown(f"- Silence ratio: **{rec.silence_ratio:.2f}**")
        st.markdown(f"- Peaks clipped: **{rec.peaks_clipped}**")
        st.markdown(f"- Voice: `{audio_job.voice_id}`")
        st.markdown(f"- Category: `{audio_job.category}`")

    st.divider()
    st.subheader("Human verdict")

    existing = human_labels.get(rec.audio_job_id)
    if existing:
        st.info(
            f"Already labeled: **{existing['verdict']}** "
            f"at {existing.get('reviewed_at', '?')}"
        )

    c1, c2, c3, _ = st.columns([1, 1, 1, 2])
    note = st.text_input("Note (optional)", value=existing.get("note", "") if existing else "")
    accept_clicked = c1.button("✓ Accept", use_container_width=True)
    border_clicked = c2.button("? Borderline", use_container_width=True)
    reject_clicked = c3.button("✗ Reject", use_container_width=True)

    chosen = None
    if accept_clicked:
        chosen = "accept"
    elif border_clicked:
        chosen = "borderline"
    elif reject_clicked:
        chosen = "reject"

    if chosen is not None:
        row = {
            "audio_job_id": rec.audio_job_id,
            "prompt_id": rec.prompt_id,
            "verdict": chosen,
            "note": note,
            "agreed_with_judge": chosen == rec.verdict,
            "reviewed_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_human_label(labels_path, row)
        st.cache_data.clear()
        # Auto-advance to the next sample
        st.session_state.review_idx = min(len(filtered) - 1, st.session_state.review_idx + 1)
        st.success(f"Saved: {chosen} — advancing")
        st.rerun()


if __name__ == "__main__":
    main()
