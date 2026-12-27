"""Personalized Academic Writing Style Skill Manager for PsychAI Scientist.

Stores uploaded author writing samples, LLM-guided style interview transcripts,
and the compiled reusable `writing_style_skill.md` strictly inside the local
runtime `CONFIG_DIR / "writing_style"` directory (never inside the source repo).
"""
from __future__ import annotations

import datetime
import json
import re
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


DEFAULT_WELCOME_MESSAGE = (
    "👋 你好！我是你的 **個人化寫作風格架構師**。\n\n"
    "我會透過「**閱讀你的歷史論文範文 + 幾個簡短訪談問題**」，將你的學術寫作習慣提煉成一份專屬的 **Writing Style Skill**。"
    "未來只要在論文撰寫處勾選「**✍️ 使用個人化撰寫風格**」，系統就會嚴格按照你的筆觸、句式節奏與論述邏輯來撰寫。\n\n"
    "**建議第一步**：請點擊左側「**📤 上傳個人歷史文章**」（支援 `.pdf` / `.docx` / `.md` / `.txt`，建議上傳 1–3 篇你最滿意的代表作），"
    "或者直接先在下方告訴我：\n"
    "1. 你平常寫論文最看重什麼風格？（例如：精煉俐落、理論思辨深厚、還是重視實證證據鋪陳？）\n"
    "2. 你最討厭 AI 寫論文時出現哪些「AI 味」習慣或用詞？"
)


class PersonalWritingStyleManager:
    """Manages author writing samples, interactive style interviews, and compiled Skill files."""

    def __init__(self, config_dir: Path) -> None:
        self.base_dir = Path(config_dir) / "writing_style"
        self.samples_dir = self.base_dir / "samples"
        self.profile_path = self.base_dir / "profile.json"
        self.skill_path = self.base_dir / "writing_style_skill.md"

    def _ensure_dirs(self) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)

    def _default_profile(self) -> Dict[str, Any]:
        return {
            "enabled": False,
            "samples": [],
            "chatHistory": [{"role": "ai", "text": DEFAULT_WELCOME_MESSAGE}],
            "skillMarkdown": "",
            "skillSummary": "",
            "updatedAt": "",
        }

    def load_profile(self) -> Dict[str, Any]:
        self._ensure_dirs()
        prof = self._default_profile()
        if self.profile_path.exists():
            try:
                loaded = json.loads(self.profile_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    prof.update(loaded)
            except Exception:
                pass
        if not prof.get("skillMarkdown") and self.skill_path.exists():
            try:
                prof["skillMarkdown"] = self.skill_path.read_text(encoding="utf-8").strip()
            except Exception:
                pass
        if not isinstance(prof.get("samples"), list):
            prof["samples"] = []
        if not isinstance(prof.get("chatHistory"), list) or not prof["chatHistory"]:
            prof["chatHistory"] = [{"role": "ai", "text": DEFAULT_WELCOME_MESSAGE}]
        return prof

    def _save_profile(self, prof: Dict[str, Any]) -> Dict[str, Any]:
        self._ensure_dirs()
        prof["updatedAt"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.profile_path.write_text(
            json.dumps(prof, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        skill_md = (prof.get("skillMarkdown") or "").strip()
        if skill_md:
            self.skill_path.write_text(skill_md + "\n", encoding="utf-8")
        elif self.skill_path.exists():
            try:
                self.skill_path.unlink()
            except Exception:
                pass
        return prof

    @staticmethod
    def _compute_text_metrics(text: str) -> Dict[str, Any]:
        clean = re.sub(r"\s+", " ", text or "").strip()
        zh_chars = len(re.findall(r"[\u4e00-\u9fff]", clean))
        en_words = len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", clean))
        sentences = [s.strip() for s in re.split(r"[。！？.!?]+", clean) if len(s.strip()) >= 8]
        avg_sent_chars = round(sum(len(s) for s in sentences) / max(len(sentences), 1), 1)
        if zh_chars > en_words * 1.2:
            lang_hint = "zh"
        elif en_words > zh_chars * 1.5:
            lang_hint = "en"
        else:
            lang_hint = "mixed"
        # Take beginning + middle excerpt to capture both Introduction & Results/Discussion voice
        if len(text) <= 5500:
            excerpt = text.strip()
        else:
            head = text[:3200].strip()
            mid_start = max(3200, len(text) // 2 - 1100)
            mid = text[mid_start : mid_start + 2300].strip()
            excerpt = f"{head}\n\n[...]\n\n{mid}"
        return {
            "chars": len(clean),
            "words": en_words + zh_chars,
            "avgSentenceChars": avg_sent_chars,
            "langHint": lang_hint,
            "excerpt": excerpt,
        }

    def add_sample(
        self,
        filename: str,
        raw_bytes: bytes,
        extract_fn: Callable[[bytes, str], str],
    ) -> Dict[str, Any]:
        self._ensure_dirs()
        safe_name = re.sub(r"[^\w.\-\u4e00-\u9fff ]+", "_", Path(filename or "sample.txt").name).strip() or "sample.txt"
        ext = Path(safe_name).suffix.lower() or ".txt"
        sid = f"ws_{uuid.uuid4().hex[:8]}"
        dest = self.samples_dir / f"{sid}_{safe_name}"
        dest.write_bytes(raw_bytes)

        extracted = extract_fn(raw_bytes, ext)
        if not (extracted or "").strip():
            raise RuntimeError(f"無法從檔案 {safe_name} 擷取文字內容，請確認檔案未加密且含可選取文字。")

        metrics = self._compute_text_metrics(extracted)
        sample_rec = {
            "id": sid,
            "filename": safe_name,
            "savedPath": str(dest),
            "chars": metrics["chars"],
            "words": metrics["words"],
            "avgSentenceChars": metrics["avgSentenceChars"],
            "langHint": metrics["langHint"],
            "excerpt": metrics["excerpt"],
            "uploadedAt": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
        prof = self.load_profile()
        prof["samples"].append(sample_rec)
        n_samples = len(prof["samples"])
        prof["chatHistory"].append({
            "role": "ai",
            "text": (
                f"📄 已成功讀取你的個人文章 **《{safe_name}》**（約 **{metrics['chars']:,}** 字元，平均句長 **{metrics['avgSentenceChars']}** 字元，目前共累積 **{n_samples}** 篇範文）。\n\n"
                + (
                    "你還可以再補傳 1–2 篇不同章節或不同語言的代表作，或在下方聊聊你對這篇文章風格的偏好（例如哪些寫法希望保留、哪些想調整）；"
                    "準備好後點擊左側「**✨ 提煉並生成個人化風格 Skill**」，我就會正式為你建立專屬寫作風格 Skill！"
                )
            ),
        })
        self._save_profile(prof)
        return {"profile": prof, "sample": sample_rec}

    def delete_sample(self, sample_id: str) -> Dict[str, Any]:
        prof = self.load_profile()
        kept = []
        for s in prof.get("samples", []):
            if s.get("id") == sample_id:
                try:
                    p = Path(s.get("savedPath") or "")
                    if p.exists() and p.is_file():
                        p.unlink()
                except Exception:
                    pass
            else:
                kept.append(s)
        prof["samples"] = kept
        return self._save_profile(prof)

    def reset_chat(self) -> Dict[str, Any]:
        prof = self.load_profile()
        prof["chatHistory"] = [{"role": "ai", "text": DEFAULT_WELCOME_MESSAGE}]
        return self._save_profile(prof)

    def save_skill(self, skill_markdown: str, enabled: Optional[bool] = None) -> Dict[str, Any]:
        prof = self.load_profile()
        prof["skillMarkdown"] = (skill_markdown or "").strip()
        if enabled is not None:
            prof["enabled"] = bool(enabled)
        lines = [ln.strip() for ln in prof["skillMarkdown"].splitlines() if ln.strip() and not ln.strip().startswith("#")]
        prof["skillSummary"] = (lines[0][:120] if lines else "") if prof["skillMarkdown"] else ""
        return self._save_profile(prof)

    def _build_samples_digest(self, prof: Dict[str, Any], max_per_sample: int = 2400) -> str:
        samples = prof.get("samples") or []
        if not samples:
            return "(No author sample papers uploaded yet.)"
        parts = []
        for idx, s in enumerate(samples[:6], 1):
            parts.append(
                f"--- Sample {idx}: {s.get('filename')} "
                f"(chars={s.get('chars')}, avg_sentence_chars={s.get('avgSentenceChars')}, lang={s.get('langHint')}) ---\n"
                f"{(s.get('excerpt') or '')[:max_per_sample]}"
            )
        return "\n\n".join(parts)

    def interview_chat(
        self,
        message: str,
        invoke_fn: Callable[..., str],
        model: Dict[str, Any],
    ) -> Dict[str, Any]:
        prof = self.load_profile()
        prof["chatHistory"].append({"role": "user", "text": message})

        conv = "\n".join(
            f"{'Author' if m.get('role') == 'user' else 'Style Architect'}: {m.get('text', '')}"
            for m in prof["chatHistory"][-12:]
        )
        samples_digest = self._build_samples_digest(prof, max_per_sample=1600)
        n_samples = len(prof.get("samples") or [])

        system = (
            "You are PsychAI Scientist's Personalized Academic Writing Style Architect.\n"
            "Your job is to conduct a warm, concise, high-signal interview with the researcher to capture their authentic scholarly writing voice and compile it into a reusable Writing Style Skill.\n"
            "Rules:\n"
            "1. If the author has uploaded sample papers, briefly cite 1–2 concrete stylistic observations from their real prose (e.g., sentence cadence, cautious hedging, funnel structure, transition habits).\n"
            "2. If no sample paper has been uploaded yet, gently remind them they can click '📤 上傳個人歷史文章' on the left (PDF/DOCX/MD/TXT) while still answering their message.\n"
            "3. Ask at most 1–2 focused, easy-to-answer follow-up questions per turn (e.g., active vs. passive voice, preferred paragraph length, Chinese/English terminology style, AI clichés to ban).\n"
            "4. Keep replies concise (under 260 words/characters) and remind them that whenever they feel ready, they can click '✨ 提煉並生成個人化風格 Skill' on the left."
        )
        prompt = (
            f"=== Uploaded Author Writing Samples ({n_samples} file(s)) ===\n{samples_digest}\n\n"
            f"=== Current Compiled Skill (if any) ===\n{(prof.get('skillMarkdown') or '(Not generated yet)')[:1500]}\n\n"
            f"=== Interview Transcript ===\n{conv}\n\n"
            "Respond to the author's latest message as their Writing Style Architect:"
        )
        reply = invoke_fn(model, prompt, system=system, timeout=120)
        prof["chatHistory"].append({"role": "ai", "text": reply.strip()})
        self._save_profile(prof)
        return {"profile": prof, "reply": reply.strip(), "model": model.get("name", "")}

    def synthesize_skill(
        self,
        invoke_fn: Callable[..., str],
        model: Dict[str, Any],
    ) -> Dict[str, Any]:
        prof = self.load_profile()
        samples = prof.get("samples") or []
        user_turns = [m for m in prof.get("chatHistory", []) if m.get("role") == "user"]
        if not samples and not user_turns:
            raise RuntimeError("請先上傳至少一篇你寫過的文章，或在右側對話視窗回覆幾個寫作風格問題，再提煉個人化風格 Skill。")

        samples_digest = self._build_samples_digest(prof, max_per_sample=3200)
        conv = "\n".join(
            f"{'Author' if m.get('role') == 'user' else 'Style Architect'}: {m.get('text', '')}"
            for m in prof.get("chatHistory", [])[-16:]
        )

        system = (
            "You are an expert computational linguist and academic writing coach. "
            "Synthesize the author's uploaded writing samples and interview answers into a structured, concrete, immediately executable **Personal Academic Writing Style Skill** in Markdown.\n"
            "Output ONLY the Markdown Skill document (no outer code fences) with these exact sections:\n"
            "# Personal Academic Writing Style Skill\n"
            "## 1. Core Authorial Voice & Tone\n"
            "## 2. Sentence Rhythm & Paragraph Architecture\n"
            "## 3. Argumentation & Section Flow (Introduction / Method / Results / Discussion)\n"
            "## 4. Preferred Phrasing, Transitions & Hedging Conventions\n"
            "## 5. Stylistic Taboos & Anti-AI Rules\n"
            "## 6. Signature Style Anchors (Extracted Structural Patterns)\n"
            "Be highly specific and actionable (reflecting real sentence length, voice, transition habits, and preferences observed in the samples/interview) so any LLM following this Skill will sound unmistakably like the author."
        )
        prompt = (
            f"=== Uploaded Author Writing Samples ({len(samples)} file(s)) ===\n{samples_digest}\n\n"
            f"=== Author Style Interview Transcript ===\n{conv}\n\n"
            "Generate the complete Personal Academic Writing Style Skill Markdown document now:"
        )
        skill_md = invoke_fn(model, prompt, system=system, timeout=180).strip()
        skill_md = re.sub(r"^```(?:markdown|md)?\s*\n", "", skill_md)
        skill_md = re.sub(r"\n```\s*$", "", skill_md).strip()

        prof["skillMarkdown"] = skill_md
        prof["enabled"] = True
        lines = [ln.strip() for ln in skill_md.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        prof["skillSummary"] = lines[0][:120] if lines else "已建立個人化寫作風格 Skill"
        prof["chatHistory"].append({
            "role": "ai",
            "text": (
                f"✅ **個人化寫作風格 Skill 已提煉完成並存檔！**（整合 {len(samples)} 篇個人範文與 {len(user_turns)} 輪訪談共識，共 {len(skill_md)} 字元）\n\n"
                "你可以在左側檢視或微調 Skill 條文；回到「階段 1 緒論」或「階段 5 論文撰寫」時，只要勾選 **「☑️ 使用個人化撰寫風格」**，系統就會嚴格依照這份 Skill 為你撰寫與潤稿！"
            ),
        })
        self._save_profile(prof)
        return {"profile": prof, "skillMarkdown": skill_md, "model": model.get("name", "")}

    def get_prompt_injection(self, use_personal_style: bool) -> str:
        if not use_personal_style:
            return ""
        prof = self.load_profile()
        skill_md = (prof.get("skillMarkdown") or "").strip()
        if not skill_md:
            return ""
        return (
            "\n\n【MANDATORY PERSONAL WRITING STYLE SKILL — 必須嚴格遵循作者個人寫作風格】\n"
            "The author has explicitly enabled Personalized Writing Style for this drafting/revision task. "
            "You MUST strictly adopt the author's voice, sentence rhythm, paragraph architecture, transitions, "
            "hedging conventions, and stylistic taboos defined below, while preserving 100% empirical accuracy "
            "and zero fabricated statistics/citations:\n"
            f"{skill_md[:6000]}\n"
            "【END OF PERSONAL WRITING STYLE SKILL】\n"
        )
