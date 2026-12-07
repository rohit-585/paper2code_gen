"""Runnable Minor-project pipeline for Paper2Code.

The original ``codes/`` directory mirrors the research prototype.  This module
adds a small, provider-independent application layer suitable for a classroom
demo and future Major-project extensions.
"""

from __future__ import annotations

import ast
import io
import json
import logging
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional during lightweight tests
    load_dotenv = None

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional in mock mode
    OpenAI = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - reported when PDF parsing is used
    PdfReader = None


LOGGER = logging.getLogger("paper2code.minor")


def configure_logging() -> None:
    """Configure concise console logging once for the application."""
    if not LOGGER.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def clean_name(value: str) -> str:
    """Return a filesystem-safe project name."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return safe.strip("._-") or "paper_project"


def now_id() -> str:
    """Create a readable unique run suffix."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


@dataclass
class PaperDocument:
    """Structured paper data passed between pipeline stages."""

    title: str
    abstract: str
    text: str
    sections: dict[str, str]
    source_name: str

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-compatible paper data."""
        return {
            "title": self.title,
            "abstract": self.abstract,
            "text": self.text,
            "sections": self.sections,
            "source_name": self.source_name,
        }


class PDFParser:
    """Extract text and best-effort sections from a PDF without hallucinating."""

    SECTION_NAMES = (
        "abstract",
        "introduction",
        "method",
        "methodology",
        "model",
        "experiments",
        "results",
        "conclusion",
    )

    def parse(self, pdf_bytes: bytes, source_name: str = "paper.pdf") -> PaperDocument:
        """Parse PDF bytes into a structured representation."""
        if not pdf_bytes:
            raise ValueError("The uploaded PDF is empty.")
        if PdfReader is None:
            raise RuntimeError("pypdf is not installed. Install requirements-minor.txt first.")

        try:
            reader = PdfReader(io.BytesIO(pdf_bytes))
            text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        except Exception as exc:
            raise ValueError(f"PDF extraction failed: {exc}") from exc
        if not text:
            raise ValueError("No readable text was found in the PDF.")

        sections = self._extract_sections(text)
        title = self._find_title(text, source_name)
        abstract = sections.get("abstract", "Not specified in paper")
        return PaperDocument(title, abstract, text, sections, source_name)

    def _find_title(self, text: str, source_name: str) -> str:
        """Use the first meaningful line as a conservative title candidate."""
        for line in text.splitlines()[:20]:
            candidate = " ".join(line.split()).strip()
            if len(candidate) >= 8 and not candidate.lower().startswith(("abstract", "arxiv")):
                return candidate[:200]
        return Path(source_name).stem.replace("_", " ")

    def _extract_sections(self, text: str) -> dict[str, str]:
        """Split common numbered or named headings while preserving raw content."""
        lines = text.splitlines()
        headings: list[tuple[int, str]] = []
        for index, line in enumerate(lines):
            normalized = re.sub(r"^\s*(?:\d+(?:\.\d+)*[.)]?\s*)", "", line).strip().lower()
            if normalized in self.SECTION_NAMES:
                headings.append((index, normalized))
        sections: dict[str, str] = {}
        for position, (start, name) in enumerate(headings):
            end = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
            content = "\n".join(lines[start + 1 : end]).strip()
            sections[name] = content or "Not specified in paper"
        return sections


class LLMClient:
    """Provider-independent LLM facade with explicit mock mode."""

    def __init__(self, mode: str | None = None, model: str | None = None) -> None:
        if load_dotenv:
            load_dotenv()
        self.mode = (mode or os.getenv("PAPER2CODE_MODE", "mock")).lower()
        if self.mode not in {"mock", "openai", "gemini"}:
            raise RuntimeError(f"Unknown mode '{self.mode}'. Use mock, openai or gemini.")
        self._client = None
        self.api_key = None
        if self.mode == "openai":
            self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            self.api_key = os.getenv("OPENAI_API_KEY")
            if OpenAI is None:
                raise RuntimeError("openai is not installed.")
            if not self.api_key:
                raise RuntimeError("OPENAI mode requires OPENAI_API_KEY in .env.")
            self._client = OpenAI(api_key=self.api_key)
        elif self.mode == "gemini":
            self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
            fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-4-hydrogen")
            self.fallback_models = [m.strip() for m in fallbacks.split(",") if m.strip()]
            self.api_key = os.getenv("GEMINI_API_KEY")
            if not self.api_key:
                raise RuntimeError("GEMINI mode requires GEMINI_API_KEY in .env.")
        else:
            self.model = "mock"

    @property
    def is_mock(self) -> bool:
        """Tell the UI whether results are demonstrative mock results."""
        return self.mode == "mock"

    def _gemini_with_fallback(self, system: str, user: str) -> dict[str, Any]:
        """Try the main model, then backups when a model is busy (503/429) or missing (404)."""
        last_error: Exception | None = None
        for name in [self.model, *self.fallback_models]:
            try:
                return self._gemini_json(system, user, name)
            except RuntimeError as error:
                last_error = error
                if any(code in str(error) for code in ("HTTP 503", "HTTP 429", "HTTP 404")):
                    LOGGER.warning("Gemini model %s unavailable, trying next model...", name)
                    time.sleep(1)
                    continue
                raise
        raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")

    def _gemini_json(self, system: str, user: str, model_name: str) -> dict[str, Any]:
        """Call the Gemini REST API and parse a JSON object from the reply."""
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Gemini HTTP {error.code} (model={model_name}): {details}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(f"Gemini connection failed: {error.reason}") from error
        try:
            parts = result["candidates"][0]["content"]["parts"]
            text = "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(f"Gemini returned an unexpected response: {str(result)[:500]}") from error
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
        return json.loads(text)

    def generate_json(
        self,
        system: str,
        user: str,
        fallback: dict[str, Any],
        required: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Generate JSON from the selected provider, or return a labelled fallback.

        In real-LLM modes the reply must contain every key in ``required``; if not,
        the model is asked once more with a correction hint, then a clear error is raised.
        """
        if self.is_mock:
            result = dict(fallback)
            result["_meta"] = {"mode": "mock", "note": "Demonstration output; not real LLM output."}
            return result
        prompt = user
        last_problem = ""
        for attempt in range(2):
            try:
                result = self._call_provider(system, prompt)
            except Exception as exc:
                raise RuntimeError(f"LLM request or JSON parsing failed: {exc}") from exc
            if not isinstance(result, dict):
                last_problem = "reply was not a JSON object"
            else:
                missing = [key for key in required if key not in result]
                if not missing:
                    return result
                last_problem = f"reply was missing required keys {missing}; got keys {list(result)[:8]}"
            LOGGER.warning("Invalid LLM JSON (attempt %s): %s", attempt + 1, last_problem)
            prompt = (
                user
                + "\n\nIMPORTANT: your previous reply was rejected because the "
                + last_problem
                + ". Reply again with ONLY one JSON object that contains exactly the required keys: "
                + ", ".join(required)
                + ". Do not return status or message fields."
            )
        raise RuntimeError(f"Model did not return the required JSON structure: {last_problem}")

    def _call_provider(self, system: str, user: str) -> Any:
        """Send one request to the selected real provider and return parsed JSON."""
        if self.mode == "gemini":
            return self._gemini_with_fallback(system, user)
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content or "")


class PlannerAgent:
    """Create an implementation blueprint from the paper representation."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def run(self, paper: PaperDocument) -> dict[str, Any]:
        fallback = {
            "project_name": clean_name(paper.title),
            "problem": paper.abstract,
            "modules": ["data preparation", "model", "training", "evaluation"],
            "files": ["README.md", "config.py", "model.py", "train.py", "evaluate.py"],
            "dependencies": ["python"],
            "implementation_steps": [
                "Prepare inputs according to the paper.",
                "Implement the central model or algorithm.",
                "Add training and evaluation entry points.",
                "Validate syntax and required files.",
            ],
            "missing_information": ["Exact dataset and hyperparameters may not be specified in the paper."],
        }
        return self.client.generate_json(
            "You are a research software planner. Read the paper and produce an implementation plan. "
            "Return ONLY one JSON object with exactly these keys: "
            '"project_name" (short snake_case string), "problem" (string), '
            '"modules" (list of strings), "files" (list of file paths to create), '
            '"dependencies" (list of python packages), "implementation_steps" (list of strings), '
            '"missing_information" (list of strings). '
            "Base everything on the paper and never invent missing facts. "
            'Do not return "status" or "message" fields.',
            json.dumps(paper.as_dict(), ensure_ascii=False),
            fallback,
            required=("project_name", "modules", "files", "implementation_steps"),
        )


class AnalysisAgent:
    """Separate paper facts, cautious inferences, and missing information."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def run(self, paper: PaperDocument, plan: dict[str, Any]) -> dict[str, Any]:
        fallback = {
            "paper_facts": [
                {"fact": paper.abstract, "source": "abstract", "confidence": "high"},
                {"fact": "Sections extracted from the uploaded PDF.", "source": "parser", "confidence": "medium"},
            ],
            "inferences": ["The generated demo should keep data, model, and evaluation responsibilities separate."],
            "missing_information": plan.get("missing_information", ["Not specified in paper"]),
            "implementation_notes": [
                "Use only values explicitly present in the paper for scientific claims.",
                "Mark all demo defaults as implementation choices, not paper facts.",
            ],
        }
        return self.client.generate_json(
            "You are a careful research analyst. Distinguish facts, inferences, and missing information. "
            "Return ONLY one JSON object with exactly these keys: "
            '"paper_facts" (list of objects with "fact", "source", "confidence"), '
            '"inferences" (list of strings), "missing_information" (list of strings), '
            '"implementation_notes" (list of strings). '
            'Do not return "status" or "message" fields.',
            json.dumps({"paper": paper.as_dict(), "plan": plan}, ensure_ascii=False),
            fallback,
            required=("paper_facts", "inferences", "missing_information", "implementation_notes"),
        )


class CodingAgent:
    """Produce a small inspectable repository without executing generated code."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def run(self, paper: PaperDocument, plan: dict[str, Any], analysis: dict[str, Any]) -> dict[str, str]:
        """Return relative file paths and their contents."""
        if not self.client.is_mock:
            result = self.client.generate_json(
                "You are a coding agent that turns a research paper into a small Python repository. "
                "Return ONLY one JSON object with a single key \"files\": an object that maps each "
                "relative file path to the full file content as a string. "
                "Always include README.md, config.py, model.py, train.py, evaluate.py and requirements.txt. "
                "Implement the paper's core model or algorithm in model.py with working, syntactically valid "
                "Python. Use only values stated in the paper; mark any guessed value with a comment. "
                "Do not execute code and do not return \"status\" or \"message\" fields.",
                json.dumps({"paper": paper.as_dict(), "plan": plan, "analysis": analysis}, ensure_ascii=False),
                {"files": self._mock_files(paper, plan)},
                required=("files",),
            )
            files = result.get("files")
            if not isinstance(files, dict) or not files:
                raise RuntimeError("Model returned an empty or invalid 'files' object.")
            bad = [str(path) for path, content in files.items() if not isinstance(content, str)]
            if bad:
                raise RuntimeError(f"Model returned non-text content for files: {bad[:5]}")
            return {str(path): content for path, content in files.items()}
        return self._mock_files(paper, plan)

    def _mock_files(self, paper: PaperDocument, plan: dict[str, Any]) -> dict[str, str]:
        project = clean_name(plan.get("project_name", paper.title))
        return {
            "README.md": (
                f"# {project}\n\n"
                "This repository was generated by the Paper2Code Minor demonstration pipeline.\n\n"
                "It is a starting point for implementation, not a claim of scientific reproduction.\n"
            ),
            "config.py": (
                '"""Explicit demo configuration; replace values only when the paper specifies them."""\n'
                'PROJECT_NAME = "' + project + '"\n'
                'DATASET = "Not specified in paper"\n'
                'SEED = 42\n'
            ),
            "model.py": (
                '"""Model entry point reserved for the paper-specific implementation."""\n'
                "class PaperModel:\n"
                '    """Small safe interface for a future paper-specific model."""\n'
                "    def predict(self, inputs):\n"
                '        raise NotImplementedError("Implement from the paper methodology before training.")\n'
            ),
            "train.py": (
                '"""Training entry point for the generated repository."""\n'
                "def main():\n"
                '    print("Training is not executed by the Minor demo; implement paper-specific training first.")\n'
                "\n"
                'if __name__ == "__main__":\n'
                "    main()\n"
            ),
            "evaluate.py": (
                '"""Basic evaluation entry point."""\n'
                "def main():\n"
                '    print("Evaluation metrics must follow the research paper.")\n'
                "\n"
                'if __name__ == "__main__":\n'
                "    main()\n"
            ),
            "requirements.txt": "# Add paper-specific dependencies after confirming them from the paper.\n",
        }


class ProjectGenerator:
    """Persist all artifacts and package the generated repository."""

    def __init__(self, root: Path | str = "outputs") -> None:
        self.root = Path(root)

    def save_run(
        self,
        paper: PaperDocument,
        plan: dict[str, Any],
        analysis: dict[str, Any],
        files: dict[str, str],
        validation: dict[str, Any],
    ) -> tuple[Path, Path]:
        """Save inspectable artifacts and return repository and ZIP paths."""
        run_dir = self.root / f"{clean_name(Path(paper.source_name).stem)}_{now_id()}"
        repo_dir = run_dir / "generated_repository"
        for directory in ("planning_artifacts", "analyzing_artifacts", "coding_artifacts", "reports"):
            (run_dir / directory).mkdir(parents=True, exist_ok=True)
        repo_dir.mkdir(parents=True, exist_ok=True)
        self._write_json(run_dir / "paper.json", paper.as_dict())
        self._write_json(run_dir / "planning_artifacts" / "plan.json", plan)
        self._write_json(run_dir / "analyzing_artifacts" / "analysis.json", analysis)
        for relative, content in files.items():
            target = self._safe_target(repo_dir, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            (run_dir / "coding_artifacts" / f"{clean_name(relative.replace('/', '_'))}.txt").write_text(
                content, encoding="utf-8"
            )
        self._write_json(run_dir / "reports" / "validation.json", validation)
        zip_path = self._zip_repository(repo_dir, run_dir / "generated_repository.zip")
        return repo_dir, zip_path

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _safe_target(root: Path, relative: str) -> Path:
        target = (root / relative).resolve()
        if root.resolve() not in target.parents:
            raise ValueError(f"Unsafe generated path: {relative}")
        return target

    @staticmethod
    def _zip_repository(repo_dir: Path, zip_path: Path) -> Path:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in repo_dir.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(repo_dir))
        return zip_path


class Validator:
    """Perform safe static validation; never run generated code."""

    REQUIRED_FILES = {"README.md", "config.py", "model.py", "train.py", "evaluate.py"}

    def validate(self, repo_dir: Path) -> dict[str, Any]:
        """Return syntax, file-presence, and safe import-name checks."""
        errors: list[str] = []
        files = {path.relative_to(repo_dir).as_posix() for path in repo_dir.rglob("*") if path.is_file()}
        missing = sorted(self.REQUIRED_FILES - files)
        if missing:
            errors.append(f"Missing required files: {', '.join(missing)}")
        syntax_files: list[str] = []
        for path in repo_dir.rglob("*.py"):
            try:
                ast.parse(path.read_text(encoding="utf-8"))
                syntax_files.append(path.relative_to(repo_dir).as_posix())
            except SyntaxError as exc:
                errors.append(f"{path.name}: syntax error at line {exc.lineno}: {exc.msg}")
            except OSError as exc:
                errors.append(f"{path.name}: could not be read: {exc}")
        return {
            "syntax_valid": not any("syntax error" in error for error in errors),
            "required_files_present": not missing,
            "python_files_checked": syntax_files,
            "imports_executed": False,
            "safe_execution_note": "Generated code was not executed on the host.",
            "errors": errors,
        }


def run_pipeline(pdf_bytes: bytes, source_name: str, mode: str = "mock", output_root: str | Path = "outputs") -> dict[str, Any]:
    """Run all Minor stages and return UI-ready results."""
    configure_logging()
    started = time.perf_counter()
    paper = PDFParser().parse(pdf_bytes, source_name)
    client = LLMClient(mode=mode)
    plan = PlannerAgent(client).run(paper)
    analysis = AnalysisAgent(client).run(paper, plan)
    files = CodingAgent(client).run(paper, plan, analysis)
    generator = ProjectGenerator(output_root)
    temporary_repo = Path(output_root) / "_validation_temp"
    if temporary_repo.exists():
        shutil.rmtree(temporary_repo)
    temporary_repo.mkdir(parents=True)
    for relative, content in files.items():
        target = generator._safe_target(temporary_repo, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    validation = Validator().validate(temporary_repo)
    shutil.rmtree(temporary_repo)
    repo_dir, zip_path = generator.save_run(paper, plan, analysis, files, validation)
    return {
        "paper": paper.as_dict(),
        "plan": plan,
        "analysis": analysis,
        "files": files,
        "validation": validation,
        "repo_dir": str(repo_dir),
        "zip_path": str(zip_path),
        "mode": client.mode,
        "duration_seconds": round(time.perf_counter() - started, 2),
    }
