"""
Skills Engine — Full agentic tool execution for Aura.
Implements gemini-cli style capabilities: file CRUD, shell execution,
grep search, web fetch, screenshot/camera with vision feedback, and more.
Supports dynamic skill creation at runtime.
"""

import asyncio
import base64
import glob as globmod
import json
import logging
import os
import platform
import re
import subprocess
import textwrap
from pathlib import Path

log = logging.getLogger("aura.skills")

DATA_DIR = Path(os.getenv("AURA_DATA_DIR", Path.home() / ".aura"))
CUSTOM_SKILLS_DIR = DATA_DIR / "custom_skills"

# Background processes registry
_background_procs: dict[str, asyncio.subprocess.Process] = {}


class SkillsEngine:
    """Handles execution of companion skills/tools — including dynamically created ones."""

    def __init__(self):
        self.custom_skills: dict[str, dict] = {}
        self._load_custom_skills()

    def _load_custom_skills(self):
        """Load custom skills from disk."""
        CUSTOM_SKILLS_DIR.mkdir(parents=True, exist_ok=True)
        for f in CUSTOM_SKILLS_DIR.glob("*.json"):
            try:
                data = json.loads(f.read_text())
                name = data.get("name", "")
                if name:
                    self.custom_skills[name] = data
                    log.info("Loaded custom skill: %s", name)
            except Exception as e:
                log.warning("Failed to load custom skill %s: %s", f.name, e)

    async def execute(self, tool_name: str, args: dict) -> dict:
        """Execute a tool by name and return the result."""
        # Check built-in skills first
        handler = getattr(self, f"_skill_{tool_name}", None)
        if handler:
            try:
                return await handler(args)
            except Exception as e:
                log.warning("Skill %s failed: %s", tool_name, e)
                return {"status": "error", "error": str(e)}

        # Check custom skills
        if tool_name in self.custom_skills:
            return await self._run_custom_skill(tool_name, args)

        return {"status": "error", "error": f"Unknown skill: {tool_name}"}

    async def _run_custom_skill(self, name: str, args: dict) -> dict:
        """Execute a dynamically created custom skill."""
        skill = self.custom_skills[name]
        skill_type = skill.get("type", "shell")
        # Always run from the backend directory so relative paths (./venv/bin/) work
        backend_dir = str(Path(__file__).parent)

        try:
            if skill_type == "shell":
                # Shell command template with arg substitution
                cmd_template = skill.get("command", "")
                cmd = cmd_template.format(**args)
                result = subprocess.run(
                    cmd, shell=True, capture_output=True, text=True, timeout=30,
                    cwd=backend_dir,
                )
                return {
                    "status": "ok",
                    "stdout": result.stdout[:5000],
                    "stderr": result.stderr[:2000],
                    "returncode": result.returncode,
                    "message": f"Custom skill '{name}' executed",
                }
            elif skill_type == "python":
                # Execute Python code snippet (sandboxed via subprocess)
                code = skill.get("code", "")
                # Pass args as JSON via stdin
                proc = await asyncio.create_subprocess_exec(
                    "python3", "-c", code,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=backend_dir,
                )
                stdin_data = json.dumps(args).encode()
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(input=stdin_data), timeout=30
                )
                return {
                    "status": "ok",
                    "output": stdout.decode()[:5000],
                    "error": stderr.decode()[:2000],
                    "message": f"Custom skill '{name}' executed",
                }
            else:
                return {"status": "error", "error": f"Unknown skill type: {skill_type}"}
        except asyncio.TimeoutError:
            return {"status": "error", "error": "Custom skill timed out (30s)"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ── Individual skill implementations ──────────────────────────────────────

    # ━━━━━━━━━━ FILE SYSTEM TOOLS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def _skill_read_file(self, args: dict) -> dict:
        """Read file with optional offset/limit for large files."""
        file_path = args.get("file_path", "")
        offset = args.get("offset", 0)
        limit = args.get("limit", 0)
        try:
            path = Path(file_path).expanduser()
            if not path.exists():
                return {"status": "error", "error": f"File not found: {file_path}"}
            if path.stat().st_size > 2_000_000:
                return {"status": "error", "error": "File too large (>2MB). Use offset/limit."}

            content = path.read_text(encoding="utf-8", errors="replace")
            lines = content.split("\n")

            if offset or limit:
                end = offset + limit if limit else len(lines)
                selected = lines[offset:end]
                return {
                    "status": "ok",
                    "content": "\n".join(selected),
                    "total_lines": len(lines),
                    "showing": f"lines {offset}-{min(end, len(lines))}",
                }
            return {"status": "ok", "content": content[:50000], "total_lines": len(lines)}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _skill_write_file(self, args: dict) -> dict:
        """Create or overwrite a file. Creates parent dirs automatically."""
        file_path = args.get("file_path", "")
        content = args.get("content", "")
        try:
            path = Path(file_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return {
                "status": "ok",
                "message": f"Written {len(content)} chars to {file_path}",
                "bytes": len(content.encode("utf-8")),
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _skill_edit_file(self, args: dict) -> dict:
        """Surgical file edit — find exact old_string and replace with new_string."""
        file_path = args.get("file_path", "")
        old_string = args.get("old_string", "")
        new_string = args.get("new_string", "")
        try:
            path = Path(file_path).expanduser()
            if not path.exists():
                return {"status": "error", "error": f"File not found: {file_path}"}

            content = path.read_text(encoding="utf-8", errors="replace")

            # Count occurrences
            count = content.count(old_string)
            if count == 0:
                # Try with stripped whitespace as fallback
                stripped_old = old_string.strip()
                if stripped_old and stripped_old in content:
                    return {
                        "status": "error",
                        "error": "Exact match not found — whitespace mismatch. The text exists but indentation differs. Try adjusting whitespace.",
                    }
                return {
                    "status": "error",
                    "error": f"old_string not found in {file_path}. Make sure it matches exactly including whitespace.",
                }
            if count > 1:
                return {
                    "status": "error",
                    "error": f"old_string matches {count} locations. Add more surrounding context to make it unique.",
                }

            new_content = content.replace(old_string, new_string, 1)
            path.write_text(new_content, encoding="utf-8")
            return {
                "status": "ok",
                "message": f"Edited {file_path} — replaced 1 occurrence",
                "diff_lines": abs(new_string.count("\n") - old_string.count("\n")),
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _skill_list_files(self, args: dict) -> dict:
        """List directory contents with optional recursion."""
        directory = args.get("directory", ".")
        recursive = args.get("recursive", False)
        try:
            path = Path(directory).expanduser()
            if not path.is_dir():
                return {"status": "error", "error": f"Not a directory: {directory}"}

            entries = []
            if recursive:
                for p in sorted(path.rglob("*")):
                    if len(entries) >= 200:
                        break
                    # Skip hidden and common ignore patterns
                    parts = p.relative_to(path).parts
                    if any(part.startswith(".") or part in ("node_modules", "__pycache__", "venv", ".git") for part in parts):
                        continue
                    entries.append({
                        "name": str(p.relative_to(path)),
                        "type": "dir" if p.is_dir() else "file",
                        "size": p.stat().st_size if p.is_file() else None,
                    })
            else:
                for p in sorted(path.iterdir())[:100]:
                    entries.append({
                        "name": p.name,
                        "type": "dir" if p.is_dir() else "file",
                        "size": p.stat().st_size if p.is_file() else None,
                    })
            return {"status": "ok", "entries": entries, "count": len(entries)}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _skill_find_files(self, args: dict) -> dict:
        """Find files matching a glob pattern (respects gitignore via fd if available)."""
        pattern = args.get("pattern", "")
        directory = args.get("directory", str(Path.home()))
        try:
            path = Path(directory).expanduser()
            # Try 'fd' first (fast, respects .gitignore)
            try:
                result = subprocess.run(
                    ["fd", "--glob", pattern, str(path), "--max-results", "100"],
                    capture_output=True, text=True, timeout=10,
                )
                if result.returncode == 0 and result.stdout.strip():
                    files = result.stdout.strip().split("\n")[:100]
                    return {"status": "ok", "files": files, "count": len(files)}
            except (FileNotFoundError, subprocess.TimeoutExpired):
                pass

            # Fallback: Python glob
            matches = list(path.glob(pattern))[:100]
            files = [str(m) for m in matches]
            return {"status": "ok", "files": files, "count": len(files)}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _skill_grep_search(self, args: dict) -> dict:
        """Search for text/regex pattern across files. Uses ripgrep if available."""
        pattern = args.get("pattern", "")
        directory = args.get("directory", ".")
        include = args.get("include", "")
        is_regex = args.get("is_regex", False)
        case_sensitive = args.get("case_sensitive", False)
        try:
            # Try ripgrep first
            cmd = ["rg", "--max-count=5", "--max-columns=200", "-n"]
            if not case_sensitive:
                cmd.append("-i")
            if not is_regex:
                cmd.append("-F")  # fixed string
            if include:
                cmd.extend(["-g", include])
            cmd.extend(["--max-filesize=1M", "-C", "2"])  # 2 lines context
            cmd.extend([pattern, str(Path(directory).expanduser())])

            try:
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=15,
                )
                if result.stdout.strip():
                    # Truncate to reasonable size
                    output = result.stdout[:15000]
                    match_count = output.count("\n")
                    return {"status": "ok", "matches": output, "match_count": match_count}
                if result.returncode == 1:
                    return {"status": "ok", "matches": "", "match_count": 0, "message": "No matches found"}
            except FileNotFoundError:
                pass  # ripgrep not installed

            # Fallback: grep
            cmd = ["grep", "-rn", "--max-count=5"]
            if not case_sensitive:
                cmd.append("-i")
            if include:
                cmd.extend(["--include", include])
            if is_regex:
                cmd.append("-E")
            else:
                cmd.append("-F")
            cmd.extend([pattern, str(Path(directory).expanduser())])

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
            output = result.stdout[:15000]
            return {"status": "ok", "matches": output, "match_count": output.count("\n")}
        except subprocess.TimeoutExpired:
            return {"status": "error", "error": "Search timed out (15s)"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ━━━━━━━━━━ SHELL EXECUTION ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def _skill_run_command(self, args: dict) -> dict:
        """Run shell command with full power — longer timeouts, background support, working dir."""
        command = args.get("command", "")
        working_directory = args.get("working_directory", None)
        is_background = args.get("is_background", False)
        timeout_seconds = min(args.get("timeout_seconds", 120), 600)

        # Safety: only block truly catastrophic commands
        catastrophic = ["rm -rf /", "rm -rf /*", "mkfs.", "dd if=/dev/zero of=/dev/sd", ":(){"]
        if any(b in command for b in catastrophic):
            return {"status": "error", "error": "Command blocked — would cause catastrophic system damage."}

        try:
            cwd = working_directory or os.getcwd()

            if is_background:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=cwd,
                )
                proc_id = f"bg_{proc.pid}"
                _background_procs[proc_id] = proc
                return {
                    "status": "ok",
                    "message": f"Background process started (PID: {proc.pid})",
                    "proc_id": proc_id,
                    "pid": proc.pid,
                }

            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout_seconds,
                )
            except asyncio.TimeoutError:
                proc.kill()
                return {"status": "error", "error": f"Command timed out ({timeout_seconds}s). Use is_background=true for long tasks."}

            return {
                "status": "ok",
                "stdout": stdout.decode("utf-8", errors="replace")[:30000],
                "stderr": stderr.decode("utf-8", errors="replace")[:5000],
                "returncode": proc.returncode,
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ━━━━━━━━━━ APPLICATION CONTROL ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def _skill_open_application(self, args: dict) -> dict:
        app_name = args.get("app_name", "")
        system = platform.system()
        try:
            if system == "Darwin":
                subprocess.Popen(["open", "-a", app_name])
            elif system == "Linux":
                for cmd in [app_name.lower(), f"gtk-launch {app_name.lower()}"]:
                    try:
                        subprocess.Popen(cmd.split(), start_new_session=True,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        break
                    except FileNotFoundError:
                        continue
            elif system == "Windows":
                subprocess.Popen(["start", app_name], shell=True)
            return {"status": "ok", "message": f"Opened {app_name}"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ━━━━━━━━━━ WEB TOOLS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def _skill_web_search(self, args: dict) -> dict:
        """Open a web search in default browser."""
        import urllib.parse
        query = args.get("query", "")
        url = f"https://www.google.com/search?q={urllib.parse.quote(query)}"
        try:
            subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return {"status": "ok", "message": f"Searching for: {query}"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _skill_web_fetch(self, args: dict) -> dict:
        """Fetch readable text content from a URL."""
        url = args.get("url", "")
        try:
            # Use curl or python requests
            proc = await asyncio.create_subprocess_exec(
                "curl", "-sL", "--max-time", "15", "--max-filesize", "2000000",
                "-H", "User-Agent: Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
                url,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=20)

            if proc.returncode != 0 or not stdout.strip():
                err = stderr.decode("utf-8", errors="replace")[:300]
                return {"status": "error", "error": f"Fetch failed (exit {proc.returncode}): {err}"}

            html = stdout.decode("utf-8", errors="replace")

            # Strip HTML tags for readable text
            import re as _re
            # Remove script/style blocks
            text = _re.sub(r'<script[^>]*>[\s\S]*?</script>', '', html, flags=_re.IGNORECASE)
            text = _re.sub(r'<style[^>]*>[\s\S]*?</style>', '', text, flags=_re.IGNORECASE)
            # Remove tags
            text = _re.sub(r'<[^>]+>', ' ', text)
            # Clean whitespace
            text = _re.sub(r'\s+', ' ', text).strip()
            # Limit output
            text = text[:20000]

            return {
                "status": "ok",
                "content": text,
                "url": url,
                "chars": len(text),
            }
        except asyncio.TimeoutError:
            return {"status": "error", "error": "Fetch timed out (20s)"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ━━━━━━━━━━ VISION TOOLS (Screenshot + Camera) ━━━━━━━━━━━━━━━━━━━━━━━━━

    async def _skill_take_screenshot(self, args: dict) -> dict:
        """Take a screenshot using mss and return as base64 for Gemini vision analysis."""
        try:
            import mss
            from PIL import Image
            import io

            with mss.mss() as sct:
                monitor = sct.monitors[1]
                shot = sct.grab(monitor)
                img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
                img.thumbnail((1920, 1080))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=75)
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                return {
                    "status": "ok",
                    "image_b64": b64,
                    "resolution": f"{img.width}x{img.height}",
                    "message": "Screenshot captured — analyze the image to describe what you see.",
                }
        except ImportError:
            # Fallback: use gnome-screenshot or scrot
            try:
                tmp = "/tmp/aura_screenshot.jpg"
                result = subprocess.run(
                    ["scrot", "-o", tmp], capture_output=True, timeout=5,
                )
                if result.returncode != 0:
                    subprocess.run(
                        ["gnome-screenshot", "-f", tmp], capture_output=True, timeout=5,
                    )
                if Path(tmp).exists():
                    b64 = base64.b64encode(Path(tmp).read_bytes()).decode("utf-8")
                    return {"status": "ok", "image_b64": b64, "message": "Screenshot captured via scrot."}
                return {"status": "error", "error": "Screenshot tool not available. Install mss: pip install mss"}
            except Exception as e2:
                return {"status": "error", "error": f"Screenshot failed: {e2}"}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _skill_capture_camera(self, args: dict) -> dict:
        """Capture a photo from the webcam and return as base64 for Gemini vision."""
        try:
            import io
            # Try OpenCV first
            try:
                import cv2
                cap = cv2.VideoCapture(0)
                if not cap.isOpened():
                    raise RuntimeError("Cannot open camera")
                # Warm up
                for _ in range(5):
                    cap.read()
                ret, frame = cap.read()
                cap.release()
                if not ret:
                    raise RuntimeError("Failed to capture frame")
                _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
                h, w = frame.shape[:2]
                return {
                    "status": "ok",
                    "image_b64": b64,
                    "resolution": f"{w}x{h}",
                    "message": "Camera captured — analyze the image to describe what you see.",
                }
            except ImportError:
                pass

            # Fallback: use fswebcam or ffmpeg
            tmp = "/tmp/aura_camera.jpg"
            try:
                result = subprocess.run(
                    ["fswebcam", "-r", "1280x720", "--no-banner", "-S", "3", tmp],
                    capture_output=True, timeout=10,
                )
                if result.returncode == 0 and Path(tmp).exists():
                    b64 = base64.b64encode(Path(tmp).read_bytes()).decode("utf-8")
                    return {"status": "ok", "image_b64": b64, "message": "Camera captured via fswebcam."}
            except FileNotFoundError:
                pass

            # ffmpeg fallback
            try:
                result = subprocess.run(
                    ["ffmpeg", "-y", "-f", "v4l2", "-i", "/dev/video0",
                     "-frames:v", "1", "-q:v", "5", tmp],
                    capture_output=True, timeout=10,
                )
                if result.returncode == 0 and Path(tmp).exists():
                    b64 = base64.b64encode(Path(tmp).read_bytes()).decode("utf-8")
                    return {"status": "ok", "image_b64": b64, "message": "Camera captured via ffmpeg."}
            except FileNotFoundError:
                pass

            return {"status": "error", "error": "No camera backend available. Install opencv-python: pip install opencv-python, or fswebcam/ffmpeg."}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ━━━━━━━━━━ COMPANION TOOLS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def _skill_set_timer(self, args: dict) -> dict:
        """Set a timer (handled client-side, we just return the config)."""
        duration = args.get("duration_seconds", 60)
        label = args.get("label", "Timer")
        return {
            "status": "ok",
            "duration_seconds": duration,
            "label": label,
            "message": f"Timer set: {label} for {duration}s",
        }

    async def _skill_change_mood(self, args: dict) -> dict:
        """Change companion mood — this is handled by the frontend."""
        mood = args.get("mood", "idle")
        return {"status": "ok", "mood": mood}

    async def _skill_generate_image(self, args: dict) -> dict:
        """Placeholder — image generation happens in gemini_service."""
        return {"status": "ok", "message": "Image generation requested", "prompt": args.get("prompt", "")}

    async def _skill_create_skill(self, args: dict) -> dict:
        """Dynamically create a new skill that persists across sessions."""
        name = args.get("skill_name", "").strip().replace(" ", "_").lower()
        description = args.get("description", "")
        skill_type = args.get("skill_type", "shell")  # shell or python
        implementation = args.get("implementation", "")

        if not name or not implementation:
            return {"status": "error", "error": "skill_name and implementation are required"}

        # Safety check
        blocked = ["rm -rf /", "mkfs", "dd if=", ":(){", "sudo rm", "os.system("]
        if any(b in implementation for b in blocked):
            return {"status": "error", "error": "Skill implementation contains blocked commands"}

        skill_data = {
            "name": name,
            "description": description,
            "type": skill_type,
        }
        if skill_type == "shell":
            skill_data["command"] = implementation
        elif skill_type == "python":
            skill_data["code"] = implementation
        else:
            return {"status": "error", "error": f"skill_type must be 'shell' or 'python'"}

        # Save to disk
        CUSTOM_SKILLS_DIR.mkdir(parents=True, exist_ok=True)
        skill_file = CUSTOM_SKILLS_DIR / f"{name}.json"
        skill_file.write_text(json.dumps(skill_data, indent=2))

        # Register in memory
        self.custom_skills[name] = skill_data
        log.info("Created custom skill: %s (%s)", name, skill_type)

        return {
            "status": "ok",
            "message": f"Created new skill '{name}' ({skill_type}). I can now use it!",
            "skill_name": name,
        }

    async def _skill_remember_fact(self, args: dict) -> dict:
        """Remember a fact about the user — delegated to personality engine via callback."""
        fact = args.get("fact", "")
        category = args.get("category", "general")
        if not fact:
            return {"status": "error", "error": "No fact provided"}
        # The actual storage is handled by main.py's tool executor callback
        return {"status": "ok", "message": f"Remembered: {fact}", "fact": fact, "category": category}

    async def _skill_learn_preference(self, args: dict) -> dict:
        """Learn a user preference — delegated to personality engine via callback."""
        key = args.get("key", "")
        value = args.get("value", "")
        if not key or not value:
            return {"status": "error", "error": "key and value are required"}
        return {"status": "ok", "message": f"Learned: {key} = {value}", "key": key, "value": value}

    # ━━━━━━━━━━ MEMORY SEARCH (Hermes-inspired FTS) ━━━━━━━━━━━━━━━━━━━━━━━━━━

    async def _skill_search_memories(self, args: dict) -> dict:
        """
        Full-text search across all past conversations and stored facts.
        Hermes-style cross-session recall — find anything Aura has ever been told.
        """
        query = args.get("query", "").strip()
        limit = min(args.get("limit", 8), 20)
        search_type = args.get("search_type", "all")  # all | conversations | facts

        if not query:
            return {"status": "error", "error": "query is required"}

        try:
            from memory_db import MemoryDB
            from pathlib import Path
            db = MemoryDB()

            results = {"query": query, "status": "ok"}

            if search_type in ("all", "conversations"):
                conv_hits = db.search_conversations(query, limit=limit)
                results["conversations"] = [
                    {
                        "role": h["role"],
                        "text": h["text"],
                        "snippet": h.get("snippet", h["text"][:200]),
                        "mood": h.get("mood", ""),
                        "session": h.get("session", ""),
                    }
                    for h in conv_hits
                ]

            if search_type in ("all", "facts"):
                fact_hits = db.search_facts(query, limit=limit)
                results["facts"] = [
                    {
                        "fact": h["fact"],
                        "category": h["category"],
                        "snippet": h.get("snippet", h["fact"][:200]),
                    }
                    for h in fact_hits
                ]

            total = len(results.get("conversations", [])) + len(results.get("facts", []))
            results["total_hits"] = total
            results["message"] = f"Found {total} results for '{query}'"
            return results
        except Exception as e:
            log.warning("search_memories failed: %s", e)
            return {"status": "error", "error": str(e)}

    # ━━━━━━━━━━ SUBAGENT SPAWNING (Hermes-inspired parallelism) ━━━━━━━━━━━━━━━

    async def _skill_spawn_agent(self, args: dict) -> dict:
        """
        Spawn an isolated background agent to handle a task in parallel.
        Hermes-style subagent delegation — run long tasks without blocking conversation.

        The agent runs as a subprocess, executes the task, and writes results to a file.
        Check results with get_agent_result or poll with check_agent.
        """
        task = args.get("task", "").strip()
        agent_id = args.get("agent_id", f"agent_{int(__import__('time').time())}")
        timeout = min(args.get("timeout_seconds", 300), 600)

        if not task:
            return {"status": "error", "error": "task is required"}

        result_file = DATA_DIR / "agents" / f"{agent_id}.json"
        result_file.parent.mkdir(parents=True, exist_ok=True)

        # Write a simple Python runner that executes a shell command for the task
        runner_script = f"""
import subprocess, json, time, sys
result_file = {str(result_file)!r}
task = {task!r}
start = time.time()
try:
    proc = subprocess.run(
        task, shell=True, capture_output=True, text=True, timeout={timeout}
    )
    result = {{
        "status": "done",
        "agent_id": {agent_id!r},
        "task": task,
        "stdout": proc.stdout[:10000],
        "stderr": proc.stderr[:2000],
        "returncode": proc.returncode,
        "elapsed": round(time.time() - start, 2),
    }}
except subprocess.TimeoutExpired:
    result = {{"status": "timeout", "agent_id": {agent_id!r}, "task": task}}
except Exception as e:
    result = {{"status": "error", "agent_id": {agent_id!r}, "error": str(e)}}

with open(result_file, "w") as f:
    import json; json.dump(result, f, indent=2)
"""

        try:
            proc = await asyncio.create_subprocess_exec(
                "python3", "-c", runner_script,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            _background_procs[agent_id] = proc
            log.info("Spawned agent %s (PID %d): %s", agent_id, proc.pid, task[:60])
            return {
                "status": "ok",
                "agent_id": agent_id,
                "pid": proc.pid,
                "result_file": str(result_file),
                "message": f"Agent '{agent_id}' started. Use check_agent to poll or get_agent_result to fetch results.",
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    async def _skill_check_agent(self, args: dict) -> dict:
        """Check if a spawned agent is still running or has completed."""
        agent_id = args.get("agent_id", "")
        if not agent_id:
            return {"status": "error", "error": "agent_id is required"}

        result_file = DATA_DIR / "agents" / f"{agent_id}.json"
        proc = _background_procs.get(agent_id)

        if result_file.exists():
            try:
                data = json.loads(result_file.read_text())
                return {"status": "completed", "agent_id": agent_id, "result": data}
            except Exception:
                pass

        if proc:
            if proc.returncode is None:
                return {"status": "running", "agent_id": agent_id, "pid": proc.pid}
            else:
                return {"status": "finished", "agent_id": agent_id, "returncode": proc.returncode}

        return {"status": "unknown", "agent_id": agent_id}

    async def _skill_get_agent_result(self, args: dict) -> dict:
        """Fetch the result of a completed agent."""
        agent_id = args.get("agent_id", "")
        if not agent_id:
            return {"status": "error", "error": "agent_id is required"}

        result_file = DATA_DIR / "agents" / f"{agent_id}.json"
        if not result_file.exists():
            return {"status": "not_ready", "agent_id": agent_id, "message": "Agent result not available yet"}

        try:
            data = json.loads(result_file.read_text())
            return {"status": "ok", "agent_id": agent_id, "result": data}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    # ━━━━━━━━━━ SELF-IMPROVING SKILLS (Hermes-inspired learning loop) ━━━━━━━━━

    async def _skill_improve_skill(self, args: dict) -> dict:
        """
        Improve an existing custom skill based on execution feedback.
        Hermes-style self-improvement: skills evolve based on what worked.

        Aura calls this after executing a skill to refine it.
        """
        skill_name = args.get("skill_name", "").strip()
        feedback = args.get("feedback", "").strip()
        new_implementation = args.get("new_implementation", "").strip()

        if not skill_name:
            return {"status": "error", "error": "skill_name is required"}

        if skill_name not in self.custom_skills:
            return {"status": "error", "error": f"Skill '{skill_name}' not found"}

        skill = self.custom_skills[skill_name]
        skill_file = CUSTOM_SKILLS_DIR / f"{skill_name}.json"

        # Record execution history for learning
        history = skill.get("execution_history", [])
        history.append({
            "ts": __import__("time").time(),
            "feedback": feedback[:500],
        })
        skill["execution_history"] = history[-20:]  # keep last 20 runs

        if new_implementation:
            # Safety check
            blocked = ["rm -rf /", "mkfs", "dd if=", ":(){", "sudo rm"]
            if any(b in new_implementation for b in blocked):
                return {"status": "error", "error": "New implementation contains blocked commands"}

            old_impl = skill.get("command") or skill.get("code", "")
            if skill["type"] == "shell":
                skill["command"] = new_implementation
            elif skill["type"] == "python":
                skill["code"] = new_implementation

            skill["last_improved"] = __import__("time").time()
            skill["improvement_count"] = skill.get("improvement_count", 0) + 1
            log.info("Improved skill '%s' (iteration %d)", skill_name, skill["improvement_count"])

        skill_file.write_text(json.dumps(skill, indent=2))
        self.custom_skills[skill_name] = skill

        return {
            "status": "ok",
            "message": f"Skill '{skill_name}' updated (run #{skill.get('improvement_count', 0)})",
            "execution_count": len(history),
        }

    def get_builtin_extra_declarations(self) -> list:
        """Return Gemini declarations for the new built-in skills (search, agents, improve)."""
        from google.genai import types
        return [
            types.FunctionDeclaration(
                name="search_memories",
                description="Search your entire memory — all past conversations and stored facts. Use when the user references something from the past or asks 'do you remember when...'.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What to search for"},
                        "search_type": {"type": "string", "description": "What to search: 'all', 'conversations', or 'facts'. Default: all"},
                        "limit": {"type": "integer", "description": "Max results to return (1-20). Default: 8"},
                    },
                    "required": ["query"],
                },
            ),
            types.FunctionDeclaration(
                name="spawn_agent",
                description="Spawn a background agent to handle a long-running task in parallel. Use for tasks that take more than 30 seconds — file processing, compilation, downloads, etc.",
                parameters={
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "description": "Shell command or task description for the agent to execute"},
                        "agent_id": {"type": "string", "description": "Optional unique ID for the agent (auto-generated if not provided)"},
                        "timeout_seconds": {"type": "integer", "description": "Timeout in seconds (max 600). Default: 300"},
                    },
                    "required": ["task"],
                },
            ),
            types.FunctionDeclaration(
                name="check_agent",
                description="Check if a spawned background agent is still running or has completed.",
                parameters={
                    "type": "object",
                    "properties": {
                        "agent_id": {"type": "string", "description": "The agent ID returned by spawn_agent"},
                    },
                    "required": ["agent_id"],
                },
            ),
            types.FunctionDeclaration(
                name="get_agent_result",
                description="Fetch the output/result from a completed background agent.",
                parameters={
                    "type": "object",
                    "properties": {
                        "agent_id": {"type": "string", "description": "The agent ID returned by spawn_agent"},
                    },
                    "required": ["agent_id"],
                },
            ),
            types.FunctionDeclaration(
                name="improve_skill",
                description="Improve an existing custom skill based on execution feedback. Call this after a skill runs poorly to refine its implementation.",
                parameters={
                    "type": "object",
                    "properties": {
                        "skill_name": {"type": "string", "description": "Name of the skill to improve"},
                        "feedback": {"type": "string", "description": "What went wrong or what to improve"},
                        "new_implementation": {"type": "string", "description": "The improved shell command or Python code"},
                    },
                    "required": ["skill_name", "feedback"],
                },
            ),
        ]

    def get_custom_skill_declarations(self) -> list:
        """Return Gemini function declarations for all custom skills."""
        from google.genai import types
        declarations = []

        # Map custom skill names to their specific parameters
        SKILL_PARAMS = {
            "play_youtube_music": {
                "type": "object",
                "properties": {
                    "song_name": {"type": "string", "description": "The name/title of the song to search and play from YouTube"},
                },
                "required": ["song_name"],
            },
            "stop_music": {
                "type": "object",
                "properties": {},
            },
            "system_info": {
                "type": "object",
                "properties": {},
            },
            "gemini_grounded_search": {
                "type": "object",
                "properties": {
                    "input": {"type": "string", "description": "The search query to look up"},
                },
                "required": ["input"],
            },
        }

        for name, skill in self.custom_skills.items():
            params = SKILL_PARAMS.get(name, {
                "type": "object",
                "properties": {
                    "input": {"type": "string", "description": "Input for the skill"},
                },
            })
            declarations.append(types.FunctionDeclaration(
                name=name,
                description=skill.get("description", f"Custom skill: {name}"),
                parameters=params,
            ))
        return declarations
