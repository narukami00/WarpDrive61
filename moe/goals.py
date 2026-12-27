"""Persistent Autonomous Goal, Milestone Map, Knowledge Notebook & Cycle Journal.

Stored atomically per Work session as <session_home>/goal.json so multi-hour and
multi-day autonomous runs survive context rotations, crashes, and restarts cleanly.
"""

import json
import os
import re
import tempfile
import time
import uuid
import hashlib
from copy import deepcopy
from pathlib import Path

VALID_KINDS = ("auto", "code", "research", "hybrid")
VALID_STATUSES = ("idle", "running", "paused", "completed", "stopped", "blocked", "error")
VALID_MILESTONE_STATUSES = ("pending", "in_progress", "done", "blocked", "skipped")


def default_budget(overrides=None):
    b = dict(overrides or {})

    def clamp_int(key, default, lo, hi):
        raw = b.get(key, default)
        try:
            val = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid integer for {key}") from exc
        if not lo <= val <= hi:
            raise ValueError(f"{key} must be between {lo} and {hi}")
        return val

    policy = str(b.get("commandPolicy", "allow_all")).strip().lower()
    if policy not in ("ask", "allow_all"):
        raise ValueError("commandPolicy must be 'ask' or 'allow_all'")

    budget_tok = str(b.get("budget", "512")).strip()
    if budget_tok not in ("off", "adaptive", "128", "256", "512", "1024", "2048", "4096"):
        raise ValueError("Invalid reasoning budget")

    return {
        "maxCycles": clamp_int("maxCycles", 50, 0, 1000),
        "maxHours": clamp_int("maxHours", 24, 0, 168),
        "cycleSteps": clamp_int("cycleSteps", 36, 4, 48),
        "cycleMinutes": clamp_int("cycleMinutes", 45, 1, 180),
        "cycleTokens": clamp_int("cycleTokens", 12288, 512, 32768),
        "budget": budget_tok,
        "cooldownSeconds": clamp_int("cooldownSeconds", 5, 0, 300),
        "freshContextEvery": clamp_int("freshContextEvery", 8, 1, 20),
        "commandPolicy": policy,
        "independentReview": b.get("independentReview") is True,
        "autoApplyMilestone": bool(b.get("autoApplyMilestone", False)) and b.get("independentReview") is not True,
        "webSearch": bool(b.get("webSearch", True)),
        "dynamicTest": bool(b.get("dynamicTest", True)),
        "visionReview": b.get("visionReview") is True,
        "allowCommands": bool(b.get("allowCommands", True)),
        "projectRules": bool(b.get("projectRules", True)),
    }


def _atomic_write(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf8")
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        os.write(fd, raw)
        os.close(fd)
        fd = -1
        os.replace(tmp, path)
    finally:
        if fd >= 0:
            os.close(fd)
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _slug_id(prefix, existing, index):
    cand = f"{prefix}{index}"
    while cand in existing:
        index += 1
        cand = f"{prefix}{index}"
    return cand


def _clean_text(val, limit=2000):
    return str(val or "").strip()[:limit]


def validate_graph(milestones):
    graph = {m["id"]: m for m in milestones}
    if len(graph) != len(milestones):
        raise ValueError("Duplicate milestone ID")
    visiting, visited = set(), set()

    def visit(mid):
        if mid in visiting:
            raise ValueError(f"Cyclic dependency at {mid}")
        if mid not in graph:
            raise ValueError(f"Unknown prerequisite {mid}")
        if mid in visited:
            return
        visiting.add(mid)
        m = graph[mid]
        for dep in m.get("dependsOn", []):
            visit(dep)
            if (m["status"] in ("done", "in_progress", "skipped")
                    and graph[dep]["status"] not in ("done", "skipped")):
                raise ValueError(f"Complete prerequisite {dep} before {mid}")
        visiting.remove(mid)
        visited.add(mid)

    for mid in graph:
        visit(mid)


class GoalStore:
    """Manages one Work project's autonomous Goal, Milestone Map & Research Notebook."""

    def __init__(self, session_home: Path):
        self.home = Path(session_home)
        self.path = self.home / "goal.json"
        self.data = None
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf8"))
                if isinstance(loaded, dict) and loaded.get("id"):
                    self.data = loaded
                    try:
                        validate_graph(loaded.get("milestones", []))
                    except ValueError as exc:
                        loaded.update(status="blocked", statusNote=f"Repair milestone dependencies: {exc}")
                        self.save()
                    # Crash recovery: never silently resume a previously running loop
                    if self.data.get("status") == "running":
                        self.data["status"] = "paused"
                        self.data["statusNote"] = (
                            "Paused automatically after server restart. Click Resume to continue."
                        )
                        self.save()
            except (OSError, ValueError):
                self.data = None

    def save(self):
        if self.data is None:
            if self.path.exists():
                try:
                    self.path.unlink()
                except OSError:
                    pass
            return
        self.data["updatedAt"] = time.time()
        _atomic_write(self.path, self.data)

    def exists(self):
        return self.data is not None

    def clear(self):
        self.data = None
        self.save()

    def create(self, body: dict):
        objective = _clean_text(body.get("objective", ""), 8000)
        if not objective:
            raise ValueError("Enter an overarching goal objective.")
        title = _clean_text(body.get("title", ""), 140)
        if not title:
            first_line = objective.splitlines()[0].strip()
            title = (first_line[:76] + "…") if len(first_line) > 78 else first_line
        kind = str(body.get("kind", "auto")).strip().lower()
        if kind not in VALID_KINDS:
            raise ValueError(f"Invalid goal kind: {kind}")

        budget = default_budget(body["budget"] if isinstance(body.get("budget"), dict) else body)
        now = time.time()

        raw_criteria = body.get("criteria") or []
        if isinstance(raw_criteria, str):
            raw_criteria = [ln.strip("-*• \t") for ln in raw_criteria.splitlines() if ln.strip()]
        criteria = []
        for idx, item in enumerate(raw_criteria[:20], 1):
            text = _clean_text(item.get("text") if isinstance(item, dict) else item, 300)
            if text:
                criteria.append(
                    {
                        "id": f"C{idx}",
                        "text": text,
                        "verified": bool(item.get("verified")) if isinstance(item, dict) else False,
                        "evidence": _clean_text(item.get("evidence", ""), 400) if isinstance(item, dict) else "",
                    }
                )

        raw_ms = body.get("milestones") or []
        milestones = []
        used_ids = set()
        for idx, item in enumerate(raw_ms[:24], 1):
            if isinstance(item, str):
                item = {"title": item}
            if not isinstance(item, dict):
                continue
            mtitle = _clean_text(item.get("title", ""), 180)
            if not mtitle:
                continue
            mid = _clean_text(item.get("id", ""), 24)
            if not mid or not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", mid) or mid in used_ids:
                mid = _slug_id("M", used_ids, idx)
            used_ids.add(mid)
            deps = [
                str(d).strip()
                for d in (item.get("dependsOn") or [])
                if isinstance(d, str) and d.strip()
            ][:8]
            milestones.append(
                {
                    "id": mid,
                    "title": mtitle,
                    "details": _clean_text(item.get("details", ""), 1000),
                    "status": "pending",
                    "dependsOn": deps,
                    "notes": "",
                    "artifacts": [],
                    "updatedAt": now,
                }
            )

        validate_graph(milestones)
        self.data = {
            "id": uuid.uuid4().hex[:16],
            "title": title,
            "objective": objective,
            "kind": kind,
            "status": "idle",
            "statusNote": "",
            "finalSummary": "",
            "criteria": criteria,
            "milestones": milestones,
            "knowledge": [],
            "directives": [],
            "journal": [],
            "budget": budget,
            "stats": {
                "cyclesRun": 0,
                "cyclesSinceReset": 0,
                "graceUsed": False,
                "totalSeconds": 0.0,
                "totalTools": 0,
                "consecutiveFailures": 0,
                "noProgressStreak": 0,
                "startedAt": now,
                "lastCycleAt": 0.0,
            },
            "createdAt": now,
            "updatedAt": now,
        }
        self.save()
        return self.public()

    def invalidate(self, reason):
        g = self.data
        for c in g["criteria"]:
            if c.get("verified"):
                c.update(verified=False, evidence="")
        g.pop("_reviewSummary", None)
        g.pop("_verifiedDraft", None)
        g["finalSummary"] = ""
        if g["status"] == "completed":
            g["status"] = "paused"
        g["statusNote"] = reason

    def record_visual(self, report, *, native_vision=False):
        """Persist only a successful browser result from the tool, never builder claims."""
        if not self.data or not self.data["budget"].get("visionReview"):
            return
        if not isinstance(report, dict) or report.get("errors") or report.get("error"):
            return
        text = report.get("critique")
        if not report.get("renderRevision") or not report.get("screenshot"):
            return
        if not text:
            if not native_vision:
                return
            lbl = report.get("label") or report.get("entry") or "render"
            vp = (report.get("visual") or {}).get("viewport") or []
            vp_s = f"{vp[0]}x{vp[1]}" if len(vp) == 2 else ""
            caps = [str(c.get("label") or "") for c in (report.get("captures") or [])[:4] if c.get("label")]
            text = f"Native vision capture ({lbl}{' ' + vp_s if vp_s else ''})" + (
                f" · views: {', '.join(caps)}" if caps else ""
            )
        item = dict(revision=report["renderRevision"], entry=report.get("entry"),
                    viewport=(report.get("visual") or {}).get("viewport"),
                    file=report["screenshot"], observation=str(text)[:1000],
                    captures=[{"label":str(shot.get("label", ""))[:60],
                               "file":str(shot.get("file", ""))[:80],
                               "diffPct":(shot.get("pixels") or {}).get("diffPct")}
                              for shot in report.get("captures", [])[:4]],
                    actions=[str(a)[:84] for a in report.get("actions", [])[:12]],
                    warnings=[str(w)[:150] for w in report.get("visualFlags", [])[:4]])
        self.data["visualReviews"] = (self.data.get("visualReviews", []) + [item])[-10:]
        self.save()

    def current_visual(self):
        if not self.data["budget"].get("visionReview"):
            return []
        from webcheck import render_revision
        revision = render_revision(self.home / "draft")
        return [r for r in self.data.get("visualReviews", []) if r["revision"] == revision]

    def visual_blockers(self):
        if not self.data["budget"].get("visionReview"):
            return []
        views = self.current_visual()
        if not views:
            return ["Run browser_check with a working vision critic on the current files. Address findings before finishing."]
        # Require both breakpoints only when the goal explicitly asks for both.
        spec = " ".join([self.data["objective"], *(c["text"] for c in self.data["criteria"])]).lower()
        if re.search(r"\bdesktop\b", spec) and re.search(r"\b(mobile|phone)\b", spec):
            missing = {"mobile", "desktop"}
            for view in views:
                vp = view.get("viewport")
                if vp and vp[0] <= 540:
                    missing.discard("mobile")
                elif vp and vp[0] >= 960:
                    missing.discard("desktop")
            if missing:
                return ["Fresh browser_check needed for viewport " + ", ".join(sorted(missing)) + " after the latest edit."]
        return []

    def review_views(self):
        """Keep the latest viewport of each size plus recent distinct test results."""
        views = self.current_visual()
        latest = {tuple(v.get("viewport") or []): v for v in views}
        ordered = list(reversed(list(latest.values()))) + views[::-1]
        unique = {}
        for view in ordered:
            unique.setdefault(view["file"], view)
        return list(unique.values())[:6]

    def draft_revision(self):
        folder = self.home / "draft"
        if not folder.is_dir():
            return None
        from projects import read, scan

        digest = hashlib.sha256()
        names, _ = scan(folder, True)
        for name in sorted(names):
            payload = read(folder, name)
            if payload is None:
                raise ValueError("Draft changed during verification")
            digest.update(name.encode("utf8") + b"\0")
            digest.update(hashlib.sha256(payload).digest())
        return digest.hexdigest()

    def check_evidence(self):
        if not self.data or not any(c["verified"] for c in self.data["criteria"]):
            return
        if self.data.get("_verifiedDraft") != self.draft_revision():
            self.invalidate("Draft changed. Verify criteria against the current files.")
            self.save()

    def acknowledge(self, delivered):
        if delivered:
            for d in self.data.get("directives", []):
                if d["id"] in delivered:
                    d["consumed"] = True
            self.save()

    def edit(self, body: dict):
        if not self.data:
            raise ValueError("No active goal to edit.")
        if "title" in body and _clean_text(body["title"], 140):
            self.data["title"] = _clean_text(body["title"], 140)
        if "objective" in body and _clean_text(body["objective"], 8000):
            objective = _clean_text(body["objective"], 8000)
            if objective != self.data["objective"]:
                self.invalidate("Objective changed. Recheck the acceptance criteria.")
                self.data["objective"] = objective
        if "kind" in body:
            k = str(body["kind"]).strip().lower()
            if k not in VALID_KINDS:
                raise ValueError("Invalid goal kind")
            if k != self.data["kind"]:
                self.invalidate("Goal kind changed. Recheck the acceptance criteria.")
            self.data["kind"] = k
        if "budget" in body and isinstance(body["budget"], dict):
            merged = {**self.data["budget"], **body["budget"]}
            self.data["budget"] = default_budget(merged)
        if "directive" in body:
            d = _clean_text(body["directive"], 1500)
            if d:
                self.invalidate("New directive. Recheck the acceptance criteria.")
                self.data.setdefault("directives", []).append(
                    {"id": uuid.uuid4().hex[:8], "text": d, "ts": time.time(), "consumed": False}
                )
        if "addMilestone" in body and isinstance(body["addMilestone"], dict):
            m = body["addMilestone"]
            mtitle = _clean_text(m.get("title", ""), 180)
            if not mtitle:
                raise ValueError("Milestone title required")
            existing = {x["id"] for x in self.data["milestones"]}
            mid = _slug_id("M", existing, len(self.data["milestones"]) + 1)
            deps = m.get("dependsOn") or []
            if not isinstance(deps, list) or any(d not in existing for d in deps):
                raise ValueError("Unknown milestone prerequisite")
            if self.data["status"] == "completed":
                self.invalidate("A new milestone requires verification.")
            self.data["milestones"].append(
                {
                    "id": mid,
                    "title": mtitle,
                    "details": _clean_text(m.get("details", ""), 1000),
                    "status": "pending",
                    "dependsOn": deps,
                    "notes": "",
                    "artifacts": [],
                    "updatedAt": time.time(),
                }
            )
        if "addCriterion" in body:
            ct = _clean_text(body["addCriterion"], 300)
            if ct:
                existing_c = {c["id"] for c in self.data["criteria"]}
                cid = _slug_id("C", existing_c, len(self.data["criteria"]) + 1)
                if self.data["status"] == "completed":
                    self.invalidate("A new criterion requires verification.")
                self.data["criteria"].append(
                    {"id": cid, "text": ct, "verified": False, "evidence": ""}
                )
        self.save()
        return self.public()

    def next_milestone(self):
        if not self.data:
            return None
        ms = self.data.get("milestones") or []
        by_id = {m["id"]: m for m in ms}
        for m in ms:
            if m["status"] == "in_progress" and all(
                by_id.get(d, {}).get("status") in ("done", "skipped")
                for d in m.get("dependsOn", [])
            ):
                return m
        for m in ms:
            if m["status"] != "pending":
                continue
            deps = m.get("dependsOn") or []
            if all(
                by_id.get(d, {}).get("status") in ("done", "skipped")
                for d in deps
            ):
                return m
        return None

    def handle_map_op(self, body: dict, draft_failures=None, *, reviewed=False):
        if not self.data:
            raise ValueError("No active goal in this session.")
        action = str(body.get("action", "get")).strip().lower()
        now = time.time()

        if action == "get":
            return {
                "ok": True,
                "goal": self.public(),
                "nextMilestone": self.next_milestone(),
            }

        if action == "set_plan":
            raw_ms = body.get("milestones")
            if raw_ms is not None:
                if not isinstance(raw_ms, list) or not raw_ms:
                    raise ValueError("milestones must be a non-empty list")
                replace = bool(body.get("replace", False))
                previous = deepcopy(self.data["milestones"])
                existing_by_id = {m["id"]: m for m in previous}
                new_list = [] if replace else previous
                used_ids = {m["id"] for m in new_list}
                for idx, item in enumerate(raw_ms[:24], 1):
                    if not isinstance(item, dict):
                        continue
                    title = _clean_text(item.get("title", ""), 180)
                    if not title:
                        continue
                    mid = _clean_text(item.get("id", ""), 24)
                    if not mid or not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", mid):
                        mid = _slug_id("M", used_ids, len(new_list) + idx)
                    if mid in used_ids and not replace:
                        # Update existing milestone metadata in place
                        prev = existing_by_id[mid]
                        prev["title"] = title
                        if "details" in item:
                            prev["details"] = _clean_text(item.get("details", ""), 1000)
                        if "dependsOn" in item and isinstance(item["dependsOn"], list):
                            prev["dependsOn"] = [str(d).strip() for d in item["dependsOn"] if str(d).strip()][:8]
                        prev["updatedAt"] = now
                        continue
                    if mid in used_ids:
                        mid = _slug_id("M", used_ids, len(new_list) + 1)
                    used_ids.add(mid)
                    prev_state = existing_by_id.get(mid, {}) if replace else {}
                    status = prev_state.get("status", "pending")
                    req_status = item.get("status")
                    # Never let set_plan bulk-mark new or pending milestones directly as "done";
                    # milestones must transition through update_milestone after real work.
                    if req_status in VALID_MILESTONE_STATUSES:
                        if req_status == "done" and status != "done":
                            status = "in_progress"
                        else:
                            status = req_status
                    new_list.append(
                        {
                            "id": mid,
                            "title": title,
                            "details": _clean_text(item.get("details", ""), 1000),
                            "status": status,
                            "dependsOn": [
                                str(d).strip()
                                for d in (item.get("dependsOn") or [])
                                if isinstance(d, str) and str(d).strip()
                            ][:8],
                            "notes": prev_state.get("notes", ""),
                            "artifacts": prev_state.get("artifacts", []),
                            "updatedAt": now,
                        }
                    )
                validate_graph(new_list[:30])
                if body.get("criteria") is not None and not isinstance(body["criteria"], list):
                    raise ValueError("criteria must be a list")
                self.data["milestones"] = new_list[:30]

            raw_crit = body.get("criteria")
            if raw_crit is not None:
                if not isinstance(raw_crit, list):
                    raise ValueError("criteria must be a list")

                def _norm_crit(s):
                    text = re.sub(r"^c\d+[:.\s\-–—]+", "", s.strip().casefold())
                    # Ignore formatting and verification boilerplate only on long criteria.
                    # Preserve order, signs, numeric thresholds, negation and qualifiers.
                    terms = re.findall(r"\w+|[<>=+%-]", text)
                    if len(terms) >= 9:
                        terms = [w for w in terms if w not in
                                 {"a","an","the","and","verify","verified","incl","including"}]
                    else:
                        return text.rstrip(" .")
                    return " ".join(terms)

                def _is_paraphrase(candidate, existing_list):
                    c_norm = _norm_crit(candidate)
                    c_nums = re.findall(r"\d+(?:\.\d+)?", candidate)
                    c_words = {
                        w for w in re.findall(r"[a-z]{3,}", candidate.casefold())
                        if w not in {"the","and","for","with","from","that","this","must","should","verify","verified","ensure","check","include","including","incl"}
                    }
                    for ex in existing_list:
                        if _norm_crit(ex) == c_norm:
                            return True
                        if len(c_words) >= 4:
                            e_nums = re.findall(r"\d+(?:\.\d+)?", ex)
                            if c_nums != e_nums:
                                continue
                            e_words = {
                                w for w in re.findall(r"[a-z]{3,}", ex.casefold())
                                if w not in {"the","and","for","with","from","that","this","must","should","verify","verified","ensure","check","include","including","incl"}
                            }
                            if not e_words:
                                continue
                            inter = len(c_words & e_words)
                            union = len(c_words | e_words)
                            overlap = inter / max(1, min(len(c_words), len(e_words)))
                            if (inter / max(1, union)) >= 0.68 or (overlap >= 0.85 and inter >= 4):
                                return True
                    return False

                existing_list = [c["text"] for c in self.data["criteria"]]
                used_c = {c["id"] for c in self.data["criteria"]}
                for item in raw_crit[:20]:
                    raw_t = _clean_text(item.get("text") if isinstance(item, dict) else item, 300)
                    text = re.sub(r"^C\d+[:.\s\-–—]+", "", raw_t).strip()
                    if not text or _is_paraphrase(text, existing_list):
                        continue
                    cid = _slug_id("C", used_c, len(self.data["criteria"]) + 1)
                    used_c.add(cid)
                    existing_list.append(text)
                    self.data["criteria"].append(
                        {"id": cid, "text": text, "verified": False, "evidence": ""}
                    )
            self.save()
            return {
                "ok": True,
                "summary": f"Plan updated: {len(self.data['milestones'])} milestones, {len(self.data['criteria'])} acceptance criteria.",
                "milestones": self.data["milestones"],
                "criteria": self.data["criteria"],
            }

        if action == "update_milestone":
            mid = _clean_text(body.get("id", ""), 24)
            target = next((m for m in self.data["milestones"] if m["id"] == mid), None)
            if not target:
                raise ValueError(f"Unknown milestone id: {mid}")
            status = body.get("status")
            if status is not None:
                if status not in VALID_MILESTONE_STATUSES:
                    raise ValueError(f"Invalid milestone status: {status}")
                validate_graph([dict(m, status=status) if m is target else m
                                for m in self.data["milestones"]])
                target["status"] = status
            if "notes" in body:
                target["notes"] = _clean_text(body.get("notes", ""), 1200)
            if "artifacts" in body and isinstance(body["artifacts"], list):
                arts = []
                for a in body["artifacts"][:16]:
                    s = _clean_text(a, 240).replace("\\", "/")
                    if s and s not in arts:
                        arts.append(s)
                target["artifacts"] = arts
            target["updatedAt"] = now
            self.save()
            return {
                "ok": True,
                "summary": f"Milestone {mid} ({target['title']}) -> {target['status']}",
                "milestone": target,
            }

        if action == "verify_criterion":
            self.check_evidence()
            raw_items = body.get("items")
            if raw_items is not None:
                if not isinstance(raw_items, list) or not 1 <= len(raw_items) <= 20:
                    raise ValueError("Provide 1 to 20 verification items")
                updated = []
                pending = {}
                for it in raw_items:
                    if not isinstance(it, dict):
                        raise ValueError("Invalid verification item")
                    cid = _clean_text(it.get("id", ""), 24)
                    target = next((c for c in self.data["criteria"] if c["id"] == cid), None)
                    if not target:
                        raise ValueError(f"Unknown criterion id: {cid}")
                    verified = it.get("verified", True)
                    if type(verified) is not bool:
                        raise ValueError("verified must be a boolean")
                    evidence = _clean_text(it.get("evidence", ""), 600)
                    if verified and not evidence:
                        raise ValueError(f"Provide concrete verification evidence for {cid}.")
                    if cid in pending:
                        raise ValueError(f"Duplicate verification for {cid}")
                    pending[cid] = (target, verified, evidence)
                    updated.append(f"{cid}:{'VERIFIED' if verified else 'unverified'}")
                self.data["_verifiedDraft"] = self.draft_revision()
                for target, verified, evidence in pending.values():
                    target.update(verified=verified, evidence=evidence)
                self.save()
                return {
                    "ok": True,
                    "summary": "Updated criteria: " + ", ".join(updated),
                    "criteria": self.data["criteria"],
                }
            cid = _clean_text(body.get("id", ""), 24)
            target = next((c for c in self.data["criteria"] if c["id"] == cid), None)
            if not target:
                raise ValueError(f"Unknown criterion id: {cid}")
            verified = body.get("verified", True)
            if type(verified) is not bool:
                raise ValueError("verified must be a boolean")
            evidence = _clean_text(body.get("evidence", ""), 600)
            if verified and not evidence:
                raise ValueError("Provide concrete verification evidence when marking a criterion verified.")
            self.data["_verifiedDraft"] = self.draft_revision()
            target["verified"] = verified
            target["evidence"] = evidence
            self.save()
            return {
                "ok": True,
                "summary": f"Criterion {cid} {'VERIFIED' if verified else 'unverified'}: {evidence[:140]}",
                "criterion": target,
            }

        if action == "finish_goal":
            self.check_evidence()
            validate_graph(self.data["milestones"])
            summary = _clean_text(body.get("summary", ""), 4000)
            if not summary:
                raise ValueError("Provide a final summary when finishing the goal.")
            unmet_ms = [
                f"{m['id']} ({m['title']}): {m['status']}"
                for m in self.data["milestones"]
                if m["status"] not in ("done", "skipped")
            ]
            unmet_c = [
                f"{c['id']} ({c['text']})"
                for c in self.data["criteria"]
                if not c.get("verified")
            ]
            blockers = []
            if any(not d.get("consumed") for d in self.data.get("directives", [])):
                blockers.append("Pending human directives. Address them and end the cycle before finishing.")
            if not self.data["milestones"]:
                blockers.append("Create and complete at least one milestone via goal_map(set_plan) first.")
            if unmet_ms:
                blockers.append("Incomplete milestones: " + "; ".join(unmet_ms[:8]))
            if unmet_c:
                blockers.append("Unverified acceptance criteria: " + "; ".join(unmet_c[:8]))
            blockers.extend(self.visual_blockers())
            if draft_failures:
                blockers.append("Draft verification failures: " + "; ".join(draft_failures[:5]))
            if blockers:
                return {
                    "ok": False,
                    "completed": False,
                    "error": "Cannot finish goal yet — resolve all verification gates first:\n- "
                    + "\n- ".join(blockers),
                }
            if self.data["budget"].get("independentReview") and not reviewed:
                if not self.data["criteria"]:
                    return {"ok": False, "completed": False, "error": "Add at least one acceptance criterion for review."}
                self.data["_reviewSummary"] = summary
                return {"ok": True, "completed": False, "summary": "Finish requested. End this turn now for independent review."}
            self.data["status"] = "completed"
            self.data["statusNote"] = "All milestones and acceptance criteria verified."
            self.data["finalSummary"] = summary
            self.save()
            return {
                "ok": True,
                "completed": True,
                "summary": "Goal marked COMPLETED. All milestones and criteria verified.",
            }

        raise ValueError(f"Unknown goal_map action: {action}")

    def handle_note_op(self, body: dict, draft_dir: Path = None):
        if not self.data:
            raise ValueError("No active goal in this session.")
        action = str(body.get("action", "list")).strip().lower()
        notes = self.data.setdefault("knowledge", [])

        if action == "add":
            topic = _clean_text(body.get("topic", ""), 140)
            summary = _clean_text(body.get("summary", ""), 2000)
            if not summary:
                raise ValueError("Supply summary for goal_note(add).")
            if not topic:
                topic = summary.splitlines()[0][:80].strip()
            source = _clean_text(body.get("source", ""), 400)
            tags = [
                _clean_text(t, 40).lower()
                for t in (body.get("tags") or [])
                if isinstance(t, str) and t.strip()
            ][:6]
            rec = {
                "id": f"N{len(notes) + 1}",
                "topic": topic,
                "summary": summary,
                "source": source,
                "tags": tags,
                "ts": time.time(),
            }
            notes.append(rec)
            if len(notes) > 200:
                self.data["knowledge"] = notes[-200:]
            self.save()
            return {
                "ok": True,
                "summary": f"Saved note {rec['id']} [{topic}] ({len(self.data['knowledge'])} total notes).",
                "note": rec,
            }

        if action == "search":
            q = _clean_text(body.get("query", ""), 200).lower()
            terms = [t for t in re.split(r"\s+", q) if t]
            scored = []
            for n in notes:
                hay = " ".join(
                    [n.get("topic", ""), n.get("summary", ""), n.get("source", ""), " ".join(n.get("tags") or [])]
                ).lower()
                hits = sum(1 for t in terms if t in hay) if terms else 1
                if hits:
                    scored.append((hits, n.get("ts", 0), n))
            scored.sort(key=lambda x: (-x[0], -x[1]))
            matches = [x[2] for x in scored[:12]]
            return {"ok": True, "count": len(matches), "notes": matches}

        if action == "list":
            return {
                "ok": True,
                "count": len(notes),
                "notes": [
                    {
                        "id": n["id"],
                        "topic": n["topic"],
                        "source": n.get("source", ""),
                        "tags": n.get("tags") or [],
                        "preview": n["summary"][:160],
                    }
                    for n in notes[-40:]
                ],
            }

        if action == "export_report":
            if draft_dir is None:
                raise ValueError("Draft directory unavailable")
            from projects import safe

            rel = _clean_text(body.get("path", "GOAL_REPORT.md"), 200) or "GOAL_REPORT.md"
            rel = rel.replace("\\", "/")
            while rel.startswith("./"):
                rel = rel[2:]
            if not rel.lower().endswith(".md"):
                rel += ".md"
            dest = safe(Path(draft_dir).resolve(), rel)
            md = self.render_markdown_report()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(md, encoding="utf8")
            return {
                "ok": True,
                "path": rel.replace("\\", "/"),
                "bytes": len(md.encode("utf8")),
                "summary": f"Exported structured report to {rel} ({len(md):,} chars).",
            }

        raise ValueError(f"Unknown goal_note action: {action}")

    def render_markdown_report(self):
        g = self.data
        lines = [
            f"# {g['title']}",
            "",
            f"- **Status:** {g['status']}",
            f"- **Mode:** {g['kind']}",
            f"- **Cycles completed:** {g['stats']['cyclesRun']}",
            f"- **Total runtime:** {round(g['stats']['totalSeconds'] / 60.0, 1)} min",
            "",
            "## Objective",
            "",
            g["objective"],
            "",
        ]
        if g.get("finalSummary"):
            lines += ["## Executive Summary", "", g["finalSummary"], ""]
        if g.get("milestones"):
            lines += ["## Milestone Map", ""]
            for m in g["milestones"]:
                icon = {"done": "[x]", "in_progress": "[-]", "blocked": "[!]", "skipped": "[~]"}.get(m["status"], "[ ]")
                deps = f" *(after {', '.join(m['dependsOn'])})*" if m.get("dependsOn") else ""
                lines.append(f"- {icon} **{m['id']}: {m['title']}**{deps}")
                if m.get("notes"):
                    lines.append(f"  - {m['notes']}")
                if m.get("artifacts"):
                    lines.append("  - Artifacts: " + ", ".join(f"`{a}`" for a in m["artifacts"]))
            lines.append("")
        if g.get("criteria"):
            lines += ["## Acceptance Criteria", ""]
            for c in g["criteria"]:
                mark = "[x]" if c.get("verified") else "[ ]"
                ev = f" — *{c['evidence']}*" if c.get("evidence") else ""
                lines.append(f"- {mark} **{c['id']}**: {c['text']}{ev}")
            lines.append("")
        if g.get("knowledge"):
            lines += ["## Research & Knowledge Notebook", ""]
            for n in g["knowledge"]:
                src = f" (Source: {n['source']})" if n.get("source") else ""
                lines.append(f"### {n['id']}: {n['topic']}{src}")
                lines.append("")
                lines.append(n["summary"])
                lines.append("")
        if g.get("journal"):
            lines += ["## Cycle Journal", ""]
            for j in g["journal"][-30:]:
                lines.append(
                    f"- **Cycle {j['cycle']}** ({j.get('outcome', 'done')}, {j.get('seconds', 0)}s, {j.get('tools', 0)} calls): {j.get('summary', '')}"
                )
            lines.append("")
        return "\n".join(lines)

    def build_cycle_prompt(
        self,
        cycle_num: int,
        files: list,
        changes: list,
        fresh_context: bool,
        *,
        grace_closeout: bool = False,
    ):
        g = self.data
        parts = [
            f"=== AUTONOMOUS GOAL LOOP · CYCLE {cycle_num}"
            + (" (VERIFICATION GRACE PERIOD)" if grace_closeout else "")
            + " ===",
            f"Goal Title: {g['title']}",
            f"Goal Kind: {g['kind']}",
            f"Overarching Objective:\n{g['objective']}",
        ]
        if grace_closeout:
            parts.append(
                "GRACE VERIFICATION & CLOSE-OUT CYCLE: You have reached the cycle limit, so this final grace cycle is reserved strictly for verification and close-out. Do NOT start new features or refactors. Run only final verification checks (run_test / browser_check / read_document), mark finished milestones done and verify remaining acceptance criteria with concrete evidence via goal_map, export GOAL_REPORT.md if needed, and call goal_map(action='finish_goal') once every gate is green (or report any remaining blocker clearly)."
            )
        if fresh_context:
            parts.append(
                "Note: This cycle starts with a fresh context window to keep memory sharp. Rely on the Goal Map, Knowledge Notebook, and workspace files below."
            )

        ms = g.get("milestones") or []
        if ms:
            lines = ["Current Milestone Map:"]
            for m in ms:
                deps = f" [dependsOn: {', '.join(m['dependsOn'])}]" if m.get("dependsOn") else ""
                note = f" — {m['notes'][:140]}" if m.get("notes") else ""
                lines.append(f"  - {m['id']} [{m['status']}] {m['title']}{deps}{note}")
            nxt = self.next_milestone()
            if nxt:
                lines.append(f"Recommended next focus: {nxt['id']} — {nxt['title']}")
                if nxt.get("details"):
                    lines.append(f"  Details: {nxt['details']}")
            parts.append("\n".join(lines))
        else:
            parts.append(
                "Inspect the project, then call goal_map(action='set_plan', milestones=[...]). "
                + ("Use the existing criteria IDs. Omit criteria to avoid duplicating them."
                   if g.get("criteria") else "Include a criteria array of verifiable acceptance checks.")
            )

        crit = g.get("criteria") or []
        if crit:
            clines = ["Acceptance Criteria:"]
            for c in crit:
                st = "VERIFIED" if c.get("verified") else "UNVERIFIED"
                ev = f" ({c['evidence'][:120]})" if c.get("evidence") else ""
                clines.append(f"  - {c['id']} [{st}] {c['text']}{ev}")
            parts.append("\n".join(clines))

        notes = g.get("knowledge") or []
        if notes:
            nlines = [f"Knowledge Notebook ({len(notes)} saved; showing recent):"]
            for n in notes[-8:]:
                src = f" [{n['source'][:80]}]" if n.get("source") else ""
                nlines.append(f"  - {n['id']} {n['topic']}{src}: {n['summary'][:200]}")
            parts.append("\n".join(nlines))

        journal = g.get("journal") or []
        if journal:
            jlines = ["Recent Cycles:"]
            for j in journal[-5:]:
                jlines.append(
                    f"  - Cycle {j['cycle']} [{j.get('outcome')}] ({j.get('tools', 0)} calls): {j.get('summary', '')[:200]}"
                )
            parts.append("\n".join(jlines))

        prior = [d for d in (g.get("directives") or []) if d.get("consumed")]
        if prior and fresh_context:
            parts.append("Recent human instructions still in effect unless superseded:\n" +
                         "\n".join("  - " + d["text"] for d in prior[-5:]))
        unconsumed = [d for d in (g.get("directives") or []) if not d.get("consumed")]
        if unconsumed:
            dlines = ["Human Directives (prioritize immediately). Address these and end this cycle. "
                      "Completion can be requested on the following cycle."]
            for d in unconsumed:
                dlines.append("  - " + d["text"])
            parts.append("\n".join(dlines))

        if files or changes:
            pending_paths = [c["path"] for c in changes[:20]]
            parts.append(
                f"Workspace snapshot: {len(files)} files"
                + (f" ({', '.join(files[:20])})" if files else "")
                + (f"; pending changes: {', '.join(pending_paths)}" if pending_paths else "")
            )

        if g["stats"].get("consecutiveFailures", 0) >= 2 or g["stats"].get("noProgressStreak", 0) >= 2:
            parts.append(
                "RECOVERY / STALL NOTICE: Recent cycles did not close a milestone or verify a criterion. Step back, re-read the exact failing lines from scratch instead of repeating micro-tweaks, remove temporary debug scripts, verify a clean minimal fix, and update goal_map promptly."
            )

        try:
            import director

            domain = director.classify_task(g["objective"], files)
            if domain in ("3d", "game", "svg", "web_ui"):
                parts.append(director.domain_build_guidance(domain))
                parts.append(director.visual_craft_rubric(domain))
        except Exception:
            pass

        parts.append(
            "Cycle Instructions:\n"
            "1. Make tangible, verified progress on the active milestone (mark it in_progress via goal_map when starting, done via update_milestone ONLY when genuinely complete and visually/functionally verified — never bulk-mark milestones done in set_plan).\n"
            "2. Save important research findings, citations, measurements, or architectural decisions with goal_note(action='add') so they persist across context resets.\n"
            "3. For visual/3D/game goals, inspect multi-angle and multi-location screenshots ruthlessly using the Art-Director Rubric above. Do NOT call finish_goal while surfaces look flat/untextured, models look like crude primitives, or joints/grounding are visibly broken.\n"
            "4. Verify code via run_test / run_command / browser_check; verify research via research_search / web_fetch / read_document. Mark criteria verified with concrete evidence via goal_map(action='verify_criterion').\n"
            "5. Call goal_map(action='finish_goal', summary=...) ONLY when EVERY milestone is genuinely done/skipped, EVERY acceptance criterion is verified, and visual quality is genuinely polished.\n"
            "6. End this cycle with a concise summary of what changed, what was verified, and what the next cycle should do."
        )
        return "\n\n".join(parts)

    def record_cycle(self, cycle_num, milestone_id, outcome, seconds, tools, summary, error="", progressed=True):
        if not self.data:
            return
        st = self.data["stats"]
        st["cyclesRun"] = cycle_num
        st["cyclesSinceReset"] = st.get("cyclesSinceReset", 0) + 1
        st["totalSeconds"] = round(st.get("totalSeconds", 0.0) + float(seconds or 0.0), 1)
        st["totalTools"] = st.get("totalTools", 0) + int(tools or 0)
        st["lastCycleAt"] = time.time()
        if outcome in ("error", "stopped") or error:
            st["consecutiveFailures"] = st.get("consecutiveFailures", 0) + 1
        else:
            st["consecutiveFailures"] = 0
        if progressed:
            st["noProgressStreak"] = 0
        else:
            st["noProgressStreak"] = st.get("noProgressStreak", 0) + 1
        entry = {
            "cycle": cycle_num,
            "milestoneId": milestone_id or "",
            "outcome": outcome,
            "seconds": round(float(seconds or 0.0), 1),
            "tools": int(tools or 0),
            "summary": _clean_text(summary or error or outcome, 500),
            "error": _clean_text(error, 300),
            "ts": time.time(),
        }
        journal = self.data.setdefault("journal", [])
        journal.append(entry)
        if len(journal) > 200:
            self.data["journal"] = journal[-200:]
        self.save()

    def public(self):
        if not self.data:
            return None
        g = dict(self.data)
        ms = g.get("milestones") or []
        crit = g.get("criteria") or []
        g["progress"] = {
            "milestonesDone": sum(1 for m in ms if m["status"] in ("done", "skipped")),
            "milestonesTotal": len(ms),
            "criteriaVerified": sum(1 for c in crit if c.get("verified")),
            "criteriaTotal": len(crit),
            "notesCount": len(g.get("knowledge") or []),
            "nextMilestoneId": (self.next_milestone() or {}).get("id", ""),
        }
        return g
