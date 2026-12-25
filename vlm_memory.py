"""Ebbinghaus memory consolidation, semantic graph tracking, and contradiction detection
for TabunKoko + Julietta VLM, powered by ``hakua-memory`` (optional dependency).

Responsibilities:
- Persist UI action demonstrations (intent, action, key, normalized coordinates, outcome)
  in ``hakua_memory.CompositeMemory`` (SQLite Ebbinghaus store + semantic graph).
- Detect contradictions against consolidated memories (``action_conflict``,
  ``key_conflict``, ``spatial_conflict``) so accidental misclicks do not overwrite
  strongly reinforced policies, while repeated user corrections supersede old habits.
- Run Ebbinghaus sleep-cycle consolidation (``CompositeMemory.sleep()``) periodically
  and on shutdown.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time

try:
    from hakua_memory import CompositeMemory
    HAKUA_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    CompositeMemory = None
    HAKUA_AVAILABLE = False

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MEMORY_DIR = os.path.join(HERE, ".hakua_memory")


def _norm_intent(text: str) -> str:
    return "".join((text or "").strip().lower().split())


def _claim_id(prefix: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return f"{prefix}-{digest}"


class HakuaVLMMemory:
    """Memory consolidation & contradiction detector bridging ``hakua-memory`` and ``Julietta VLM``."""

    SPATIAL_CONFLICT_DIST = 0.35

    def __init__(self, store_dir: str | Path = DEFAULT_MEMORY_DIR, consolidate_every: int = 20):
        self.store_dir = Path(store_dir)
        self.consolidate_every = max(1, int(consolidate_every))
        self._lock = threading.Lock()
        self._memory = None
        self._obs_count = 0
        self._contradictions: list[dict] = []
        # Fast in-process index mirrored from/to hakua-memory for low-latency contradiction checks:
        # norm_intent -> list of {"action", "key", "xy", "count", "ts"}
        self._policy_index: dict[str, list[dict]] = defaultdict(list)

        if HAKUA_AVAILABLE:
            try:
                self.store_dir.mkdir(parents=True, exist_ok=True)
                self._memory = CompositeMemory(self.store_dir)
            except Exception:
                self._memory = None

    @property
    def available(self) -> bool:
        return self._memory is not None

    def close(self):
        with self._lock:
            if self._memory is not None:
                try:
                    self._memory.sleep()
                except Exception:
                    pass
                try:
                    self._memory.close()
                except Exception:
                    pass
                self._memory = None

    def check_contradiction(
        self,
        intent: str,
        action: str,
        key_name: str = "none",
        xy_norm: tuple[float, float] = (0.5, 0.5),
    ) -> dict | None:
        """Compare a candidate ``(intent -> action, key, xy)`` against prior memories.

        Returns a contradiction dict if a conflict is found, else ``None``.
        """
        ni = _norm_intent(intent)
        if not ni:
            return None
        with self._lock:
            entries = list(self._policy_index.get(ni, ()))
        if not entries:
            return None

        # Strongest previously established entry for this intent
        dominant = max(entries, key=lambda e: (e["count"], e["ts"]))
        kind = None
        if dominant["action"] != action:
            kind = "action_conflict"
        elif action in ("hotkey", "key_press") and dominant["key"] != key_name:
            kind = "key_conflict"
        elif action in ("click", "double_click", "right_click"):
            dist = math.hypot(float(xy_norm[0]) - dominant["xy"][0], float(xy_norm[1]) - dominant["xy"][1])
            if dist > self.SPATIAL_CONFLICT_DIST:
                kind = "spatial_conflict"

        if kind is None:
            return None

        # Check how many times the new candidate has been observed so far.
        new_count = sum(
            e["count"] for e in entries
            if e["action"] == action and e["key"] == key_name
        ) + 1
        resolution = "supersede" if new_count >= dominant["count"] else "downweight"
        return {
            "kind": kind,
            "intent": intent,
            "previous": {
                "action": dominant["action"],
                "key": dominant["key"],
                "xy": dominant["xy"],
                "count": dominant["count"],
            },
            "current": {
                "action": action,
                "key": key_name,
                "xy": (round(float(xy_norm[0]), 3), round(float(xy_norm[1]), 3)),
                "count": new_count,
            },
            "resolution": resolution,
        }

    def record_action(
        self,
        intent: str,
        action: str,
        *,
        key_name: str = "none",
        xy_norm: tuple[float, float] = (0.5, 0.5),
        ok: bool = True,
    ) -> dict:
        """Store an action episode in Ebbinghaus memory + semantic graph and detect contradictions.

        Returns ``{"contradiction": dict | None, "recommended_train_steps": int, "consolidated": bool}``.
        """
        ni = _norm_intent(intent)
        xy = (round(float(xy_norm[0]), 3), round(float(xy_norm[1]), 3))
        contradiction = self.check_contradiction(intent, action, key_name=key_name, xy_norm=xy) if ok else None

        now = time.time()
        with self._lock:
            if ni and ok:
                bucket = self._policy_index[ni]
                matched = None
                for e in bucket:
                    same_xy = math.hypot(e["xy"][0] - xy[0], e["xy"][1] - xy[1]) <= self.SPATIAL_CONFLICT_DIST
                    if e["action"] == action and e["key"] == key_name and (action not in ("click", "double_click", "right_click") or same_xy):
                        matched = e
                        break
                if matched is not None:
                    matched["count"] += 1
                    matched["ts"] = now
                    matched["xy"] = (round((matched["xy"][0] + xy[0]) * 0.5, 3), round((matched["xy"][1] + xy[1]) * 0.5, 3))
                else:
                    bucket.append({"action": action, "key": key_name, "xy": xy, "count": 1, "ts": now})

            if contradiction is not None:
                self._contradictions.append({**contradiction, "ts": round(now, 3)})
                if len(self._contradictions) > 100:
                    self._contradictions = self._contradictions[-100:]

            self._obs_count += 1
            should_sleep = (self._obs_count % self.consolidate_every) == 0

            if self._memory is not None:
                payload = json.dumps({
                    "intent": intent,
                    "action": action,
                    "key": key_name,
                    "xy": xy,
                    "ok": bool(ok),
                    "contradiction": contradiction["kind"] if contradiction else None,
                }, ensure_ascii=False)
                tags = ["tabunkoko", f"action:{action}"]
                if key_name and key_name != "none":
                    tags.append(f"key:{key_name}")
                if ni:
                    tags.append(f"intent:{ni[:24]}")
                if contradiction is not None:
                    tags.append("contradiction")
                    tags.append(f"conflict:{contradiction['kind']}")
                salience = 0.90 if contradiction else (0.80 if ok else 0.35)
                valence = -0.4 if (not ok or contradiction) else 0.4
                try:
                    self._memory.remember(
                        f"UI操作 [{intent}] -> {action} (key={key_name}, xy={xy}) | {payload}",
                        tags=tags,
                        salience=salience,
                        valence=valence,
                        source="tabunkoko-vlm",
                        memory_type="episodic",
                    )
                    if ni:
                        node_id = _claim_id("act", f"{ni}:{action}:{key_name}")
                        self._memory.add_node({
                            "node_id": node_id,
                            "node_type": "Claim",
                            "label": f"{intent[:32]} -> {action}",
                            "summary": f"Intent '{intent}' maps to {action} (key={key_name}, xy={xy}).",
                            "status": "contested" if contradiction else "asserted",
                            "authority": "user",
                            "confidence": 0.55 if contradiction else 0.90,
                            "salience": salience,
                            "evidence": [],
                        })
                except Exception:
                    pass

        consolidated = False
        if should_sleep:
            self.consolidate()
            consolidated = True

        # Modulate Julietta VLM online training intensity based on contradiction analysis:
        # - downweight: single conflicting observation -> 1 gentle step (protects consolidated weights)
        # - supersede: repeated user correction -> 4 steps (adapts quickly to new workflow)
        # - normal: 2 steps
        if not ok:
            rec_steps = 0
        elif contradiction is not None:
            rec_steps = 1 if contradiction["resolution"] == "downweight" else 4
        else:
            rec_steps = 2

        return {
            "contradiction": contradiction,
            "recommended_train_steps": rec_steps,
            "consolidated": consolidated,
        }

    def recall_intent(self, intent: str, top_k: int = 5) -> list[dict]:
        """Recall Ebbinghaus-scored past memories for ``intent``."""
        if not intent:
            return []
        with self._lock:
            if self._memory is None:
                return []
            try:
                return self._memory.recall(intent, top_k=top_k) or []
            except Exception:
                return []

    def consolidate(self) -> dict:
        """Run Ebbinghaus sleep-cycle consolidation (rehearsal, decay, archival)."""
        with self._lock:
            if self._memory is None:
                return {"available": False, "observations": self._obs_count, "contradictions": len(self._contradictions)}
            try:
                report = self._memory.sleep() or {}
            except Exception as exc:
                report = {"error": str(exc)}
            return {
                "available": True,
                "observations": self._obs_count,
                "contradictions": len(self._contradictions),
                "sleep": report,
            }

    def stats(self) -> dict:
        with self._lock:
            base = {
                "available": self._memory is not None,
                "observations": self._obs_count,
                "tracked_intents": len(self._policy_index),
                "contradictions": len(self._contradictions),
                "recent_contradictions": list(self._contradictions[-5:]),
            }
            if self._memory is not None:
                try:
                    base["hakua_stats"] = self._memory.stats()
                except Exception:
                    pass
            return base
