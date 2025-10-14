import json
import re
from typing import Any, Dict, List, Optional

from drivevlm.prompts import ACTION_TOKENS


def _try_load(obj_str: str) -> Optional[Dict[str, Any]]:
    try:
        parsed = json.loads(obj_str)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def _extract_json_candidates(text: str) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []

    # 1) Code-fenced blocks
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", text):
        block = m.group(1).strip()
        loaded = _try_load(block)
        if loaded is not None:
            candidates.append(loaded)

    # 2) Minimal brace matches (lazy) across the text
    for m in re.finditer(r"\{[\s\S]*?\}", text):
        block = m.group(0)
        loaded = _try_load(block)
        if loaded is not None:
            candidates.append(loaded)

    return candidates


def parse_planning_json(text: str) -> Dict[str, Any]:
    candidates = _extract_json_candidates(text)
    data: Dict[str, Any] = {"raw": text}
    # Prefer candidate that contains 'planning'
    for c in candidates:
        if isinstance(c, dict) and "planning" in c:
            data = c
            break
    else:
        if candidates:
            data = candidates[-1]

    if isinstance(data, dict) and "planning" in data:
        planning = data.get("planning", {})
        meta_actions = planning.get("meta_actions", []) if isinstance(planning, dict) else []
        decisions = planning.get("decisions", "") if isinstance(planning, dict) else ""
    else:
        planning = {}
        meta_actions = []
        decisions = ""
        # Fallback regex extraction from raw text
        plan_block = re.search(r'"planning"\s*:\s*\{[\s\S]*?\}', text)
        if plan_block:
            block = plan_block.group(0)
            ma_match = re.search(r'"meta_actions"\s*:\s*\[(.*?)\]', block, re.DOTALL)
            if ma_match:
                raw_list = ma_match.group(1)
                candidates = re.findall(r'"(.*?)"', raw_list)
                meta_actions = [c.strip() for c in candidates if c.strip()]
            dec_match = re.search(r'"decisions"\s*:\s*"([\s\S]*?)"', block)
            if dec_match:
                decisions = dec_match.group(1).strip()

    normalized: List[str] = []
    for a in meta_actions:
        if not isinstance(a, str):
            continue
        a_clean = a.strip()
        if a_clean in ACTION_TOKENS:
            normalized.append(a_clean)
        else:
            normalized.append(a_clean)

    scene_description = data.get("scene_description", {}) if isinstance(data, dict) else {}
    scene_analysis = data.get("scene_analysis", {}) if isinstance(data, dict) else {}

    return {
        "scene_description": scene_description,
        "scene_analysis": scene_analysis,
        "planning": {
            "meta_actions": normalized,
            "decisions": decisions,
        },
    }


