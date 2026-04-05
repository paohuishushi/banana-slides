"""Helpers for tracking image generation fallback/degradation/failure reports."""

from __future__ import annotations

import threading
from copy import deepcopy
from typing import Any, Dict, List, Optional


def _new_report() -> Dict[str, Any]:
    return {
        "attempts": [],
        "fallback_used": False,
        "final_model": None,
        "success": False,
        "error": None,
    }


_thread_local = threading.local()


def reset_image_generation_report() -> None:
    _thread_local.current = _new_report()


def get_image_generation_report() -> Dict[str, Any]:
    report = getattr(_thread_local, "current", None)
    if report is None:
        report = _new_report()
        _thread_local.current = report
    return report


def add_attempt(model: str, success: bool, error: Optional[str] = None, degraded_from: Optional[str] = None) -> None:
    report = get_image_generation_report()
    attempt = {
        "model": model,
        "success": bool(success),
        "error": error,
    }
    if degraded_from:
        attempt["degraded_from"] = degraded_from
    report["attempts"].append(attempt)
    if degraded_from:
        report["fallback_used"] = True
    if success:
        report["final_model"] = model
        report["success"] = True
        report["error"] = None
    else:
        report["error"] = error


def finalize_failure(error: str) -> None:
    report = get_image_generation_report()
    report["success"] = False
    report["error"] = error


def snapshot_image_generation_report() -> Dict[str, Any]:
    return deepcopy(get_image_generation_report())


def has_degradation_or_failure(report: Optional[Dict[str, Any]]) -> bool:
    if not report:
        return False
    return bool(report.get("fallback_used") or not report.get("success", False))


def summarize_report(report: Optional[Dict[str, Any]]) -> Optional[str]:
    if not report:
        return None
    attempts: List[Dict[str, Any]] = report.get("attempts") or []
    if not attempts:
        return None

    if report.get("success"):
        if report.get("fallback_used"):
            final_model = report.get("final_model") or attempts[-1].get("model")
            chain = " -> ".join(a.get("model", "unknown") for a in attempts)
            return f"图片生成已降级到 {final_model} 成功（尝试链路: {chain}）"
        return None

    chain_parts = []
    for attempt in attempts:
        model = attempt.get("model", "unknown")
        err = attempt.get("error") or "unknown error"
        chain_parts.append(f"{model}({err})")
    return f"图片生成失败（尝试链路: {' -> '.join(chain_parts)}）"
