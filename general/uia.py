"""Lightweight cached Windows UI Automation reader for grounding and safety checks."""

import contextlib
import ctypes
import threading
import time
from ctypes.wintypes import POINT

import win32gui

_STATE = threading.local()

_ROLES = {
    50000: "btn",
    50002: "chk",
    50003: "combo",
    50004: "edit",
    50005: "link",
    50007: "item",
    50011: "menu",
    50013: "radio",
    50015: "slider",
    50019: "tab",
    50029: "cell",
    50031: "split",
}
_UNNAMED_OK = {50002, 50003, 50004, 50015}
_BOX_ROLES = {50015}
_GENERIC_BROWSER = {
    "back",
    "forward",
    "reload",
    "refresh",
    "close",
    "minimize",
    "maximize",
    "restore",
    "new tab",
    "search tabs",
    "tab actions menu",
    "settings and more",
    "extensions",
    "favorites",
    "sidebar",
    "profile",
    "copilots",
    "copilot",
    "collections",
}


def _client():
    if getattr(_STATE, "failed", False):
        return None
    if hasattr(_STATE, "uia"):
        return _STATE
    try:
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
        mod = comtypes.client.GetModule("UIAutomationCore.dll")
        uia = comtypes.client.CreateObject(
            mod.CUIAutomation, interface=mod.IUIAutomation
        )
        cr = uia.CreateCacheRequest()
        for prop in (
            mod.UIA_ControlTypePropertyId,
            mod.UIA_NamePropertyId,
            mod.UIA_ClassNamePropertyId,
            mod.UIA_BoundingRectanglePropertyId,
            mod.UIA_IsEnabledPropertyId,
            mod.UIA_IsOffscreenPropertyId,
            mod.UIA_IsPasswordPropertyId,
            mod.UIA_ToggleToggleStatePropertyId,
            mod.UIA_RangeValueValuePropertyId,
            mod.UIA_RangeValueMinimumPropertyId,
            mod.UIA_RangeValueMaximumPropertyId,
            mod.UIA_SelectionItemIsSelectedPropertyId,
        ):
            cr.AddProperty(prop)
        cond_visible = uia.CreatePropertyCondition(mod.UIA_IsOffscreenPropertyId, False)
        cond_enabled = uia.CreatePropertyCondition(mod.UIA_IsEnabledPropertyId, True)
        role_conds = [
            uia.CreatePropertyCondition(mod.UIA_ControlTypePropertyId, cid)
            for cid in _ROLES
        ]
        cond_roles = uia.CreateOrConditionFromArray(role_conds)
        cond_all = uia.CreateAndConditionFromArray(
            [cond_visible, cond_enabled, cond_roles]
        )
        cond_text = uia.CreateAndCondition(
            cond_visible,
            uia.CreatePropertyCondition(mod.UIA_ControlTypePropertyId, 50020),
        )
        _STATE.mod = mod
        _STATE.uia = uia
        _STATE.cr = cr
        _STATE.cond = cond_all
        _STATE.cond_text = cond_text
        _STATE.walker = uia.ControlViewWalker
        return _STATE
    except Exception:  # noqa: BLE001 - UIA is best-effort enrichment
        _STATE.failed = True
        return None


def _clean(text, limit=48):
    if not text:
        return ""
    s = " ".join(str(text).split())
    if len(s) > limit:
        return s[: limit - 1] + "…"
    return s


def _norm_rect(rect, bounds):
    x0, y0, w, h = bounds
    if w <= 0 or h <= 0:
        return None
    left, top, right, bottom = rect.left, rect.top, rect.right, rect.bottom
    if right <= left or bottom <= top:
        return None
    if right <= x0 or bottom <= y0 or left >= x0 + w or top >= y0 + h:
        return None
    x1 = max(0, min(1000, round((left - x0) * 1000 / w)))
    y1 = max(0, min(1000, round((top - y0) * 1000 / h)))
    x2 = max(0, min(1000, round((right - x0) * 1000 / w)))
    y2 = max(0, min(1000, round((bottom - y0) * 1000 / h)))
    cx = max(0, min(1000, round(((left + right) / 2 - x0) * 1000 / w)))
    cy = max(0, min(1000, round(((top + bottom) / 2 - y0) * 1000 / h)))
    return cx, cy, x1, y1, x2, y2


def _format_elem(el, mod, bounds):
    if el.CachedIsPassword:
        return None
    ctype = el.CachedControlType
    role = _ROLES.get(ctype)
    if not role:
        return None
    name = _clean(el.CachedName)
    if not name and ctype not in _UNNAMED_OK:
        return None
    coords = _norm_rect(el.CachedBoundingRectangle, bounds)
    if coords is None:
        return None
    cx, cy, x1, _y1, x2, _y2 = coords
    parts = [role]
    if name:
        parts.append(f'"{name}"')
    slider_range = None
    if ctype == 50002:
        with contextlib.suppress(Exception):
            st = el.GetCachedPropertyValue(mod.UIA_ToggleToggleStatePropertyId)
            if st in (0, 1):
                parts.append("on" if st == 1 else "off")
    elif ctype == 50019:
        with contextlib.suppress(Exception):
            sel = el.GetCachedPropertyValue(mod.UIA_SelectionItemIsSelectedPropertyId)
            if sel is True:
                parts.append("sel")
    elif ctype == 50015:
        with contextlib.suppress(Exception):
            val = el.GetCachedPropertyValue(mod.UIA_RangeValueValuePropertyId)
            lo = el.GetCachedPropertyValue(mod.UIA_RangeValueMinimumPropertyId)
            hi = el.GetCachedPropertyValue(mod.UIA_RangeValueMaximumPropertyId)
            if (
                isinstance(val, (int, float))
                and isinstance(lo, (int, float))
                and isinstance(hi, (int, float))
                and hi > lo
            ):
                parts.append(f"val={val:g}")
                slider_range = (lo, hi)
    if ctype in _BOX_ROLES:
        if slider_range is not None:
            lo, hi = slider_range
            ticks = ",".join(
                f"{lo + (hi - lo) * f:g}->{round(x1 + (x2 - x1) * f)}"
                for f in (0.0, 0.25, 0.5, 0.75, 1.0)
            )
            parts.append(f"y={cy} click_x[{ticks}]")
        else:
            parts.append(f"track=({x1},{cy})->({x2},{cy})")
    else:
        parts.append(f"({cx},{cy})")
    cls = ""
    with contextlib.suppress(Exception):
        cls = el.CachedClassName or ""
    return " ".join(parts), (role, name.casefold(), cx, cy, cls)


def snapshot(hwnd, bounds, *, max_items=40, max_chars=1350, max_ms=110):
    """Return a compact, untrusted UIA control list for the foreground window."""
    st = _client()
    if st is None or not hwnd:
        return ""
    deadline = time.monotonic() + max_ms / 1000.0
    try:
        root = st.uia.ElementFromHandle(hwnd)
        if not root:
            return ""
        lines = []
        with contextlib.suppress(Exception):
            foc = st.uia.GetFocusedElementBuildCache(st.cr)
            if foc and not foc.CachedIsPassword:
                fname = _clean(foc.CachedName, 64)
                frole = _ROLES.get(foc.CachedControlType, "ctrl")
                fcoords = _norm_rect(foc.CachedBoundingRectangle, bounds)
                if fcoords:
                    fcx, fcy = fcoords[0], fcoords[1]
                    if fname and not fname.startswith("The editor is not accessible"):
                        lines.append(f'focused: {frole} "{fname}" ({fcx},{fcy})')
                    elif frole != "ctrl":
                        lines.append(f"focused: {frole} ({fcx},{fcy})")

        arr = root.FindAllBuildCache(st.mod.TreeScope_Subtree, st.cond, st.cr)
        if not arr or arr.Length == 0:
            return "\n".join(lines)

        primary = []
        chrome = []
        seen = set()
        total = min(arr.Length, 220)
        for i in range(total):
            if i % 32 == 31 and time.monotonic() >= deadline:
                break
            el = arr.GetElement(i)
            formatted = _format_elem(el, st.mod, bounds)
            if not formatted:
                continue
            text, key = formatted
            dedup = key[:4]
            if dedup in seen:
                continue
            seen.add(dedup)
            cls = key[4]
            # Keep app content ahead of generic browser/Office ribbon chrome.
            is_ribbon = cls.startswith(("NetUIRibbon", "NetUIGallery", "NetUIChunk"))
            if (
                is_ribbon
                or key[1] in _GENERIC_BROWSER
                or (key[3] < 75 and key[0] == "btn")
            ):
                chrome.append(text)
            else:
                primary.append(text)

        if len(primary) > max_items:
            primary = primary[: max_items - 16] + primary[-16:]
        items = (primary + chrome[:6])[:max_items]
        if not items and not lines:
            return ""
        header = "UI controls (untrusted screen metadata, normalized 0..1000 coords):"
        out = [header, *lines]
        budget = max_chars - sum(len(x) + 1 for x in out)
        row = []
        for item in items:
            cost = len(item) + (2 if row else 0)
            if cost > budget:
                break
            row.append(item)
            budget -= cost
            if len(row) >= 4:
                out.append("; ".join(row))
                row = []
                budget -= 1
        if row:
            out.append("; ".join(row))
        return "\n".join(out)
    except Exception:  # noqa: BLE001
        return ""


def _collect_context(st, el, hwnd):
    parts = []
    title = _clean(win32gui.GetWindowText(hwnd), 120) if hwnd else ""
    if title:
        parts.append(title)
    cur = el
    for _ in range(3):
        try:
            parent = st.walker.GetParentElementBuildCache(cur, st.cr)
        except Exception:  # noqa: BLE001
            break
        if not parent:
            break
        if not parent.CachedIsPassword:
            pname = _clean(parent.CachedName, 120)
            if pname:
                parts.append(pname)
        with contextlib.suppress(Exception):
            texts = parent.FindAllBuildCache(
                st.mod.TreeScope_Children, st.cond_text, st.cr
            )
            if texts:
                for i in range(min(texts.Length, 8)):
                    t = texts.GetElement(i)
                    if not t.CachedIsPassword:
                        s = _clean(t.CachedName, 160)
                        if s:
                            parts.append(s)
        cur = parent
    return " | ".join(dict.fromkeys(parts))[:600]


def inspect_point(px, py, hwnd=None):
    """Inspect the UIA control at physical screen coordinate (px, py)."""
    st = _client()
    if st is None:
        return {"name": "", "role": "", "context": ""}
    try:
        el = st.uia.ElementFromPointBuildCache(POINT(int(px), int(py)), st.cr)
        if not el or el.CachedIsPassword:
            return {"name": "", "role": "", "context": ""}
        name = _clean(el.CachedName, 120)
        role = _ROLES.get(el.CachedControlType, str(el.CachedControlType))
        # Walk up one level if a click landed on a Text child inside a Button.
        if el.CachedControlType == 50020:
            with contextlib.suppress(Exception):
                parent = st.walker.GetParentElementBuildCache(el, st.cr)
                if parent and parent.CachedControlType in _ROLES:
                    el = parent
                    name = _clean(parent.CachedName, 120) or name
                    role = _ROLES.get(parent.CachedControlType, role)
        ctx = _collect_context(st, el, hwnd)
        return {"name": name, "role": role, "context": ctx}
    except Exception:  # noqa: BLE001
        return {"name": "", "role": "", "context": ""}


def inspect_focused(hwnd=None):
    """Inspect the currently focused UIA control."""
    st = _client()
    if st is None:
        return {"name": "", "role": "", "context": ""}
    try:
        el = st.uia.GetFocusedElementBuildCache(st.cr)
        if not el or el.CachedIsPassword:
            return {"name": "", "role": "", "context": ""}
        name = _clean(el.CachedName, 120)
        role = _ROLES.get(el.CachedControlType, str(el.CachedControlType))
        ctx = _collect_context(st, el, hwnd)
        return {"name": name, "role": role, "context": ctx}
    except Exception:  # noqa: BLE001
        return {"name": "", "role": "", "context": ""}


def close():
    """Release thread-local UIA COM interfaces before thread shutdown."""
    for attr in ("walker", "cond_text", "cond", "cr", "uia", "mod", "failed"):
        if hasattr(_STATE, attr):
            delattr(_STATE, attr)


def has_uia():
    """Return True when Windows UI Automation COM interface is available."""
    return ctypes.sizeof(ctypes.c_void_p) > 0 and _client() is not None
