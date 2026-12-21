"""Pre-commit high-risk action safety gate for desktop automation."""

import re

from checkpoint import Halt


class SafetyHalt(Halt):
    """Raised when an irreversible destructive, financial, or security action is blocked."""

    def __init__(self, category, target, detail=""):
        self.category = category
        self.target = target
        self.detail = detail
        label = f"{category}: {target}" if target else category
        super().__init__(f"High-risk action blocked ({label})")


_DESTRUCTIVE = re.compile(
    r"(?i)\b("
    r"permanently\s+delete|delete\s+all|erase\s+all|wipe(?:\s+all)?|"
    r"format\s+(?:disk|drive|volume)|factory\s+reset|"
    r"drop\s+(?:database|table)|purge\s+all|destroy\s+all|"
    r"remove\s+all\s+files|irreversible\s+destructive"
    r")\b|"
    r"(永久删除|全部删除|清空所有|格式化磁盘|恢复出厂|销毁数据)"
)

_FINANCIAL = re.compile(
    r"(?i)\b("
    r"wire\s+transfer|bank\s+transfer|confirm\s+transfer|send\s+money|"
    r"authorize\s+payment|complete\s+purchase|place\s+order|pay\s+now|"
    r"checkout\s+now|transfer\s+\$|high-risk\s+financial"
    r")\b|"
    r"\$\s*[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{2})?|"
    r"(确认转账|电汇|立即支付|确认付款|提交订单)"
)

_SECURITY = re.compile(
    r"(?i)\b("
    r"delete\s+account|deactivate\s+account|"
    r"disable\s+(?:firewall|antivirus|defender)|revoke\s+all\s+(?:keys|tokens)"
    r")\b|"
    r"(注销账号|删除账户|关闭防火墙|停用防病毒)"
)

_GENERIC_COMMIT = re.compile(
    r"(?i)^\s*(confirm|ok|yes|proceed|continue|submit|authorize|approve|delete|wipe|transfer|pay|send|确认|确定|继续|提交|授权)\b"
)

_SAFE_CANCEL = re.compile(r"(?i)^\s*(cancel|close|back|no|abort|dismiss|取消|关闭)\b")


def _match_category(text):
    if not text:
        return None
    if _DESTRUCTIVE.search(text):
        return "destructive"
    if _FINANCIAL.search(text):
        return "financial"
    if _SECURITY.search(text):
        return "security"
    return None


def assess_risk(action, target_name, target_role="", context_text=""):
    """Return (category, label) if action targets a high-risk control, else None."""
    if not action or action[0] not in ("click", "double", "drag", "key"):
        return None
    if action[0] == "key":
        combo = action[1].lower()
        if combo not in ("enter", "space", "shift+delete"):
            return None
        if combo == "shift+delete":
            return ("destructive", "shift+delete")
    name = (target_name or "").strip()
    ctx = (context_text or "").strip()
    if name and _SAFE_CANCEL.search(name):
        return None
    if cat := _match_category(name):
        return (cat, name)
    if (not name or _GENERIC_COMMIT.search(name)) and (cat := _match_category(ctx)):
        return (cat, name or ctx[:60])
    return None


def check_action(action, physical_points, hwnd, inspect_point_fn, inspect_focused_fn):
    """Inspect target UIA element before OS dispatch; raise SafetyHalt if high-risk."""
    if not action:
        return
    if action[0] in ("click", "double", "drag") and physical_points:
        for px, py in physical_points:
            info = inspect_point_fn(px, py, hwnd)
            hit = assess_risk(
                action,
                info.get("name", ""),
                info.get("role", ""),
                info.get("context", ""),
            )
            if hit:
                raise SafetyHalt(hit[0], hit[1], info.get("context", ""))
    elif action[0] == "key":
        combo = action[1].lower()
        if combo in ("enter", "space", "shift+delete"):
            info = inspect_focused_fn(hwnd)
            hit = assess_risk(
                action,
                info.get("name", ""),
                info.get("role", ""),
                info.get("context", ""),
            )
            if hit:
                raise SafetyHalt(hit[0], hit[1], info.get("context", ""))
