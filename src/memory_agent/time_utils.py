"""时间锚定与本地时间格式化工具。

所有记忆记录在存储层保留 Unix 时间戳（秒）；展示给大模型 / 前端 / 日志时统一转换为
配置时区（默认 Asia/Shanghai）的人类可读日期时间与星期，避免模型只能看到原始 epoch。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone, tzinfo
from functools import lru_cache
from zoneinfo import ZoneInfo

DEFAULT_TIMEZONE_NAME = "Asia/Shanghai"

_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

# 极少数精简运行环境缺少 IANA 时区数据库时的固定偏移兜底
_FALLBACK_TZ = {
    "Asia/Shanghai": timezone(timedelta(hours=8), name="Asia/Shanghai"),
    "PRC": timezone(timedelta(hours=8), name="PRC"),
    "UTC": timezone.utc,
    "Etc/UTC": timezone.utc,
}


@lru_cache(maxsize=16)
def get_timezone(name: str | None = None) -> tzinfo:
    """按 IANA 时区名获取 tzinfo；缺省或空串使用 Asia/Shanghai。"""
    candidate = (name or "").strip() or DEFAULT_TIMEZONE_NAME
    try:
        return ZoneInfo(candidate)
    except Exception as exc:
        fallback = _FALLBACK_TZ.get(candidate)
        if fallback is not None:
            return fallback
        raise ValueError(
            f"未知时区 '{candidate}'：请使用 IANA 时区名（如 Asia/Shanghai、UTC）"
        ) from exc


def normalize_timezone_name(name: str | None = None) -> str:
    """校验并返回规范化的时区名（缺省为 Asia/Shanghai）。"""
    candidate = (name or "").strip() or DEFAULT_TIMEZONE_NAME
    get_timezone(candidate)
    return candidate


def _format_offset(dt: datetime) -> str:
    raw = dt.strftime("%z")
    if len(raw) == 5:  # +0800 -> +08:00
        return f"{raw[:3]}:{raw[3:]}"
    return raw


def format_datetime(dt: datetime, *, include_weekday: bool = True) -> str:
    """把带时区的 datetime 格式化为：`2026-12-24 09:22:16 +08:00（周四）`。"""
    if dt.tzinfo is None:
        raise ValueError("format_datetime 需要带时区的 datetime")
    text = f"{dt.strftime('%Y-%m-%d %H:%M:%S')} {_format_offset(dt)}"
    if include_weekday:
        text += f"（{_WEEKDAYS[dt.weekday()]}）"
    return text


def to_local_datetime(ts: int | float, timezone_name: str | None = None) -> datetime:
    """把 Unix 时间戳（秒）转换为指定时区的 datetime。"""
    return datetime.fromtimestamp(float(ts), tz=get_timezone(timezone_name))


def format_timestamp(
    ts: int | float | None,
    timezone_name: str | None = None,
    *,
    include_weekday: bool = True,
) -> str:
    """把 Unix 时间戳格式化为本地时间字符串；None 时返回「时间未知」。"""
    if ts is None:
        return "时间未知"
    return format_datetime(
        to_local_datetime(ts, timezone_name),
        include_weekday=include_weekday,
    )


def format_now(
    timezone_name: str | None = None,
    *,
    now: datetime | None = None,
    include_weekday: bool = True,
) -> str:
    """返回当前（或指定 now）的本地时间字符串，供系统提示词与总结提示词使用。"""
    tz = get_timezone(timezone_name)
    if now is None:
        dt = datetime.now(tz)
    elif now.tzinfo is None:
        dt = now.replace(tzinfo=tz)
    else:
        dt = now.astimezone(tz)
    return format_datetime(dt, include_weekday=include_weekday)
