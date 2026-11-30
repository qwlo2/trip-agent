"""统一读取 KEY=VALUE 配置，处理默认值并按字段定义转换类型。"""

import os
from math import floor, isfinite
from pathlib import Path
from typing import Any, Callable, Collection, Mapping

from dotenv import dotenv_values


def convert_settings(
    values: Mapping[str, Any],
    fields: Mapping[str, Callable[[Any], Any]],
    *,
    allow_empty: Collection[str] = (),
) -> dict[str, Any]:
    """转换指定字段；缺失或格式错误时只报告参数名，避免泄露配置值。

    字符串统一去除首尾空白。allow_empty 用于允许暂未填写的字段，例如
    在实际工具请求前才校验的高德 Key；业务范围与参数间关系由所属模块校验。
    """
    settings = {}
    for name, convert in fields.items():
        raw = values.get(name)
        if isinstance(raw, str):
            raw = raw.strip()
        if raw is None or raw == "":
            if name not in allow_empty:
                raise ValueError(f"缺少必填配置：{name}")
            raw = ""
        try:
            settings[name] = convert(raw)
        except (TypeError, ValueError):
            raise ValueError(f"配置格式错误：{name}") from None
    return settings


def load_settings(
    path: str | Path,
    fields: Mapping[str, Callable[[Any], Any]],
    *,
    defaults_path: str | Path | None = None,
    allow_empty: Collection[str] = (),
) -> dict[str, Any]:
    """读取配置并转换指定字段，不修改进程环境变量。

    同名系统环境变量覆盖配置文件；未设置或留空时使用 defaults_path 中的
    示例默认值。没有默认值的必填字段报错，允许为空的字段由 allow_empty 指定。
    """
    defaults = dotenv_values(defaults_path, encoding="utf-8") if defaults_path is not None else {}
    values = {**dotenv_values(path, encoding="utf-8"), **os.environ}
    for name in fields:
        raw = values.get(name)
        if raw is None or not raw.strip():
            values[name] = defaults.get(name)
    return convert_settings(values, fields, allow_empty=allow_empty)


def load_compact_settings(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """通过公共加载器获取容量及比例，校验业务约束并返回 Compact 的关键字参数。

    可传入配置字典进行转换；未传时读取根目录 .env，并使用 .env.example 默认值。
    """
    fields = {
        "DEEPSEEK_CONTEXT_WINDOW": ("context_window", int),
        "DEEPSEEK_MAX_OUTPUT_TOKENS": ("max_output_tokens", int),
        "COMPACT_THRESHOLD_RATIO": ("threshold_ratio", float),
        "COMPACT_RETAIN_RATIO": ("retain_ratio", float),
    }
    converters = {name: convert for name, (_, convert) in fields.items()}
    if settings is None:
        converted = load_settings(
            path=Path(__file__).with_name(".env"),
            defaults_path=Path(__file__).with_name(".env.example"),
            fields=converters,
        )
    else:
        converted = convert_settings(settings, converters)
    values = {parameter: converted[name] for name, (parameter, _) in fields.items()}
    for name in ("context_window", "max_output_tokens"):
        if values[name] <= 0:
            raise ValueError(f"{name} 必须为正整数")
    for name in ("threshold_ratio", "retain_ratio"):
        if not isfinite(values[name]) or not 0 < values[name] < 1:
            raise ValueError(f"{name} 必须在 0 和 1 之间")
    if values["retain_ratio"] >= values["threshold_ratio"]:
        raise ValueError("retain_ratio 必须小于 threshold_ratio")
    window, output = values["context_window"], values["max_output_tokens"]
    threshold = floor(min(window * values["threshold_ratio"], window - 2 * output))
    retain = floor((window - output) * values["retain_ratio"])
    if threshold <= 0:
        raise ValueError("压缩阈值 T 必须大于 0，请检查模型窗口和最大输出容量")
    if not 0 < retain < threshold:
        raise ValueError("保留预算 K 必须大于 0 且小于压缩阈值 T")
    return values
