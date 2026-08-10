"""上证指数5分钟分时数据获取工具 - 双数据源（新浪财经 + 腾讯财经）"""
import json
import time
import logging
import requests
import pandas as pd

logger = logging.getLogger(__name__)

# ── 新浪财经 API ──
_SINA_KLINE_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
_SINA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn",
    "Accept": "*/*",
    "Connection": "keep-alive",
}

# ── 腾讯财经 API ──
_TENCENT_MINUTE_URL = "https://web.ifzq.gtimg.cn/appstock/app/minute/query"
_TENCENT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}

_MAX_RETRIES = 3
_RETRY_DELAY = 3  # seconds


def _fetch_from_sina(date_clean: str) -> tuple[pd.DataFrame | None, str]:
    """从新浪财经获取5分钟K线数据。

    Returns:
        (DataFrame或None, 可用日期范围描述)
    """
    target_date = f"{date_clean[:4]}-{date_clean[4:6]}-{date_clean[6:8]}"
    params = {
        "symbol": "sh000001",
        "scale": "5",
        "ma": "no",
        "datalen": "240",
    }
    date_range_info = ""

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            response = requests.get(
                _SINA_KLINE_URL, params=params, timeout=15, headers=_SINA_HEADERS
            )
            if response.status_code != 200:
                logger.warning(f"[Sina] HTTP {response.status_code}，第{attempt}次")
                time.sleep(_RETRY_DELAY)
                continue

            text = response.content.decode("gbk", errors="replace")
            if not text.strip() or not text.strip().startswith("["):
                logger.warning(f"[Sina] 非JSON响应，第{attempt}次")
                time.sleep(_RETRY_DELAY)
                continue

            data = json.loads(text)
            if not data:
                logger.warning("[Sina] 空数据")
                return None, ""

            df = pd.DataFrame(data)
            df["day"] = pd.to_datetime(df["day"])
            df["date"] = df["day"].dt.strftime("%Y-%m-%d")  # type: ignore[attr-defined]
            df_target = df[df["date"] == target_date].copy()

            # 记录可用日期范围
            available = sorted(df["date"].unique().tolist())
            if available:
                date_range_info = f"当前可查询的日期范围为: {available[0]} ~ {available[-1]}"

            if df_target.empty:
                logger.warning(f"[Sina] 无 {target_date} 数据，可用: {available}")
                return None, date_range_info

            for col in ["open", "high", "low", "close"]:
                df_target[col] = pd.to_numeric(df_target[col], errors="coerce")
            df_target["volume"] = pd.to_numeric(df_target["volume"], errors="coerce")
            df_target["time"] = df_target["day"].dt.strftime("%H:%M")  # type: ignore[attr-defined]
            result = df_target[["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)  # type: ignore[attr-defined]
            logger.info(f"[Sina] 成功获取 {target_date}，{len(result)} 条记录")
            return result, date_range_info

        except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
            logger.warning(f"[Sina] 异常: {e}，第{attempt}次")
            time.sleep(_RETRY_DELAY)

    return None, date_range_info


def _aggregate_1min_to_5min(minute_data: list[str]) -> pd.DataFrame:
    """将腾讯1分钟数据聚合为5分钟K线"""
    records = []
    for item in minute_data:
        parts = item.split()
        if len(parts) < 2:
            continue
        time_str = parts[0]  # HHMM
        price = float(parts[1])
        cum_volume = int(parts[2]) if len(parts) > 2 else 0
        records.append({"time_raw": time_str, "price": price, "cum_volume": cum_volume})

    if not records:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(records)
    # 将 HHMM 转为 HH:MM
    df["time"] = df["time_raw"].str[:2] + ":" + df["time_raw"].str[2:]
    df["minute"] = df["time_raw"].astype(int)

    # 按5分钟分组: 9:30-9:34 -> 09:35, 9:35-9:39 -> 09:40, ...
    def _get_5min_group(minute_val: int) -> int:
        h = minute_val // 100
        m = minute_val % 100
        # 5分钟K线的结束时间: 9:35, 9:40, ..., 11:30, 13:05, ..., 15:00
        group_m = ((m // 5) + 1) * 5
        if group_m >= 60:
            h += 1
            group_m = 0
        return h * 100 + group_m

    df["group"] = df["minute"].apply(_get_5min_group)

    # 聚合
    result_rows = []
    for group_val, grp in df.groupby("group"):
        gv = int(group_val)
        gh = gv // 100
        gm = gv % 100
        time_label = f"{gh:02d}:{gm:02d}"
        open_price = grp["price"].iloc[0]
        close_price = grp["price"].iloc[-1]
        high_price = grp["price"].max()
        low_price = grp["price"].min()
        # 成交量用差值
        vol = grp["cum_volume"].iloc[-1] - grp["cum_volume"].iloc[0]
        result_rows.append({
            "time": time_label,
            "open": open_price,
            "high": high_price,
            "low": low_price,
            "close": close_price,
            "volume": vol,
        })

    return pd.DataFrame(result_rows)


def _fetch_from_tencent(date_clean: str) -> tuple[pd.DataFrame | None, str]:
    """从腾讯财经获取1分钟数据并聚合为5分钟（仅支持最新交易日）。

    Returns:
        (DataFrame或None, 可用日期范围描述)
    """
    try:
        r = requests.get(
            _TENCENT_MINUTE_URL,
            params={"code": "sh000001", "_var": "kline_data"},
            timeout=15,
            headers=_TENCENT_HEADERS,
        )
        if r.status_code != 200:
            logger.warning(f"[Tencent] HTTP {r.status_code}")
            return None, ""

        text = r.text
        if "=" in text:
            text = text.split("=", 1)[1]
        data = json.loads(text)

        inner = data.get("data", {}).get("sh000001", {})
        api_date = inner.get("data", {}).get("date", "")
        minute_data = inner.get("data", {}).get("data", [])

        date_range_info = f"腾讯数据源仅支持最新交易日，当前最新: {api_date}" if api_date else ""

        if not minute_data:
            logger.warning("[Tencent] 无分钟数据")
            return None, date_range_info

        # 检查日期是否匹配
        if api_date != date_clean:
            logger.warning(f"[Tencent] 日期不匹配: API返回{api_date}，请求{date_clean}")
            return None, date_range_info

        result = _aggregate_1min_to_5min(minute_data)
        if result.empty:
            logger.warning("[Tencent] 聚合后无数据")
            return None, date_range_info

        logger.info(f"[Tencent] 成功获取 {date_clean}，{len(result)} 条5分钟记录")
        return result, date_range_info

    except Exception as e:
        logger.warning(f"[Tencent] 异常: {e}")
        return None, ""


def fetch_index_5min_data(date_str: str) -> pd.DataFrame:
    """
    获取上证指数指定日期的5分钟分时数据。
    优先使用新浪财经API，失败时回退到腾讯财经API（仅支持最新交易日）。

    Args:
        date_str: 日期字符串，格式为 YYYY-MM-DD 或 YYYYMMDD

    Returns:
        DataFrame，列: time, open, high, low, close, volume
    """
    date_clean = date_str.replace("-", "")
    if len(date_clean) != 8 or not date_clean.isdigit():
        raise ValueError(f"日期格式错误，请使用 YYYY-MM-DD 或 YYYYMMDD 格式，当前输入: {date_str}")

    # 检查是否为周末
    try:
        dt = pd.to_datetime(date_clean)
        if dt.dayofweek >= 5:
            raise ValueError(f"{date_str} 是周末，非交易日，请选择交易日日期")
    except ValueError as e:
        if "周末" in str(e) or "非交易日" in str(e):
            raise

    # 数据源1: 新浪财经
    logger.info(f"尝试从新浪财经获取 {date_str} 数据...")
    result, sina_range = _fetch_from_sina(date_clean)
    if result is not None and not result.empty:
        return result

    # 数据源2: 腾讯财经（回退）
    logger.info(f"新浪数据不可用，尝试腾讯财经...")
    result, tencent_range = _fetch_from_tencent(date_clean)
    if result is not None and not result.empty:
        return result

    # 两个数据源都失败，构建详细错误信息
    range_info = sina_range or tencent_range or "无法确定可查询范围"
    raise RuntimeError(
        f"未找到 {date_str} 的上证指数分时数据。{range_info}。"
        f"该日期可能不在可查询范围内，请在可查询范围内选择日期重试。"
    )
