"""
上证指数5分钟分时动图生成器 - Render 部署版
独立运行，无需 Coze 依赖
"""
import os, io, json, time, re, logging, hashlib, uuid
from datetime import datetime, timedelta

import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from PIL import Image

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

# ── 日志 ──
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("render_app")

# ── 目录 ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "src", "templates")
os.makedirs(STATIC_DIR, exist_ok=True)

# ── 中文字体 ──
def _setup_chinese_font():
    candidates = [
        "SimHei", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
        "Noto Sans CJK SC", "Source Han Sans SC", "AR PL UMing CN",
        "DejaVu Sans",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            logger.info(f"使用中文字体: {name}")
            return name
    logger.warning("未找到中文字体，使用英文标签")
    return None

FONT_NAME = _setup_chinese_font()
USE_CHINESE = FONT_NAME is not None and FONT_NAME != "DejaVu Sans"

# ═══════════════════════════════════════════════
#  数据获取
# ═══════════════════════════════════════════════
_SINA_KLINE_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
_SINA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://finance.sina.com.cn",
    "Accept": "*/*",
    "Connection": "keep-alive",
}
_TENCENT_MINUTE_URL = "https://web.ifzq.gtimg.cn/appstock/app/minute/query"
_TENCENT_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

_MAX_RETRIES = 3
_RETRY_DELAY = 3


def _fetch_from_sina(date_clean: str):
    """从新浪财经获取5分钟K线数据"""
    target_date = f"{date_clean[:4]}-{date_clean[4:6]}-{date_clean[6:8]}"
    params = {"symbol": "sh000001", "scale": "5", "ma": "no", "datalen": "240"}

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            r = requests.get(_SINA_KLINE_URL, params=params, timeout=15, headers=_SINA_HEADERS)
            if r.status_code != 200:
                logger.warning(f"[Sina] HTTP {r.status_code}，第{attempt}次")
                time.sleep(_RETRY_DELAY)
                continue
            text = r.content.decode("gbk", errors="replace")
            if not text.strip() or not text.strip().startswith("["):
                logger.warning(f"[Sina] 非JSON响应，第{attempt}次")
                time.sleep(_RETRY_DELAY)
                continue
            data = json.loads(text)
            dates = sorted(set(d["day"][:10] for d in data))
            date_range_info = f"当前可查询的日期范围为: {dates[0]} ~ {dates[-1]}"
            day_data = [d for d in data if d["day"][:10] == target_date]
            if not day_data:
                logger.info(f"[Sina] 未找到 {target_date} 的数据，可用: {dates}")
                return None, date_range_info
            df = pd.DataFrame(day_data)
            df["time"] = df["day"].str[11:16]
            numeric_cols = ["open", "high", "low", "close", "volume"]
            for c in numeric_cols:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df.sort_values("day").reset_index(drop=True)
            return df, date_range_info
        except Exception as e:
            logger.warning(f"[Sina] 第{attempt}次异常: {e}")
            time.sleep(_RETRY_DELAY)
    return None, ""


def _fetch_from_tencent(date_clean: str):
    """从腾讯财经获取1分钟数据并聚合为5分钟"""
    params = {"code": "sh000001", "_var": "kline_data"}
    try:
        r = requests.get(_TENCENT_MINUTE_URL, params=params, timeout=15, headers=_TENCENT_HEADERS)
        text = r.text
        if "=" in text:
            text = text.split("=", 1)[1]
        data = json.loads(text)
        inner = data.get("data", {}).get("sh000001", {})
        qdate = inner.get("data", {}).get("date", "")
        if not qdate or qdate.replace("-", "") != date_clean:
            return None, f"腾讯数据源仅支持最新交易日，当前最新: {qdate}"
        minute_data = inner.get("data", {}).get("data", [])
        if not minute_data:
            return None, ""
        rows = []
        for entry in minute_data:
            parts = entry.split(" ")
            if len(parts) >= 4:
                t, p, v, a = parts[0], float(parts[1]), float(parts[2]), float(parts[3])
                rows.append({"time": t, "price": p, "volume": v, "amount": a})
        df = pd.DataFrame(rows)
        df["time_str"] = df["time"].apply(lambda x: f"{x[:2]}:{x[2:]}")
        # 聚合为5分钟K线
        df["_minute"] = df["time"].astype(int)
        df["_5min_group"] = (df["_minute"] // 100) * 100 + (df["_minute"] % 100 // 5) * 5
        agg = df.groupby("_5min_group").agg(
            open=("price", "first"),
            close=("price", "last"),
            high=("price", "max"),
            low=("price", "min"),
            volume=("volume", "sum"),
        ).reset_index()
        agg["time"] = agg["_5min_group"].apply(lambda x: f"{x // 100:02d}:{x % 100:02d}")
        agg = agg.sort_values("_5min_group").reset_index(drop=True)
        return agg, f"腾讯数据源仅支持最新交易日，当前最新: {date_clean}"
    except Exception as e:
        logger.warning(f"[Tencent] 请求失败: {e}")
        return None, ""


def fetch_index_5min_data(date_str: str) -> pd.DataFrame:
    """获取上证指数指定日期的5分钟分时数据"""
    date_clean = date_str.replace("-", "").replace("/", "").strip()

    # 解析日期
    try:
        dt = datetime.strptime(date_clean, "%Y%m%d")
    except ValueError:
        raise ValueError(f"日期格式无效: {date_str}，请使用 YYYY-MM-DD 或 YYYYMMDD 格式")

    today = datetime.now().date()
    if dt.date() > today:
        raise RuntimeError(f"{date_clean[:4]}-{date_clean[4:6]}-{date_clean[6:8]} 是未来日期，暂无数据")

    # 尝试新浪
    df, range_info = _fetch_from_sina(date_clean)
    if df is not None and len(df) > 0:
        return df

    # 尝试腾讯
    df2, _ = _fetch_from_tencent(date_clean)
    if df2 is not None and len(df2) > 0:
        return df2

    msg = f"未找到 {date_clean[:4]}-{date_clean[4:6]}-{date_clean[6:8]} 的上证指数分时数据。"
    if range_info:
        msg += f"{range_info}。"
    msg += "该日期可能不在可查询范围内，请选择近几个交易日重试。"
    raise RuntimeError(msg)


# ═══════════════════════════════════════════════
#  GIF 生成
# ═══════════════════════════════════════════════
def generate_gif_frames(df, date_str: str) -> bytes:
    """生成分时动图的GIF二进制数据"""
    times = df["time"].tolist()
    closes = df["close"].tolist()
    opens = df["open"].tolist()
    highs = df["high"].tolist()
    lows = df["low"].tolist()
    n = len(closes)

    all_vals = closes + highs + lows
    y_min = min(all_vals)
    y_max = max(all_vals)
    y_padding = (y_max - y_min) * 0.15
    y_lim_low = y_min - y_padding
    y_lim_high = y_max + y_padding
    base_price = opens[0]

    if USE_CHINESE:
        title_prefix = "上证指数 5分钟分时走势"
        xlabel = "时间"
        ylabel = "点位"
        date_label = f"日期: {date_str}"
    else:
        title_prefix = "SSE Index 5-min Intraday"
        xlabel = "Time"
        ylabel = "Price"
        date_label = f"Date: {date_str}"

    frame_duration = max(80, 30000 // n)

    images = []
    for frame_idx in range(1, n + 1):
        fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
        fig.patch.set_facecolor("#1a1a2e")
        ax.set_facecolor("#16213e")

        x_data = list(range(frame_idx))
        y_data = closes[:frame_idx]
        current_price = y_data[-1]
        is_up = current_price >= base_price
        line_color = "#ffd700" if is_up else "#ff4444"
        fill_color = "#ffd700" if is_up else "#ff6b6b"

        ax.axhline(y=base_price, color="#ffa502", linestyle="--", linewidth=1, alpha=0.7)
        ax.fill_between(x_data, y_data, base_price, alpha=0.12, color=fill_color, zorder=2)
        ax.plot(x_data, y_data, color=line_color, linewidth=2, zorder=3)
        ax.plot(x_data[-1], y_data[-1], "o", color="#ffffff", markersize=8, zorder=4)

        change = current_price - base_price
        change_pct = (change / base_price) * 100
        direction = "↑" if change >= 0 else "↓"
        info_color = "#ffd700" if change >= 0 else "#ff4444"
        info_text = f"{direction} {current_price:.2f}  {change:+.2f} ({change_pct:+.2f}%)"

        ax.text(0.02, 0.95, info_text, transform=ax.transAxes,
                fontsize=14, color=info_color, verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#2d3436", alpha=0.8, edgecolor="none"))

        ax.set_title(f"{title_prefix}\n{date_label}", color="#ffffff", fontsize=14, pad=12)
        ax.set_xlabel(xlabel, color="#b2bec3", fontsize=11)
        ax.set_ylabel(ylabel, color="#b2bec3", fontsize=11)
        ax.set_xlim(0, n - 1)
        ax.set_ylim(y_lim_low, y_lim_high)
        ax.tick_params(colors="#b2bec3", labelsize=9)
        ax.grid(True, alpha=0.2, color="#636e72")

        tick_step = max(1, n // 8)
        tick_positions = list(range(0, n, tick_step))
        if (n - 1) not in tick_positions:
            tick_positions.append(n - 1)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([times[i] for i in tick_positions], rotation=30, ha="right")

        for spine in ax.spines.values():
            spine.set_color("#636e72")

        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = fig.canvas.buffer_rgba()
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
        images.append(Image.fromarray(img))
        plt.close(fig)

    buf = io.BytesIO()
    images[0].save(buf, format="GIF", save_all=True,
                   append_images=images[1:], duration=frame_duration,
                   loop=0, optimize=False)
    buf.seek(0)
    return buf.read()


# ═══════════════════════════════════════════════
#  FastAPI 应用
# ═══════════════════════════════════════════════
app = FastAPI(title="上证指数5分钟分时动图生成器")

# 挂载静态文件（GIF动图）
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class GenerateRequest(BaseModel):
    date: str


@app.get("/", response_class=HTMLResponse)
def index():
    """返回主页"""
    html_path = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        return HTMLResponse(html)
    return HTMLResponse("<h1>上证指数5分钟分时动图生成器</h1><p>template not found</p>")


@app.post("/api/generate")
def generate_api(req: GenerateRequest):
    """生成上证指数分时动图"""
    date_str = req.date.strip()
    try:
        logger.info(f"开始处理: {date_str}")
        df = fetch_index_5min_data(date_str)
        logger.info(f"获取到 {len(df)} 条数据")

        gif_bytes = generate_gif_frames(df, date_str)
        logger.info(f"GIF生成完成: {len(gif_bytes) / 1024:.1f} KB")

        # 保存到本地 static 目录
        date_clean = date_str.replace("-", "").replace("/", "")
        unique_id = uuid.uuid4().hex[:8]
        file_name = f"shanghai_index_{date_clean}_{unique_id}.gif"
        file_path = os.path.join(STATIC_DIR, file_name)
        with open(file_path, "wb") as f:
            f.write(gif_bytes)

        gif_url = f"/static/{file_name}"

        # 构造结果文本
        last_price = df["close"].iloc[-1]
        first_open = df["open"].iloc[0]
        change = last_price - first_open
        change_pct = (change / first_open) * 100
        high = df["high"].max()
        low = df["low"].min()
        direction = "上涨" if change >= 0 else "下跌"
        arrow = "📈" if change >= 0 else "📉"

        result = (
            f"✅ 上证指数 {date_str} 5分钟分时动图已生成！\n\n"
            f"📊 当日概况：\n"
            f"- 开盘: {first_open:.2f}\n"
            f"- 收盘: {last_price:.2f}\n"
            f"- 涨跌: {change:+.2f} ({change_pct:+.2f}%) {arrow}\n"
            f"- 最高: {high:.2f}\n"
            f"- 最低: {low:.2f}\n"
            f"- 分时数据点: {len(df)} 个\n\n"
            f"🖼️ 动图链接: {gif_url}"
        )

        return {"result": result, "gif_url": gif_url}

    except RuntimeError as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)
    except Exception as e:
        logger.exception("生成失败")
        return JSONResponse(content={"error": f"生成失败: {str(e)}"}, status_code=500)


# ═══════════════════════════════════════════════
#  启动入口
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"启动上证指数分时动图生成器，端口: {port}")
    uvicorn.run("render_app:app", host="0.0.0.0", port=port, log_level="info")