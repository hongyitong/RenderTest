"""上证指数5分钟分时动图生成工具"""
import os
import io
import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.animation import FuncAnimation
from PIL import Image

from langchain.tools import tool
from coze_coding_utils.log.write_log import request_context
from coze_coding_utils.runtime_ctx.context import new_context

from tools.stock_index_data import fetch_index_5min_data

logger = logging.getLogger(__name__)

# 尝试设置中文字体
def _setup_chinese_font():
    """设置matplotlib中文字体"""
    font_candidates = [
        "SimHei", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei",
        "Noto Sans CJK SC", "Source Han Sans SC", "AR PL UMing CN",
        "DejaVu Sans"
    ]
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    for font_name in font_candidates:
        if font_name in available_fonts:
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            logger.info(f"使用中文字体: {font_name}")
            return font_name
    # 如果没有中文字体，使用英文标签
    logger.warning("未找到中文字体，将使用英文标签")
    return None

FONT_NAME = _setup_chinese_font()
USE_CHINESE = FONT_NAME is not None and FONT_NAME != "DejaVu Sans"


def _generate_gif_frames(df, date_str: str) -> bytes:
    """
    生成分时动图的GIF二进制数据。

    动画效果：逐步展示每个5分钟K线数据点，形成动态走势效果。
    """
    times = df["time"].tolist()
    closes = df["close"].tolist()
    opens = df["open"].tolist()
    highs = df["high"].tolist()
    lows = df["low"].tolist()

    n = len(closes)

    # 计算全局Y轴范围，留出padding
    all_vals = closes + highs + lows
    y_min = min(all_vals)
    y_max = max(all_vals)
    y_padding = (y_max - y_min) * 0.15
    y_lim_low = y_min - y_padding
    y_lim_high = y_max + y_padding

    # 确定基准价（今日开盘）
    base_price = opens[0]

    # 标签文本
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

    # 每帧间隔（毫秒），总动画时长30秒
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

        # 绘制基准线
        ax.axhline(y=base_price, color="#ffa502", linestyle="--", linewidth=1, alpha=0.7)

        # 绘制填充区域
        ax.fill_between(x_data, y_data, base_price, alpha=0.12, color=fill_color, zorder=2)

        # 绘制价格线
        ax.plot(x_data, y_data, color=line_color, linewidth=2, zorder=3)

        # 绘制当前点
        ax.plot(x_data[-1], y_data[-1], "o", color="#ffffff", markersize=8, zorder=4)

        # 价格变化信息
        change = current_price - base_price
        change_pct = (change / base_price) * 100
        if USE_CHINESE:
            direction = "↑" if change >= 0 else "↓"
        else:
            direction = "▲" if change >= 0 else "▼"
        info_color = "#ffd700" if change >= 0 else "#ff4444"
        info_text = f"{direction} {current_price:.2f}  {change:+.2f} ({change_pct:+.2f}%)"

        ax.text(
            0.02, 0.95, info_text, transform=ax.transAxes,
            fontsize=14, color=info_color,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#2d3436", alpha=0.8, edgecolor="none")
        )

        # 标题和标签
        ax.set_title(f"{title_prefix}\n{date_label}", color="#ffffff", fontsize=14, pad=12)
        ax.set_xlabel(xlabel, color="#b2bec3", fontsize=11)
        ax.set_ylabel(ylabel, color="#b2bec3", fontsize=11)

        # 坐标轴设置
        ax.set_xlim(0, n - 1)
        ax.set_ylim(y_lim_low, y_lim_high)
        ax.tick_params(colors="#b2bec3", labelsize=9)
        ax.grid(True, alpha=0.2, color="#636e72")

        # X轴刻度
        tick_step = max(1, n // 8)
        tick_positions = list(range(0, n, tick_step))
        if (n - 1) not in tick_positions:
            tick_positions.append(n - 1)
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([times[i] for i in tick_positions], rotation=30, ha="right")

        for spine in ax.spines.values():
            spine.set_color("#636e72")

        # 渲染当前帧到图像
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = fig.canvas.buffer_rgba()  # type: ignore[attr-defined]
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]  # RGB only
        images.append(Image.fromarray(img))
        plt.close(fig)

    # 写入GIF
    buf = io.BytesIO()
    images[0].save(
        buf, format="GIF", save_all=True,
        append_images=images[1:],
        duration=frame_duration,
        loop=0,  # 无限循环
        optimize=False
    )
    buf.seek(0)
    return buf.read()


@tool
def generate_shanghai_index_gif(date: str) -> str:
    """获取指定日期的上证指数5分钟分时数据，并生成动态GIF走势图。

    Args:
        date: 日期字符串，格式为 YYYY-MM-DD 或 YYYYMMDD，例如 "2025-07-07" 或 "20250707"。必须是A股交易日。

    Returns:
        生成的GIF动图的对象存储下载URL。
    """
    ctx = request_context.get() or new_context(method="generate_shanghai_index_gif")

    try:
        # 1. 获取数据
        logger.info(f"开始获取 {date} 上证指数5分钟分时数据")
        df = fetch_index_5min_data(date)
        logger.info(f"获取到 {len(df)} 条5分钟分时数据")

        # 2. 生成GIF
        logger.info("开始生成GIF动图...")
        gif_bytes = _generate_gif_frames(df, date)
        logger.info(f"GIF生成完成，大小: {len(gif_bytes) / 1024:.1f} KB")

        # 3. 上传到对象存储
        from storage.s3.s3_storage import S3SyncStorage
        storage = S3SyncStorage(
            access_key=os.environ.get("COZE_BUCKET_ACCESS_KEY", ""),
            secret_key=os.environ.get("COZE_BUCKET_SECRET_KEY", ""),
            bucket_name=os.environ.get("COZE_BUCKET_NAME", ""),
        )

        date_clean = date.replace("-", "")
        file_name = f"shanghai_index_{date_clean}_5min.gif"
        object_key = storage.upload_file(
            file_content=gif_bytes,
            file_name=file_name,
            content_type="image/gif"
        )

        # 4. 生成下载URL
        download_url = storage.generate_presigned_url(key=object_key, expire_time=86400)
        logger.info(f"GIF已上传，URL: {download_url}")

        # 5. 构造返回信息
        last_price = df["close"].iloc[-1]
        first_open = df["open"].iloc[0]
        change = last_price - first_open
        change_pct = (change / first_open) * 100
        direction = "上涨" if change >= 0 else "下跌"

        result = (
            f"✅ 上证指数 {date} 5分钟分时动图已生成！\n\n"
            f"📊 当日概况：\n"
            f"- 开盘: {first_open:.2f}\n"
            f"- 收盘: {last_price:.2f}\n"
            f"- 涨跌: {change:+.2f} ({change_pct:+.2f}%) {direction}\n"
            f"- 最高: {df['high'].max():.2f}\n"
            f"- 最低: {df['low'].min():.2f}\n"
            f"- 分时数据点: {len(df)} 个\n\n"
            f"🔗 动图下载链接: {download_url}"
        )
        return result

    except ValueError as e:
        return f"❌ 日期格式错误: {str(e)}"
    except RuntimeError as e:
        return f"❌ 数据获取失败: {str(e)}"
    except Exception as e:
        logger.error(f"生成GIF失败: {e}", exc_info=True)
        return f"❌ 生成动图时发生错误: {str(e)}"
