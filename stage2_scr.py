# stock_screener.py
import argparse
import time
import pandas as pd
import yfinance as yf
import requests
from io import StringIO

# ----------------------------- 配置 -----------------------------
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
}

# ----------------------------- 获取股票代码列表 -----------------------------
def get_ticker_list():
    """从 Nasdaq Trader 下载并过滤 NYSE/Nasdaq/AMEX 普通股代码"""
    tickers = set()

    # 1. 下载 Nasdaq 列表
    nasdaq_url = "ftp://ftp.nasdaqtrader.com/symboldirectory/nasdaqlisted.txt"
    try:
        resp = requests.get(nasdaq_url, headers=HEADERS, timeout=30)
        df_nasdaq = pd.read_csv(StringIO(resp.text), sep="|")
        # ETF == "N" 表示不是 ETF
        nasdaq_tickers = df_nasdaq[df_nasdaq["ETF"] == "N"]["Symbol"].tolist()
        tickers.update(nasdaq_tickers)
        print(f"[信息] 获取到纳斯达克股票数量: {len(nasdaq_tickers)}")
    except Exception as e:
        print(f"[警告] 无法下载纳斯达克列表: {e}")

    # 2. 下载 Other 列表 (包含 NYSE 和 AMEX)
    other_url = "ftp://ftp.nasdaqtrader.com/symboldirectory/otherlisted.txt"
    try:
        resp = requests.get(other_url, headers=HEADERS, timeout=30)
        df_other = pd.read_csv(StringIO(resp.text), sep="|")
        # ETF == "N" 表示不是 ETF
        other_tickers = df_other[df_other["ETF"] == "N"]["ACT Symbol"].tolist()
        tickers.update(other_tickers)
        print(f"[信息] 获取到纽交所/美交所股票数量: {len(other_tickers)}")
    except Exception as e:
        print(f"[警告] 无法下载其他交易所列表: {e}")

    # 3. 额外过滤：排除明显非股票代码 (包含 ., ^, 纯数字等)
    filtered_tickers = []
    for ticker in tickers:
        if not isinstance(ticker, str):
            continue
        ticker = ticker.strip()
        if any(x in ticker for x in [".", "^", "-", "$"]):
            continue
        if ticker.isdigit():
            continue
        if ticker.startswith(" "):
            continue
        if len(ticker) < 1:
            continue
        filtered_tickers.append(ticker)

    print(f"[信息] 过滤后有效股票代码总数: {len(filtered_tickers)}")
    return sorted(filtered_tickers)


# ----------------------------- 个股指标计算 -----------------------------
def calculate_metrics(ticker, days, min_price, min_volume):
    """下载并计算单只股票的筛选指标，不满足条件或出错返回 None"""
    try:
        # 下载约 3 个月数据，确保足够 45 个交易日
        df = yf.download(ticker, period="3mo", progress=False)
        if df.empty:
            return None

        # 确保数据足够
        if len(df) < days:
            return None

        # 只使用最近 days 个交易日
        recent = df.tail(days)
        if recent.empty:
            return None

        # 计算 EMA20（基于全部下载的数据，避免前期 NaN）
        df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
        ema_latest = df['EMA20'].iloc[-1]

        # 基础指标
        low_min = recent['Low'].min()
        high_max = recent['High'].max()
        avg_volume = int(recent['Volume'].mean())
        close_latest = recent['Close'].iloc[-1]
        date_low = recent['Low'].idxmin().strftime('%Y-%m-%d')
        date_high = recent['High'].idxmax().strftime('%Y-%m-%d')

        # 计算振幅百分比
        amplitude_pct = (high_max - low_min) / low_min * 100

        # 应用筛选条件
        if close_latest <= min_price:
            return None
        if avg_volume <= min_volume:
            return None
        if close_latest <= ema_latest:
            return None
        if amplitude_pct < 0:
            return None
        # 核心振幅条件在主流程中另作判断（方便同时返回给表格）
        # 但此处返回所有指标，由主流程统一过滤振幅条件

        return {
            "Ticker": ticker,
            "Close": round(close_latest, 2),
            "EMA20": round(ema_latest, 2),
            "Low_45d": round(low_min, 2),
            "High_45d": round(high_max, 2),
            "Amplitude%": round(amplitude_pct, 2),
            "AvgVol_45d": int(avg_volume),
            "Low_Date": date_low,
            "High_Date": date_high,
        }
    except Exception as e:
        # 忽略个别下载失败的股票
        return None


# ----------------------------- 主程序 -----------------------------
def main():
    parser = argparse.ArgumentParser(description="美股45日振幅筛选器")
    parser.add_argument("--days", type=int, default=45, help="回看交易天数，默认45")
    parser.add_argument("--min-range", type=float, default=25.0, help="最小振幅百分比，默认25")
    parser.add_argument("--min-price", type=float, default=2.0, help="最低收盘价，默认2")
    parser.add_argument("--min-volume", type=int, default=2500000, help="最小日均成交量，默认2500000")
    parser.add_argument("--top", type=int, default=100, help="显示前N只，默认100")
    args = parser.parse_args()

    print("=" * 60)
    print("美股45日振幅筛选器")
    print(f"参数: 周期={args.days}天, 振幅≥{args.min_range}%, 股价>${args.min_price}, 均量>{args.min_volume:,}, 收盘价>EMA20")
    print("=" * 60)

    # 1. 获取股票代码列表
    tickers = get_ticker_list()
    if not tickers:
        print("[错误] 无法获取股票列表，请检查网络连接后重试。")
        return

    # 2. 逐个分析
    results = []
    skip_count = 0
    total = len(tickers)

    for i, ticker in enumerate(tickers):
        # 增加简单延时，避免被 Yahoo Finance 限速
        if i % 50 == 0:
            time.sleep(0.5)

        print(f"分析进度: {i+1}/{total} - {ticker:<8}", end=" ", flush=True)
        data = calculate_metrics(ticker, args.days, args.min_price, args.min_volume)
        if data is None or data["Amplitude%"] < args.min_range:
            skip_count += 1
            print("❌ 跳过")
        else:
            results.append(data)
            print(f"✅ 入选 (振幅 {data['Amplitude%']:.2f}%)")

    # 3. 排序并显示
    if not results:
        print("\n[结果] 未找到符合全部条件的股票。")
        print(f"跳过的股票数量: {skip_count}")
        return

    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values(by="Amplitude%", ascending=False)
    if args.top and args.top > 0:
        df_results = df_results.head(args.top)

    print("\n" + "=" * 120)
    print("筛选结果（按振幅从高到低排序）")
    print("=" * 120)
    # 控制列宽，使用 tabulate 风格不强制引入依赖，手动调整 pandas 显示
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 120)
    pd.set_option('display.colheader_justify', 'center')
    print(df_results.to_string(index=False))
    print("=" * 120)
    print(f"符合条件的股票总数: {len(results)}  |  因各种条件跳过的股票数量: {skip_count}")


if __name__ == "__main__":
    main()
