
import streamlit as st
import requests
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import pearsonr

# Download NLTK sentiment resources
nltk.download('vader_lexicon')

# ========== CONFIG ==========
NEWS_API_KEY = "c6ece1f1761e4194883c665aa224e52e"   # Replace with your NewsAPI key
nltk_sia = SentimentIntensityAnalyzer()

# ============================
# Functions
# ============================

def get_news(company, n=10):
    """Fetch news articles about the company"""
    url = f"https://newsapi.org/v2/everything?q={company}&language=en&pageSize={n}&apiKey={NEWS_API_KEY}"
    r = requests.get(url).json()
    return r.get("articles", [])

def analyze_sentiment(text):
    """Run sentiment analysis"""
    return nltk_sia.polarity_scores(text)

def get_stock_data(ticker, period="6mo", interval="1d"):
    """Fetch stock price history"""
    stock = yf.Ticker(ticker)
    return stock.history(period=period, interval=interval).reset_index()

def process_news(company, n=20):
    """Fetch news + compute daily sentiment"""
    articles = get_news(company, n)
    results = []
    for art in articles:
        title = art.get("title")
        date = art.get("publishedAt", "")[:10]  # YYYY-MM-DD
        content = art.get("content") or art.get("description") or ""
        sentiment = analyze_sentiment(content)
        results.append({
            "title": title,
            "date": date,
            "compound": sentiment["compound"],
            "pos": sentiment["pos"],
            "neg": sentiment["neg"],
            "neu": sentiment["neu"],
        })
    df = pd.DataFrame(results)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df_daily = df.groupby("date")["compound"].mean().reset_index()
    else:
        df_daily = pd.DataFrame(columns=["date","compound"])
    return df, df_daily

def plot_stock_and_sentiment(stock_df, sentiment_df, company, ticker):
    """Plot stock price and sentiment trend"""
    fig = go.Figure()

    # Stock price line
    fig.add_trace(go.Scatter(
        x=stock_df["Date"], y=stock_df["Close"],
        mode="lines", name="Stock Price", line=dict(color="blue")
    ))

    # Sentiment bars
    fig.add_trace(go.Bar(
        x=sentiment_df["date"], y=sentiment_df["compound"],
        name="Sentiment", marker_color="green", opacity=0.5,
        yaxis="y2"
    ))

    # Layout with dual y-axis
    fig.update_layout(
        title=f"{company} ({ticker}) - Stock Price vs Sentiment",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Stock Price", side="left"),
        yaxis2=dict(title="Sentiment Score", overlaying="y", side="right"),
        legend=dict(x=0.01, y=0.99, bordercolor="gray", borderwidth=1),
        height=600
    )
    return fig

# ============================
# Streamlit App
# ============================

st.set_page_config(page_title="Stock Sentiment Dashboard", layout="wide")
st.title("📈 Stock Market Sentiment Dashboard")

# User input
col1, col2 = st.columns(2)
with col1:
    company = st.text_input("Enter Company Name", "TCS")
with col2:
    ticker = st.text_input("Enter Stock Ticker (Yahoo Finance)", "TCS.NS")

n_articles = st.slider("Number of News Articles", 5, 50, 20)

if st.button("Run Analysis"):
    with st.spinner("Fetching data..."):
        # Get news + sentiment
        df_news, df_sentiment = process_news(company, n_articles)

        # Get stock data
        stock_df = get_stock_data(ticker, period="1mo", interval="1d")
        stock_df["Date"] = pd.to_datetime(stock_df["Date"]).dt.tz_localize(None)

        if df_news.empty:
            st.warning("⚠️ No news found. Try another company or increase articles.")
        else:
            # Show news + sentiment table
            st.subheader("📰 Latest News & Sentiment")
            st.dataframe(df_news[["date","title","compound"]])

            # Average sentiment
            avg_sentiment = df_news["compound"].mean()
            st.metric("📊 Average Sentiment", f"{avg_sentiment:.3f}")

            # Merge with stock returns (date alignment fixed)
            merged = pd.merge(df_sentiment, stock_df, left_on="date", right_on="Date", how="inner")
            merged["returns"] = merged["Close"].pct_change()

            # Correlation
            if not merged.empty:
                corr, _ = pearsonr(merged["compound"], merged["returns"].fillna(0))
                st.metric("🔗 Sentiment vs Daily Returns Correlation", f"{corr:.3f}")
            else:
                st.info("Not enough data overlap to compute correlation.")

            # Plot
            st.subheader("📉 Stock Price vs Sentiment Trend")
            fig = plot_stock_and_sentiment(stock_df, df_sentiment, company, ticker)
            st.plotly_chart(fig, use_container_width=True)

