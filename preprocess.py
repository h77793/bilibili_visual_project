import os
import pandas as pd
import numpy as np
from snownlp import SnowNLP


def sentiment_score(text):
    """
    使用 SnowNLP 计算中文文本情感分数
    分数越接近1，情感越积极；越接近0，情感越消极
    """
    try:
        if pd.isna(text) or str(text).strip() == "":
            return np.nan
        return SnowNLP(str(text)).sentiments
    except Exception:
        return np.nan


def load_data():
    videos_path = "data/videos_raw.csv"
    comments_path = "data/comments_raw.csv"

    if not os.path.exists(videos_path):
        raise FileNotFoundError("没有找到 data/videos_raw.csv，请先运行 crawler.py")

    videos = pd.read_csv(videos_path)

    # 评论文件可能为空，所以这里加异常处理
    if os.path.exists(comments_path) and os.path.getsize(comments_path) > 0:
        try:
            comments = pd.read_csv(comments_path)
        except pd.errors.EmptyDataError:
            print("comments_raw.csv 是空文件，跳过评论情感分析")
            comments = pd.DataFrame(columns=["aid", "comment"])
    else:
        print("没有有效评论数据，后续使用标题+简介做文本情感分析")
        comments = pd.DataFrame(columns=["aid", "comment"])

    return videos, comments


def preprocess():
    videos, comments = load_data()

    # 删除重复视频
    videos = videos.drop_duplicates(subset=["aid"])

    # 基础字段缺失值处理
    num_cols = [
        "duration", "view", "danmaku", "reply",
        "favorite", "coin", "share", "like"
    ]

    for col in num_cols:
        if col not in videos.columns:
            videos[col] = 0
        videos[col] = pd.to_numeric(videos[col], errors="coerce").fillna(0)

    # 文本字段处理
    videos["title"] = videos.get("title", "").fillna("")
    videos["description"] = videos.get("description", "").fillna("")
    videos["tname"] = videos.get("tname", "未知分区").fillna("未知分区")
    videos["owner_name"] = videos.get("owner_name", "未知UP主").fillna("未知UP主")

    # 时间转换
    videos["pubdate"] = pd.to_datetime(videos["pubdate"], unit="s", errors="coerce")
    videos["pub_hour"] = videos["pubdate"].dt.hour.fillna(0).astype(int)
    videos["pub_weekday"] = videos["pubdate"].dt.day_name().fillna("Unknown")
    videos["pub_month"] = videos["pubdate"].dt.month.fillna(0).astype(int)

    # 特征工程
    videos["title_len"] = videos["title"].apply(lambda x: len(str(x)))

    videos["interaction_count"] = (
        videos["like"] +
        videos["coin"] +
        videos["favorite"] +
        videos["reply"] +
        videos["share"] +
        videos["danmaku"]
    )

    videos["interaction_rate"] = videos["interaction_count"] / (videos["view"] + 1)

    # ==============================
    # 情感分析部分：评论优先，没有评论就用标题+简介
    # ==============================

    videos["avg_sentiment"] = np.nan

    # 1. 如果评论数据有效，优先用评论做情感分析
    if len(comments) > 0 and "comment" in comments.columns:
        comments = comments.dropna(subset=["comment"])

        if len(comments) > 0:
            print("检测到评论数据，开始进行评论情感分析...")

            comments["sentiment"] = comments["comment"].apply(sentiment_score)

            comments_sent = comments.groupby("aid")["sentiment"].mean().reset_index()
            comments_sent.rename(columns={"sentiment": "comment_sentiment"}, inplace=True)

            videos = videos.merge(comments_sent, on="aid", how="left")
            videos["avg_sentiment"] = videos["comment_sentiment"]

            comments.to_csv(
                "data/comments_sentiment.csv",
                index=False,
                encoding="utf-8-sig"
            )
        else:
            print("评论文件存在，但没有有效评论内容")

    # 2. 使用标题+简介做文本情感分析，作为补充
    print("开始计算标题+简介文本情感分...")

    videos["text_content"] = (
        videos["title"].astype(str) + " " + videos["description"].astype(str)
    )

    videos["text_sentiment"] = videos["text_content"].apply(sentiment_score)

    # 3. 如果评论情感为空，就用标题+简介情感分补充
    videos["avg_sentiment"] = videos["avg_sentiment"].fillna(videos["text_sentiment"])

    # 4. 如果还是为空，就填充为中性情感 0.5
    videos["avg_sentiment"] = videos["avg_sentiment"].fillna(0.5)

    # 构造热度等级：按播放量分为低、中、高
    q1 = videos["view"].quantile(0.33)
    q2 = videos["view"].quantile(0.66)

    def get_heat_label(view):
        if view <= q1:
            return "低热度"
        elif view <= q2:
            return "中热度"
        else:
            return "高热度"

    videos["heat_label"] = videos["view"].apply(get_heat_label)

    # 保存清洗后的数据
    os.makedirs("data", exist_ok=True)
    videos.to_csv("data/videos_clean.csv", index=False, encoding="utf-8-sig")

    print("数据预处理完成：data/videos_clean.csv")
    print("清洗后数据前5行：")
    print(videos.head())


if __name__ == "__main__":
    preprocess()