import os
import time
import random
import requests
import pandas as pd


VIDEO_API = "https://api.bilibili.com/x/web-interface/popular"
COMMENT_API = "https://api.bilibili.com/x/v2/reply/hot"


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0 Safari/537.36",
    "Referer": "https://www.bilibili.com/",
}


# 如果你有自己的B站Cookie，可以放到环境变量里
# Windows命令行设置方式：set BILI_COOKIE=你的cookie
COOKIE = os.getenv("BILI_COOKIE", "")
if COOKIE:
    HEADERS["Cookie"] = COOKIE


def safe_get(url, params=None, max_retry=3):
    """
    安全请求函数：防止网络波动或接口短暂失败
    """
    for i in range(max_retry):
        try:
            response = requests.get(
                url,
                headers=HEADERS,
                params=params,
                timeout=10
            )
            if response.status_code == 200:
                data = response.json()
                if data.get("code") == 0:
                    return data
                else:
                    print("接口返回错误：", data.get("code"), data.get("message"))
            else:
                print("HTTP状态码异常：", response.status_code)
        except Exception as e:
            print("请求失败：", e)

        time.sleep(random.uniform(1, 3))

    return None


def crawl_popular_videos(pages=5):
    """
    爬取热门视频
    pages=5 时大约100条视频
    """
    video_list = []

    for page in range(1, pages + 1):
        print(f"正在采集第 {page} 页热门视频...")

        params = {
            "pn": page,
            "ps": 20
        }

        data = safe_get(VIDEO_API, params=params)

        if not data:
            continue

        items = data.get("data", {}).get("list", [])

        for item in items:
            stat = item.get("stat", {})
            owner = item.get("owner", {})

            video = {
                "aid": item.get("aid"),
                "bvid": item.get("bvid"),
                "title": item.get("title"),
                "description": item.get("desc"),
                "duration": item.get("duration"),
                "pubdate": item.get("pubdate"),
                "tname": item.get("tname"),
                "owner_name": owner.get("name"),
                "owner_mid": owner.get("mid"),
                "view": stat.get("view"),
                "danmaku": stat.get("danmaku"),
                "reply": stat.get("reply"),
                "favorite": stat.get("favorite"),
                "coin": stat.get("coin"),
                "share": stat.get("share"),
                "like": stat.get("like")
            }

            video_list.append(video)

        time.sleep(random.uniform(1, 2))

    df = pd.DataFrame(video_list)
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/videos_raw.csv", index=False, encoding="utf-8-sig")
    print("视频数据保存完成：data/videos_raw.csv")
    return df


def crawl_comments(video_df, comments_per_video=20):
    """
    爬取每个视频的评论。
    先尝试热门评论接口，失败后再尝试普通评论接口。
    """
    comment_list = []

    for index, row in video_df.iterrows():
        aid = row["aid"]
        title = row["title"]

        print(f"正在采集评论：{title}")

        apis = [
            {
                "url": "https://api.bilibili.com/x/v2/reply/hot",
                "params": {
                    "type": 1,
                    "oid": int(aid),
                    "ps": comments_per_video,
                    "pn": 1
                }
            },
            {
                "url": "https://api.bilibili.com/x/v2/reply",
                "params": {
                    "type": 1,
                    "oid": int(aid),
                    "ps": comments_per_video,
                    "pn": 1,
                    "sort": 2
                }
            }
        ]

        replies = []

        for api in apis:
            data = safe_get(api["url"], params=api["params"])
            if data:
                replies = data.get("data", {}).get("replies", [])
                if replies:
                    break

        if not replies:
            print("该视频评论为空或被限制，跳过")
            continue

        for r in replies:
            content = r.get("content", {}).get("message", "")
            member = r.get("member", {})

            if content.strip() == "":
                continue

            comment_list.append({
                "aid": aid,
                "bvid": row["bvid"],
                "video_title": title,
                "user_name": member.get("uname"),
                "comment": content,
                "like_count": r.get("like", 0),
                "ctime": r.get("ctime")
            })

        time.sleep(random.uniform(1, 2))

    comments_df = pd.DataFrame(
        comment_list,
        columns=[
            "aid", "bvid", "video_title",
            "user_name", "comment",
            "like_count", "ctime"
        ]
    )

    os.makedirs("data", exist_ok=True)
    comments_df.to_csv("data/comments_raw.csv", index=False, encoding="utf-8-sig")

    print(f"评论数据保存完成，共 {len(comments_df)} 条：data/comments_raw.csv")
    return comments_df


if __name__ == "__main__":
    print("开始运行 B站数据采集程序...")

    videos = crawl_popular_videos(pages=5)

    print(f"视频采集完成，共 {len(videos)} 条")

    # 评论接口不稳定，先生成一个空评论文件，后续用标题+简介做文本情感分析
    os.makedirs("data", exist_ok=True)
    empty_comments = pd.DataFrame(
        columns=[
            "aid", "bvid", "video_title",
            "user_name", "comment",
            "like_count", "ctime"
        ]
    )
    empty_comments.to_csv("data/comments_raw.csv", index=False, encoding="utf-8-sig")

    print("已跳过评论采集，生成空 comments_raw.csv")
    print("全部采集任务完成")