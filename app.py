import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px


st.set_page_config(
    page_title="B站热门视频文本情感分析平台",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():
    data_path = "data/videos_clean.csv"
    if not os.path.exists(data_path):
        return None
    return pd.read_csv(data_path)


@st.cache_resource
def load_model():
    model_path = "models/heat_model.pkl"
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


df = load_data()
model_pack = load_model()

st.title("📊 B站热门视频文本情感分析与播放热度预测可视化平台")

if df is None:
    st.error("未找到 data/videos_clean.csv，请先运行 crawler.py 和 preprocess.py")
    st.stop()


# =========================
# 侧边栏
# =========================
st.sidebar.title("功能导航")

page = st.sidebar.radio(
    "请选择页面",
    ["数据总览", "分区热度分析", "文本情感分析", "热度预测", "模型解释"]
)

all_tnames = sorted(df["tname"].dropna().unique().tolist())

selected_tnames = st.sidebar.multiselect(
    "选择视频分区",
    all_tnames,
    default=all_tnames
)

filtered_df = df[df["tname"].isin(selected_tnames)]

if len(filtered_df) == 0:
    st.warning("当前筛选条件下没有数据，请在左侧选择至少一个视频分区。")
    st.stop()


# =========================
# 一、数据总览
# =========================
if page == "数据总览":
    st.header("一、数据总览")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("视频数量", len(filtered_df))
    col2.metric("总播放量", int(filtered_df["view"].sum()))
    col3.metric("平均点赞数", int(filtered_df["like"].mean()))
    col4.metric("平均文本情感分", round(filtered_df["avg_sentiment"].mean(), 3))

    # =========================
    # 1. 视频关键词搜索
    # =========================
    st.subheader("视频关键词搜索")

    keyword = st.text_input("请输入视频标题关键词，例如：游戏、电影、音乐、学习")

    show_cols = [
        "title", "tname", "owner_name", "view", "like",
        "coin", "favorite", "reply", "avg_sentiment", "heat_label"
    ]
    show_cols = [col for col in show_cols if col in filtered_df.columns]

    if keyword:
        search_df = filtered_df[
            filtered_df["title"].astype(str).str.contains(keyword, case=False, na=False)
        ]

        st.write(f"共找到 {len(search_df)} 条相关视频")

        if len(search_df) > 0:
            st.dataframe(search_df[show_cols])
        else:
            st.warning("没有找到相关视频，请更换关键词。")
    else:
        st.info("请输入关键词后，可查看相关视频数据。")

    # =========================
    # 视频数据表
    # =========================
    st.subheader("视频数据表")
    st.dataframe(filtered_df[show_cols].head(100))

    # =========================
    # 2. 播放量 Top10 视频排行榜
    # =========================
    st.subheader("播放量 Top10 视频排行榜")

    top_view = filtered_df.sort_values(by="view", ascending=False).head(10)

    fig = px.bar(
        top_view,
        x="view",
        y="title",
        orientation="h",
        title="播放量 Top10 视频",
        labels={
            "view": "播放量",
            "title": "视频标题"
        },
        hover_data=["tname", "owner_name", "like", "heat_label"]
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(fig, use_container_width=True)

    # =========================
    # 播放量分布
    # =========================
    st.subheader("播放量分布")
    fig = px.histogram(
        filtered_df,
        x="view",
        nbins=30,
        title="视频播放量分布直方图",
        labels={
            "view": "播放量"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    # =========================
    # 热度等级占比
    # =========================
    st.subheader("热度等级占比")
    heat_count = filtered_df["heat_label"].value_counts().reset_index()
    heat_count.columns = ["heat_label", "count"]

    fig = px.pie(
        heat_count,
        names="heat_label",
        values="count",
        title="视频热度等级占比"
    )
    st.plotly_chart(fig, use_container_width=True)

# =========================
# 二、分区热度分析
# =========================
elif page == "分区热度分析":
    st.header("二、分区热度分析")

    st.subheader("不同分区视频数量")
    tname_count = filtered_df["tname"].value_counts().reset_index()
    tname_count.columns = ["分区", "视频数量"]

    fig = px.bar(
        tname_count,
        x="分区",
        y="视频数量",
        title="不同分区视频数量对比"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("不同分区平均播放量")
    tname_view = filtered_df.groupby("tname")["view"].mean().reset_index()
    tname_view = tname_view.sort_values(by="view", ascending=False)

    fig = px.bar(
        tname_view,
        x="tname",
        y="view",
        title="不同分区平均播放量对比",
        labels={
            "tname": "视频分区",
            "view": "平均播放量"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("播放量与点赞数关系")
    fig = px.scatter(
        filtered_df,
        x="view",
        y="like",
        color="tname",
        size="reply",
        hover_data=["title", "owner_name"],
        title="播放量与点赞数散点图",
        labels={
            "view": "播放量",
            "like": "点赞数",
            "tname": "视频分区",
            "reply": "评论数"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("发布时间与播放量关系")
    hour_view = filtered_df.groupby("pub_hour")["view"].mean().reset_index()

    fig = px.line(
        hour_view,
        x="pub_hour",
        y="view",
        markers=True,
        title="不同发布时间的视频平均播放量",
        labels={
            "pub_hour": "发布时间/小时",
            "view": "平均播放量"
        }
    )
    st.plotly_chart(fig, use_container_width=True)


# =========================
# 三、文本情感分析
# =========================
elif page == "文本情感分析":
    st.header("三、文本情感分析")

    st.info(
        "本模块基于视频标题和简介文本，使用 SnowNLP 计算文本情感得分。"
        "情感分越接近 1，表示文本倾向越积极；越接近 0，表示文本倾向越消极。"
    )

    st.subheader("文本情感分分布")
    fig = px.histogram(
        filtered_df,
        x="avg_sentiment",
        nbins=20,
        title="视频标题与简介文本情感分分布",
        labels={
            "avg_sentiment": "文本情感分"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("文本情感分与播放量关系")
    fig = px.scatter(
        filtered_df,
        x="avg_sentiment",
        y="view",
        color="heat_label",
        hover_data=["title", "tname", "owner_name"],
        title="文本情感分与播放量关系",
        labels={
            "avg_sentiment": "文本情感分",
            "view": "播放量",
            "heat_label": "热度等级"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("文本情感得分 Top10 视频")
    top_sent = filtered_df.sort_values(
        by="avg_sentiment",
        ascending=False
    ).head(10)

    top_cols = [
        "title", "tname", "owner_name", "view",
        "like", "avg_sentiment", "heat_label"
    ]
    top_cols = [col for col in top_cols if col in top_sent.columns]

    st.dataframe(top_sent[top_cols])

    st.subheader("不同分区平均文本情感分")
    tname_sent = filtered_df.groupby("tname")["avg_sentiment"].mean().reset_index()
    tname_sent = tname_sent.sort_values(by="avg_sentiment", ascending=False)

    fig = px.bar(
        tname_sent,
        x="tname",
        y="avg_sentiment",
        title="不同分区平均文本情感分对比",
        labels={
            "tname": "视频分区",
            "avg_sentiment": "平均文本情感分"
        }
    )
    st.plotly_chart(fig, use_container_width=True)


# =========================
# 四、热度预测
# =========================
elif page == "热度预测":
    st.header("四、视频热度预测")

    if model_pack is None:
        st.warning("未找到模型文件，请先运行 train_model.py")
        st.stop()

    model = model_pack["model"]
    encoder = model_pack["tname_encoder"]
    features = model_pack["features"]

    st.write("请输入一个视频的基本数据，系统将预测其热度等级。")

    col1, col2, col3 = st.columns(3)

    with col1:
        duration = st.number_input("视频时长/秒", min_value=1, value=300)
        danmaku = st.number_input("弹幕数", min_value=0, value=100)
        reply = st.number_input("评论数", min_value=0, value=100)
        favorite = st.number_input("收藏数", min_value=0, value=500)

    with col2:
        coin = st.number_input("投币数", min_value=0, value=300)
        share = st.number_input("分享数", min_value=0, value=50)
        like = st.number_input("点赞数", min_value=0, value=2000)
        title_len = st.number_input("标题长度", min_value=1, value=20)

    with col3:
        interaction_rate = st.number_input("互动率", min_value=0.0, value=0.1)
        avg_sentiment = st.slider("文本情感分", 0.0, 1.0, 0.7)
        pub_hour = st.slider("发布时间/小时", 0, 23, 18)
        pub_month = st.slider("发布月份", 1, 12, 6)
        tname = st.selectbox("视频分区", all_tnames)

    if st.button("开始预测"):
        if tname in list(encoder.classes_):
            tname_encoded = encoder.transform([tname])[0]
        else:
            tname_encoded = 0

        input_data = pd.DataFrame([{
            "duration": duration,
            "danmaku": danmaku,
            "reply": reply,
            "favorite": favorite,
            "coin": coin,
            "share": share,
            "like": like,
            "title_len": title_len,
            "interaction_rate": interaction_rate,
            "avg_sentiment": avg_sentiment,
            "pub_hour": pub_hour,
            "pub_month": pub_month,
            "tname_encoded": tname_encoded
        }])

        input_data = input_data[features]

        pred = model.predict(input_data)[0]
        proba = model.predict_proba(input_data)[0]

        st.success(f"预测结果：{pred}")

        proba_df = pd.DataFrame({
            "热度等级": model.classes_,
            "预测概率": proba
        })

        fig = px.bar(
            proba_df,
            x="热度等级",
            y="预测概率",
            title="不同热度等级预测概率"
        )
        st.plotly_chart(fig, use_container_width=True)


# =========================
# 五、模型解释
# =========================
elif page == "模型解释":
    st.header("五、模型解释")

    importance_path = "data/feature_importance.csv"

    if not os.path.exists(importance_path):
        st.warning("未找到特征重要性文件，请先运行 train_model.py")
        st.stop()

    importance = pd.read_csv(importance_path)

    st.subheader("特征重要性")
    fig = px.bar(
        importance,
        x="feature",
        y="importance",
        title="随机森林模型特征重要性",
        labels={
            "feature": "特征名称",
            "importance": "重要性"
        }
    )
    st.plotly_chart(fig, use_container_width=True)

    st.write("重要性越高，说明该特征对热度等级预测的影响越大。")

    st.subheader("特征重要性数据表")
    st.dataframe(importance)