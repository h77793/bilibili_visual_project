import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


def train_model():
    data_path = "data/videos_clean.csv"

    if not os.path.exists(data_path):
        raise FileNotFoundError("没有找到 data/videos_clean.csv，请先运行 preprocess.py")

    df = pd.read_csv(data_path)

    # 选择用于预测的特征
    feature_cols = [
        "duration",
        "danmaku",
        "reply",
        "favorite",
        "coin",
        "share",
        "like",
        "title_len",
        "interaction_rate",
        "avg_sentiment",
        "pub_hour",
        "pub_month",
        "tname"
    ]

    df = df.dropna(subset=feature_cols + ["heat_label"])

    # 编码分区字段
    tname_encoder = LabelEncoder()
    df["tname_encoded"] = tname_encoder.fit_transform(df["tname"].astype(str))

    final_features = [
        "duration",
        "danmaku",
        "reply",
        "favorite",
        "coin",
        "share",
        "like",
        "title_len",
        "interaction_rate",
        "avg_sentiment",
        "pub_hour",
        "pub_month",
        "tname_encoded"
    ]

    X = df[final_features]
    y = df["heat_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        max_depth=8
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("准确率：", accuracy_score(y_test, y_pred))
    print("分类报告：")
    print(classification_report(y_test, y_pred))
    print("混淆矩阵：")
    print(confusion_matrix(y_test, y_pred))

    os.makedirs("models", exist_ok=True)

    joblib.dump({
        "model": model,
        "tname_encoder": tname_encoder,
        "features": final_features
    }, "models/heat_model.pkl")

    # 保存特征重要性，方便论文截图
    importance = pd.DataFrame({
        "feature": final_features,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)

    importance.to_csv("data/feature_importance.csv", index=False, encoding="utf-8-sig")

    print("模型保存完成：models/heat_model.pkl")
    print("特征重要性保存完成：data/feature_importance.csv")


if __name__ == "__main__":
    train_model()