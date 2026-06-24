# B站热门视频文本情感分析与播放热度预测可视化平台

本项目基于 B站热门视频数据，完成数据采集、数据清洗、文本情感分析、可视化展示和视频热度预测。

## 项目功能

- B站热门视频数据采集
- 视频标题与简介文本情感分析
- 分区热度可视化分析
- 随机森林视频热度预测
- Streamlit 交互式可视化平台

## 运行方式

```bash
pip install -r requirements.txt
python crawler.py
python preprocess.py
python train_model.py
streamlit run app.py