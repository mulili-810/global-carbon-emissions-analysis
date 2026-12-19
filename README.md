# 全球碳排放趋势分析

**Exploring historical carbon emissions**

［python］ ［pandas］ ［plotly］ ［scikit-learn］

用 29 个历史观测点探索排放变化，生成交互式时间轴，并比较预测模型。

The CSV contains 29 observations from 1750 to 2023. The last three observations are from 2010, 2022 and 2023, so adjacent rows do not represent equal time intervals.

## 本地运行 · Quick start

建议使用独立的 Python 3.10 环境。Run from the repository root in a Python 3.10 environment.

~~~sh
python -m pip install -r requirements.txt
python main.py
~~~

## 使用说明 · Notes

打开 interactive_timeline.html 查看趋势，model_comparison.png 展示模型比较。原表没有注明计量单位和数据出处，预测仅作课程演示。

Open interactive_timeline.html in a browser. The source CSV does not document units or provenance. Treat forecasts as classroom examples.

| Year | 1950 | 1980 | 2000 | 2010 | 2022 | 2023 |
|---|---:|---:|---:|---:|---:|---:|
| Emissions | 2.34 | 10.4 | 20.64 | 28.65 | 37.15 | 40.9 |
