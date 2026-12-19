import numpy as np
import matplotlib.pyplot as plt

# 数据（各区域2018-2023年增长幅度%，含误差）
regions = ['亚洲', '欧洲', '北美洲', '南美洲', '非洲']
tcn_lstm = [8.2, 3.1, 2.5, 12.5, 9.8]
arima = [9.5, 4.0, 3.2, 14.0, 11.0]
mlr = [11.0, 5.5, 4.8, 16.0, 13.0]
# 误差（模型间差异）
errors = [abs(t - a) for t, a in zip(tcn_lstm, arima)]

# 绘图
plt.figure(figsize=(10, 6), dpi=600)
x = np.arange(len(regions))
width = 0.25

plt.bar(x - width, mlr, width, label='多元线性回归', color='#ff7f0e', yerr=errors, capsize=5)
plt.bar(x, arima, width, label='ARIMA', color='#2ca02c', yerr=errors, capsize=5)
plt.bar(x + width, tcn_lstm, width, label='TCN-LSTM', color='#d62728', yerr=errors, capsize=5)

# 格式化
plt.xlabel('区域', fontsize=12)
plt.ylabel('2018-2023年增长幅度（%）', fontsize=12)
plt.title('各区域CO₂排放量增长预测对比', fontsize=14, pad=15)
plt.xticks(x, regions, fontsize=10)
plt.legend(loc='upper left', fontsize=10)
plt.grid(axis='y', alpha=0.3)
plt.ylim(0, 20)

# 保存
plt.tight_layout()
plt.savefig('图9-区域增长预测对比.png', dpi=600)
plt.savefig('图9-区域增长预测对比.pdf')
plt.close()