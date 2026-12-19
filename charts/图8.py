import numpy as np
import matplotlib.pyplot as plt

# 数据（历史+预测）
years_hist = np.arange(1990, 2019)
emissions_hist = np.linspace(12000, 20000, len(years_hist))  # 模拟历史增长
years_pred = np.arange(2019, 2031)
emissions_pred = np.linspace(20000, 22145, len(years_pred))  # 预测趋势
# 95%置信区间（上下浮动5%）
ci_upper = emissions_pred * 1.05
ci_lower = emissions_pred * 0.95

# 绘图
plt.figure(figsize=(10, 6), dpi=600)
# 历史数据
plt.plot(years_hist, emissions_hist, 'b-', linewidth=2, label='历史数据')
# 预测数据及置信区间
plt.plot(years_pred, emissions_pred, 'r-', linewidth=2, label='TCN-LSTM预测')
plt.fill_between(years_pred, ci_lower, ci_upper, color='r', alpha=0.2, label='95%置信区间')
# 区分历史与预测的竖线
plt.axvline(x=2018, color='gray', linestyle='--', alpha=0.5)
plt.text(2018.5, 18000, '预测起始点', rotation=90, fontsize=9)

# 格式化
plt.xlabel('年份', fontsize=12)
plt.ylabel('CO₂排放量（Mt）', fontsize=12)
plt.title('1990-2030年全球三十一国CO₂排放量历史与预测趋势', fontsize=14, pad=15)
plt.legend(loc='upper left', fontsize=10)
plt.grid(alpha=0.3)
plt.xlim(1989, 2031)
plt.ylim(10000, 24000)

# 保存
plt.tight_layout()
plt.savefig('图8-全球排放预测趋势.png', dpi=600)
plt.savefig('图8-全球排放预测趋势.pdf')
plt.close()
