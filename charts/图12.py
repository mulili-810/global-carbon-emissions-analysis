import numpy as np
import matplotlib.pyplot as plt

# 数据（单位GDP碳排放，吨CO₂/万美元，逐年下降）
years = np.arange(2018, 2031)
global_intensity = np.linspace(2.8, 2.1, len(years))
asia = np.linspace(3.5, 2.5, len(years))
europe = np.linspace(1.8, 1.2, len(years))
namerica = np.linspace(2.2, 1.6, len(years))
samerica = np.linspace(2.5, 1.9, len(years))
africa = np.linspace(3.0, 2.3, len(years))

# 绘图
plt.figure(figsize=(10, 6), dpi=600)
plt.plot(years, global_intensity, 'k-', linewidth=3, label='全球平均')
plt.plot(years, asia, 'r--', linewidth=2, label='亚洲')
plt.plot(years, europe, 'b--', linewidth=2, label='欧洲')
plt.plot(years, namerica, 'g--', linewidth=2, label='北美洲')
plt.plot(years, samerica, 'm--', linewidth=2, label='南美洲')
plt.plot(years, africa, 'c--', linewidth=2, label='非洲')

# 格式化
plt.xlabel('年份', fontsize=12)
plt.ylabel('排放强度（吨CO₂/万美元GDP）', fontsize=12)
plt.title('2018-2030年全球及各区域CO₂排放强度变化趋势', fontsize=14, pad=15)
plt.legend(loc='upper right', fontsize=10)
plt.grid(alpha=0.3)
plt.xlim(2017, 2031)
plt.ylim(1.0, 4.0)

# 保存
plt.tight_layout()
plt.savefig('图12-排放强度趋势.png', dpi=600)
plt.savefig('图12-排放强度趋势.pdf')
plt.close()