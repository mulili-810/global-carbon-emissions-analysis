import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 数据（区域排放总量Mt及占比）
regions = ['亚洲', '欧洲', '北美洲', '南美洲', '非洲', '大洋洲']
emissions = [13860, 3120, 2450, 1890, 1580, 320]
percent = [e / sum(emissions) * 100 for e in emissions]

# 画布设置
plt.figure(figsize=(12, 6), dpi=600)
gs = GridSpec(1, 2, width_ratios=[1, 1.5])

# 左侧饼图
ax1 = plt.subplot(gs[0])
wedges, texts, autotexts = ax1.pie(percent, labels=regions, autopct='%1.1f%%',
                                   colors=plt.cm.Set3.colors, startangle=90,
                                   textprops=dict(fontsize=10))
plt.setp(autotexts, size=9, weight="bold")
ax1.set_title('区域排放占比', fontsize=12, pad=10)

# 右侧柱状图
ax2 = plt.subplot(gs[1])
x = np.arange(len(regions))
bars = ax2.bar(x, emissions, color=plt.cm.Set3.colors)
ax2.set_xticks(x)
ax2.set_xticklabels(regions, rotation=30, ha='right', fontsize=10)
ax2.set_ylabel('CO₂排放量（Mt）', fontsize=11)
ax2.set_title('区域排放总量', fontsize=12, pad=10)
# 标注数值
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height+50,
             f'{height} Mt', ha='center', va='bottom', fontsize=9)

# 整体标题与保存
plt.suptitle('2018年全球六大区域CO₂排放量总量与占比', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('图1-区域排放总量与占比.png', dpi=600, bbox_inches='tight')
plt.savefig('图1-区域排放总量与占比.pdf', bbox_inches='tight')
plt.close()