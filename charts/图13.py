import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D

# 定义雷达图投影函数
def radar_factory(num_vars, frame='polygon'):
    theta = np.linspace(0, 2*np.pi, num_vars, endpoint=False)
    class RadarAxes(PolarAxes):
        name = 'radar'
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_theta_zero_location('N')
        def fill(self, *args, closed=True, **kwargs):
            return super().fill(closed=closed, *args, **kwargs)
        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)
        def _close_line(self, line):
            x, y = line.get_data()
            if x[0] != x[-1]:
                x = np.concatenate((x, [x[0]]))
                y = np.concatenate((y, [y[0]]))
                line.set_data(x, y)
        def set_varlabels(self, labels):
            self.set_thetagrids(np.degrees(theta), labels)
        def _gen_axes_patch(self):
            if frame == 'circle':
                return Circle((0.5, 0.5), 0.5)
            elif frame == 'polygon':
                return RegularPolygon((0.5, 0.5), num_vars, radius=.5, edgecolor="k")
        def _gen_axes_spines(self):
            if frame == 'circle':
                return super()._gen_axes_spines()
            elif frame == 'polygon':
                spine = Spine(axes=self, spine_type='circle',
                              path=Path.unit_regular_polygon(num_vars))
                spine.set_transform(Affine2D().scale(.5).translate(.5, .5) + self.transAxes)
                return {'polar': spine}
    register_projection(RadarAxes)
    return theta

# 性能数据（标准化处理，值越高越好）
labels = ['R²', 'MAPE（反向）', 'RMSE（反向）', '计算效率']
data = [
    ['多元线性回归', [0.826, 1-4.50/10, 1-18.32/50, 0.9]],
    ['ARIMA', [0.892, 1-3.20/10, 1-12.86/50, 0.6]],
    ['TCN-LSTM', [0.967, 1-1.87/10, 1-7.54/50, 0.3]]
]
N = len(labels)
theta = radar_factory(N, frame='polygon')

# 绘图
plt.figure(figsize=(8, 8), dpi=600)
ax = plt.subplot(111, projection='radar')
colors = ['#ff7f0e', '#2ca02c', '#d62728']
for (title, values), color in zip(data, colors):
    ax.plot(theta, values, color=color, linewidth=2, label=title)
    ax.fill(theta, values, facecolor=color, alpha=0.25)

# 格式化
ax.set_varlabels(labels)
ax.set_ylim(0, 1.0)
plt.title('三种预测算法性能对比雷达图', fontsize=14, pad=20)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)

# 保存
plt.tight_layout()
plt.savefig('图13-算法性能雷达图.png', dpi=600)
plt.savefig('图13-算法性能雷达图.pdf')
plt.close()