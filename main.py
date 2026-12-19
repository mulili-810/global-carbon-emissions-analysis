# main.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

class CarbonEmissionAnalyzer:
    def __init__(self, data_path):
        """
        初始化碳排放分析器
        """
        self.df = pd.read_csv(data_path)
        self.results = {}
        
    def explore_data(self):
        """
        数据探索和基本信息
        """
        print("=" * 50)
        print("碳排放数据分析")
        print("=" * 50)
        
        print(f"数据集形状: {self.df.shape}")
        print(f"\n数据列名: {self.df.columns.tolist()}")
        print(f"\n前5行数据:")
        print(self.df.head())
        print(f"\n数据统计描述:")
        print(self.df.describe())
        print(f"\n缺失值检查:")
        print(self.df.isnull().sum())
        
        return self.df
    
    def setup_chinese_font(self):
        """
        设置中文字体
        """
        try:
            plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            print("中文字体设置成功")
        except:
            print("中文字体设置失败，使用默认字体")
    
    def visualize_data(self):
        """
        数据可视化
        """
        self.setup_chinese_font()
        
        # 创建可视化图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 完整时间序列
        axes[0, 0].plot(self.df['Year'], self.df['Emissions'], 'b-o', linewidth=2, markersize=4)
        axes[0, 0].set_xlabel('年份')
        axes[0, 0].set_ylabel('碳排放量 (十亿吨)')
        axes[0, 0].set_title('全球碳排放量历史趋势 (1750-2023)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 1950年后的数据
        recent_data = self.df[self.df['Year'] >= 1950]
        axes[0, 1].plot(recent_data['Year'], recent_data['Emissions'], 'r-o', linewidth=2, markersize=5)
        axes[0, 1].set_xlabel('年份')
        axes[0, 1].set_ylabel('碳排放量 (十亿吨)')
        axes[0, 1].set_title('1950年后的碳排放趋势')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 年度增长量
        self.df['Yearly_Growth'] = self.df['Emissions'].diff()
        axes[1, 0].bar(self.df['Year'][1:], self.df['Yearly_Growth'][1:], color='orange', alpha=0.7)
        axes[1, 0].set_xlabel('年份')
        axes[1, 0].set_ylabel('年度增长量 (十亿吨)')
        axes[1, 0].set_title('碳排放年度增长量')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. 增长率
        self.df['Growth_Rate'] = self.df['Emissions'].pct_change() * 100
        axes[1, 1].bar(self.df['Year'][1:], self.df['Growth_Rate'][1:], color='green', alpha=0.7)
        axes[1, 1].set_xlabel('年份')
        axes[1, 1].set_ylabel('增长率 (%)')
        axes[1, 1].set_title('碳排放年增长率')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('carbon_emission_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 交互式图表
        self.create_interactive_plots()
    
    def create_interactive_plots(self):
        """
        创建交互式图表
        """
        # 时间序列交互图
        fig = px.line(self.df, x='Year', y='Emissions', 
                      title='全球碳排放量历史趋势 (1750-2023)',
                      labels={'Emissions': '碳排放量 (十亿吨)', 'Year': '年份'})
        fig.update_traces(line=dict(width=3), marker=dict(size=6))
        fig.write_html("interactive_timeline.html")
        
        # 十年间隔柱状图
        decade_data = self.df[self.df['Year'] % 10 == 0].copy()
        fig2 = px.bar(decade_data, x='Year', y='Emissions',
                     title='全球碳排放量 (十年间隔)',
                     labels={'Emissions': '碳排放量 (十亿吨)', 'Year': '年份'})
        fig2.write_html("decade_bar_chart.html")
        
        print("交互式图表已保存为HTML文件")
    
    def prepare_features(self):
        """
        特征工程
        """
        print("\n正在进行特征工程...")
        
        # 创建时间特征
        self.df['Year_Scaled'] = self.df['Year'] - self.df['Year'].min()
        
        # 创建滞后特征
        self.df['Emission_Lag1'] = self.df['Emissions'].shift(1)
        self.df['Emission_Lag2'] = self.df['Emissions'].shift(2)
        
        # 创建移动平均
        self.df['Moving_Avg_3'] = self.df['Emissions'].rolling(window=3).mean()
        
        # 移除包含NaN的行
        self.df_clean = self.df.dropna().copy()
        
        print(f"特征工程完成，可用数据行数: {len(self.df_clean)}")
        print(f"特征列表: {['Year_Scaled', 'Emission_Lag1', 'Emission_Lag2', 'Moving_Avg_3']}")
        
        return self.df_clean
    
    def build_models(self):
        """
        构建和训练预测模型
        """
        print("\n开始构建预测模型...")
        
        # 准备特征和目标变量
        features = ['Year_Scaled', 'Emission_Lag1', 'Emission_Lag2', 'Moving_Avg_3']
        X = self.df_clean[features]
        y = self.df_clean['Emissions']
        
        # 按时间划分训练集和测试集
        split_year = 1980
        train_mask = self.df_clean['Year'] < split_year
        test_mask = self.df_clean['Year'] >= split_year
        
        X_train = X[train_mask]
        X_test = X[test_mask]
        y_train = y[train_mask]
        y_test = y[test_mask]
        
        print(f"训练集大小: {len(X_train)} (1980年之前)")
        print(f"测试集大小: {len(X_test)} (1980年及之后)")
        
        # 特征标准化
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 模型定义
        models = {
            '随机森林': RandomForestRegressor(n_estimators=100, random_state=42),
            '线性回归': LinearRegression()
        }
        
        # 训练和评估模型
        for name, model in models.items():
            print(f"\n训练 {name} 模型...")
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            
            # 计算评估指标
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            
            self.results[name] = {
                'model': model,
                'predictions': y_pred,
                'y_test': y_test,
                'X_test': X_test,
                'mae': mae,
                'rmse': rmse,
                'r2': r2
            }
            
            print(f"{name} 模型性能:")
            print(f"  MAE: {mae:.4f} 十亿吨")
            print(f"  RMSE: {rmse:.4f} 十亿吨") 
            print(f"  R²: {r2:.4f}")
            print(f"  相对误差: {(mae/y_test.mean())*100:.2f}%")
        
        return self.results
    
    def evaluate_models(self):
        """
        模型评估和可视化
        """
        print("\n正在进行模型评估...")
        
        # 模型对比图
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        for i, (name, result) in enumerate(self.results.items()):
            axes[i].plot(result['y_test'].values, 'bo-', label='实际值', linewidth=2, markersize=6)
            axes[i].plot(result['predictions'], 'ro-', label='预测值', linewidth=2, markersize=4)
            axes[i].set_xlabel('测试集样本')
            axes[i].set_ylabel('碳排放量 (十亿吨)')
            axes[i].set_title(f'{name}预测结果对比\nR² = {result["r2"]:.4f}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 特征重要性
        if '随机森林' in self.results:
            rf_model = self.results['随机森林']['model']
            features = ['Year_Scaled', 'Emission_Lag1', 'Emission_Lag2', 'Moving_Avg_3']
            importance = rf_model.feature_importances_
            
            feature_importance_df = pd.DataFrame({
                '特征': features,
                '重要性': importance
            }).sort_values('重要性', ascending=True)
            
            plt.figure(figsize=(10, 6))
            plt.barh(feature_importance_df['特征'], feature_importance_df['重要性'], color='steelblue')
            plt.xlabel('特征重要性')
            plt.title('随机森林特征重要性分析')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def predict_future(self, years=20):
        """
        未来预测
        """
        print(f"\n开始未来{years}年预测...")
        
        # 使用随机森林模型进行预测
        if '随机森林' not in self.results:
            print("错误: 没有找到训练好的模型")
            return None
        
        best_model = self.results['随机森林']['model']
        features = ['Year_Scaled', 'Emission_Lag1', 'Emission_Lag2', 'Moving_Avg_3']
        
        # 准备初始数据
        last_row = self.df_clean[features].iloc[-1:].copy()
        last_year = self.df_clean['Year'].iloc[-1]
        last_emission = self.df_clean['Emissions'].iloc[-1]
        
        future_predictions = []
        current_data = last_row.copy()
        
        for year in range(1, years + 1):
            current_year = last_year + year
            
            # 更新年份特征
            current_data['Year_Scaled'] = current_year - self.df['Year'].min()
            
            # 标准化并预测
            current_scaled = self.scaler.transform(current_data)
            pred_emission = best_model.predict(current_scaled)[0]
            future_predictions.append(pred_emission)
            
            # 更新滞后特征用于下一次预测
            if year < years:
                current_data['Emission_Lag2'] = current_data['Emission_Lag1']
                current_data['Emission_Lag1'] = pred_emission
                current_data['Moving_Avg_3'] = (
                    current_data['Emission_Lag2'] + current_data['Emission_Lag1'] + pred_emission
                ) / 3
        
        # 创建预测结果DataFrame
        future_df = pd.DataFrame({
            'Year': range(last_year + 1, last_year + years + 1),
            'Predicted_Emissions': future_predictions
        })
        
        print("未来碳排放预测结果:")
        print(future_df)
        
        # 可视化历史数据和未来预测
        self.plot_future_predictions(future_df, years)
        
        return future_df
    
    def plot_future_predictions(self, future_df, years):
        """
        绘制历史数据和未来预测
        """
        plt.figure(figsize=(14, 8))
        
        # 历史数据
        plt.plot(self.df['Year'], self.df['Emissions'], 'b-o', 
                label='历史数据', linewidth=2, markersize=4)
        
        # 未来预测
        plt.plot(future_df['Year'], future_df['Predicted_Emissions'], 'r--o', 
                label='预测数据', linewidth=2, markersize=4)
        
        plt.xlabel('年份', fontsize=12)
        plt.ylabel('碳排放量 (十亿吨)', fontsize=12)
        plt.title(f'全球碳排放量历史数据和未来{years}年预测', fontsize=14)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        
        # 添加标注
        plt.annotate(f'2023年: {self.df["Emissions"].iloc[-1]:.1f}十亿吨', 
                    xy=(2023, self.df["Emissions"].iloc[-1]), 
                    xytext=(1990, 35),
                    arrowprops=dict(arrowstyle='->', color='gray'),
                    fontsize=10)
        
        last_pred_year = future_df['Year'].iloc[-1]
        last_pred_emission = future_df['Predicted_Emissions'].iloc[-1]
        plt.annotate(f'{last_pred_year}年预测: {last_pred_emission:.1f}十亿吨', 
                    xy=(last_pred_year, last_pred_emission), 
                    xytext=(2025, 50),
                    arrowprops=dict(arrowstyle='->', color='red'),
                    fontsize=10)
        
        plt.tight_layout()
        plt.savefig('future_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_trends(self):
        """
        趋势分析
        """
        print("\n进行碳排放趋势分析...")
        print("=" * 50)
        
        periods = [
            (1750, 1850, "工业革命前"),
            (1850, 1950, "工业革命期"), 
            (1950, 2000, "快速发展期"),
            (2000, 2023, "21世纪")
        ]
        
        for start, end, period_name in periods:
            period_data = self.df[(self.df['Year'] >= start) & (self.df['Year'] <= end)]
            if len(period_data) > 1:
                start_emission = period_data['Emissions'].iloc[0]
                end_emission = period_data['Emissions'].iloc[-1]
                total_growth = end_emission - start_emission
                annual_growth = total_growth / (end - start)
                growth_rate = (end_emission / start_emission - 1) * 100
                
                print(f"{period_name} ({start}-{end}):")
                print(f"  起始: {start_emission:.2f}十亿吨")
                print(f"  结束: {end_emission:.2f}十亿吨") 
                print(f"  总增长: {total_growth:.2f}十亿吨")
                print(f"  年均增长: {annual_growth:.3f}十亿吨")
                print(f"  总增长率: {growth_rate:.1f}%")
                print()

def main():
    """
    主函数
    """
    # 初始化分析器
    analyzer = CarbonEmissionAnalyzer('data/GlobalCO2Emissions.csv')
    
    # 执行完整分析流程
    analyzer.explore_data()      # 数据探索
    analyzer.visualize_data()    # 数据可视化
    analyzer.prepare_features()  # 特征工程
    analyzer.build_models()      # 模型构建
    analyzer.evaluate_models()   # 模型评估
    analyzer.predict_future(20)  # 未来预测
    analyzer.analyze_trends()    # 趋势分析
    
    print("\n分析完成！所有图表已保存。")

if __name__ == "__main__":
    main()