# -*- coding: utf-8 -*-
"""
快递配送数据分析系统
功能：模拟快递配送数据，分析配送时效、区域差异、超时原因、快递员绩效
技术：Python + Pandas + Matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import random
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


class LogisticsDataGenerator:
    """快递配送数据生成器"""
    
    def __init__(self, num_records=100000):
        self.num_records = num_records
        self.regions = ['东城区', '西城区', '朝阳区', '海淀区', '丰台区', 
                        '石景山区', '通州区', '顺义区', '大兴区', '昌平区']
        self.courier_ids = [f'KY{str(i).zfill(4)}' for i in range(1, 201)]
        self.timeout_reasons = ['无', '天气', '交通', '分拣延迟', '其他']
        
    def generate_data(self):
        """生成模拟配送数据"""
        print(f"正在生成 {self.num_records} 条配送数据...")
        
        np.random.seed(42)
        random.seed(42)
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=90)
        
        data = []
        for i in range(self.num_records):
            tracking_no = f'SF{random.randint(100000000, 999999999)}'
            
            sender_region = random.choice(self.regions)
            receiver_region = random.choice(self.regions)
            
            is_same_city = sender_region == receiver_region
            
            send_time = start_date + timedelta(
                days=random.randint(0, 89),
                hours=random.randint(8, 20),
                minutes=random.randint(0, 59)
            )
            
            if is_same_city:
                base_hours = np.random.normal(12, 4)
                delivery_hours = max(2, min(base_hours, 48))
            else:
                base_hours = np.random.normal(28, 10)
                delivery_hours = max(8, min(base_hours, 96))
            
            if random.random() < 0.15:
                if is_same_city:
                    delivery_hours = np.random.uniform(25, 72)
                else:
                    delivery_hours = np.random.uniform(50, 120)
            
            sign_time = send_time + timedelta(hours=delivery_hours)
            
            timeout_threshold = 24 if is_same_city else 48
            is_timeout = delivery_hours > timeout_threshold
            
            if is_timeout:
                timeout_reason = np.random.choice(
                    self.timeout_reasons[1:], 
                    p=[0.25, 0.35, 0.30, 0.10]
                )
            else:
                timeout_reason = '无'
            
            courier_id = random.choice(self.courier_ids)
            
            data.append({
                '快递单号': tracking_no,
                '寄件区域': sender_region,
                '收件区域': receiver_region,
                '寄件时间': send_time,
                '签收时间': sign_time,
                '配送时长(小时)': round(delivery_hours, 2),
                '是否超时': '是' if is_timeout else '否',
                '超时原因': timeout_reason,
                '快递员ID': courier_id
            })
        
        df = pd.DataFrame(data)
        print(f"数据生成完成，共 {len(df)} 条记录")
        return df


class DataCleaner:
    """数据清洗器"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.original_count = len(df)
        self.clean_log = []
    
    def clean_data(self):
        """执行数据清洗"""
        print("\n" + "="*50)
        print("开始数据清洗...")
        print("="*50)
        
        self._handle_duplicates()
        self._handle_missing_values()
        self._handle_anomalies()
        
        self._print_clean_summary()
        return self.df
    
    def _handle_duplicates(self):
        """处理重复记录"""
        before = len(self.df)
        self.df = self.df.drop_duplicates(subset=['快递单号'], keep='first')
        after = len(self.df)
        removed = before - after
        if removed > 0:
            self.clean_log.append(f"删除重复记录: {removed} 条")
        print(f"重复记录处理: 删除 {removed} 条")
    
    def _handle_missing_values(self):
        """处理缺失值"""
        missing_count = self.df.isnull().sum().sum()
        if missing_count > 0:
            self.df = self.df.dropna()
            self.clean_log.append(f"删除缺失值记录: {missing_count} 条")
        print(f"缺失值处理: 删除 {missing_count} 条")
    
    def _handle_anomalies(self):
        """处理异常值"""
        before = len(self.df)
        
        self.df = self.df[self.df['签收时间'] > self.df['寄件时间']]
        
        self.df = self.df[self.df['配送时长(小时)'] <= 72]
        
        self.df = self.df[self.df['配送时长(小时)'] > 0]
        
        after = len(self.df)
        removed = before - after
        if removed > 0:
            self.clean_log.append(f"删除异常值记录: {removed} 条")
        print(f"异常值处理: 删除 {removed} 条 (签收时间早于寄件时间 或 配送时长>72小时)")
    
    def _print_clean_summary(self):
        """打印清洗摘要"""
        print("\n" + "-"*30)
        print("数据清洗摘要:")
        print(f"  原始记录数: {self.original_count}")
        print(f"  清洗后记录数: {len(self.df)}")
        print(f"  删除记录数: {self.original_count - len(self.df)}")
        print(f"  数据保留率: {len(self.df)/self.original_count*100:.2f}%")
        print("-"*30)


class StatisticsAnalyzer:
    """统计分析器"""
    
    def __init__(self, df):
        self.df = df
        self.stats = {}
    
    def analyze_all(self):
        """执行全部统计分析"""
        print("\n" + "="*50)
        print("开始统计分析...")
        print("="*50)
        
        self._overall_stats()
        self._region_stats()
        self._timeout_reason_stats()
        self._courier_performance()
        self._monthly_trend()
        
        return self.stats
    
    def _overall_stats(self):
        """整体统计"""
        print("\n【整体配送统计】")
        
        avg_duration = self.df['配送时长(小时)'].mean()
        timeout_rate = (self.df['是否超时'] == '是').sum() / len(self.df) * 100
        
        self.stats['整体统计'] = {
            '平均配送时长': round(avg_duration, 2),
            '超时率': round(timeout_rate, 2),
            '总配送量': len(self.df),
            '超时数量': (self.df['是否超时'] == '是').sum()
        }
        
        print(f"  平均配送时长: {avg_duration:.2f} 小时")
        print(f"  超时率: {timeout_rate:.2f}%")
        print(f"  总配送量: {len(self.df)} 件")
        print(f"  超时数量: {(self.df['是否超时'] == '是').sum()} 件")
    
    def _region_stats(self):
        """区域统计"""
        print("\n【区域配送统计】")
        
        sender_stats = self.df.groupby('寄件区域').agg({
            '配送时长(小时)': 'mean',
            '是否超时': lambda x: (x == '是').sum() / len(x) * 100
        }).round(2)
        sender_stats.columns = ['平均配送时长(小时)', '超时率(%)']
        
        receiver_stats = self.df.groupby('收件区域').agg({
            '配送时长(小时)': 'mean',
            '是否超时': lambda x: (x == '是').sum() / len(x) * 100
        }).round(2)
        receiver_stats.columns = ['平均配送时长(小时)', '超时率(%)']
        
        self.stats['寄件区域统计'] = sender_stats.to_dict('index')
        self.stats['收件区域统计'] = receiver_stats.to_dict('index')
        
        print("\n寄件区域统计:")
        print(sender_stats.to_string())
        print("\n收件区域统计:")
        print(receiver_stats.to_string())
    
    def _timeout_reason_stats(self):
        """超时原因统计"""
        print("\n【超时原因分布】")
        
        timeout_df = self.df[self.df['是否超时'] == '是']
        reason_dist = timeout_df['超时原因'].value_counts()
        reason_pct = (reason_dist / len(timeout_df) * 100).round(2)
        
        self.stats['超时原因分布'] = reason_pct.to_dict()
        
        for reason, pct in reason_pct.items():
            print(f"  {reason}: {pct}%")
    
    def _courier_performance(self):
        """快递员绩效分析"""
        print("\n【快递员绩效排名 TOP 10】")
        
        courier_stats = self.df.groupby('快递员ID').agg({
            '快递单号': 'count',
            '配送时长(小时)': 'mean',
            '是否超时': lambda x: (x == '是').sum() / len(x) * 100
        }).round(2)
        courier_stats.columns = ['配送量', '平均配送时长', '超时率']
        
        courier_stats['配送量得分'] = (courier_stats['配送量'] / courier_stats['配送量'].max() * 30).round(2)
        courier_stats['时效得分'] = ((1 - courier_stats['平均配送时长'] / courier_stats['平均配送时长'].max()) * 40).round(2)
        courier_stats['准时得分'] = ((100 - courier_stats['超时率']) / 100 * 30).round(2)
        courier_stats['综合得分'] = (courier_stats['配送量得分'] + courier_stats['时效得分'] + courier_stats['准时得分']).round(2)
        
        courier_ranking = courier_stats.sort_values('综合得分', ascending=False)
        
        self.stats['快递员绩效'] = courier_ranking.head(10).to_dict('index')
        
        print(courier_ranking[['配送量', '平均配送时长', '超时率', '综合得分']].head(10).to_string())
    
    def _monthly_trend(self):
        """月度趋势分析"""
        print("\n【月度配送时效趋势】")
        
        self.df['月份'] = self.df['寄件时间'].dt.to_period('M')
        monthly_stats = self.df.groupby('月份').agg({
            '配送时长(小时)': 'mean',
            '是否超时': lambda x: (x == '是').sum() / len(x) * 100
        }).round(2)
        monthly_stats.columns = ['平均配送时长', '超时率']
        
        self.stats['月度趋势'] = monthly_stats.to_dict('index')
        
        print(monthly_stats.to_string())


class Visualizer:
    """可视化器"""
    
    def __init__(self, df):
        self.df = df
        self.figsize = (12, 8)
        self.dpi = 300
    
    def create_all_charts(self):
        """生成所有图表"""
        print("\n" + "="*50)
        print("开始生成可视化图表...")
        print("="*50)
        
        self._plot_daily_trend()
        self._plot_region_heatmap()
        self._plot_region_timeout_bar()
        self._plot_timeout_reason_pie()
        
        print("\n所有图表已保存完成!")
    
    def _plot_daily_trend(self):
        """绘制每日配送时长和超时率趋势图"""
        print("\n生成图表1: 每日配送时效趋势图...")
        
        self.df['日期'] = self.df['寄件时间'].dt.date
        daily_stats = self.df.groupby('日期').agg({
            '配送时长(小时)': 'mean',
            '是否超时': lambda x: (x == '是').sum() / len(x) * 100
        }).reset_index()
        daily_stats.columns = ['日期', '平均配送时长', '超时率']
        
        fig, ax1 = plt.subplots(figsize=(14, 6))
        
        color1 = '#1f77b4'
        ax1.set_xlabel('日期', fontsize=12)
        ax1.set_ylabel('平均配送时长(小时)', color=color1, fontsize=12)
        ax1.plot(daily_stats['日期'], daily_stats['平均配送时长'], 
                 color=color1, linewidth=1.5, label='平均配送时长')
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.tick_params(axis='x', rotation=45)
        
        ax2 = ax1.twinx()
        color2 = '#d62728'
        ax2.set_ylabel('超时率(%)', color=color2, fontsize=12)
        ax2.plot(daily_stats['日期'], daily_stats['超时率'], 
                 color=color2, linewidth=1.5, linestyle='--', label='超时率')
        ax2.tick_params(axis='y', labelcolor=color2)
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        plt.title('近90天每日配送时效趋势', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('chart_01_daily_trend.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        print("  已保存: chart_01_daily_trend.png")
    
    def _plot_region_heatmap(self):
        """绘制寄件区域×收件区域配送时长热力图"""
        print("\n生成图表2: 区域配送时长热力图...")
        
        pivot_table = self.df.pivot_table(
            values='配送时长(小时)',
            index='寄件区域',
            columns='收件区域',
            aggfunc='mean'
        ).round(2)
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(pivot_table.values, cmap='RdYlGn_r', aspect='auto')
        
        ax.set_xticks(np.arange(len(pivot_table.columns)))
        ax.set_yticks(np.arange(len(pivot_table.index)))
        ax.set_xticklabels(pivot_table.columns, fontsize=10)
        ax.set_yticklabels(pivot_table.index, fontsize=10)
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        for i in range(len(pivot_table.index)):
            for j in range(len(pivot_table.columns)):
                text = ax.text(j, i, f'{pivot_table.values[i, j]:.1f}',
                              ha="center", va="center", color="black", fontsize=8)
        
        ax.set_xlabel('收件区域', fontsize=12)
        ax.set_ylabel('寄件区域', fontsize=12)
        ax.set_title('寄件区域×收件区域平均配送时长热力图(小时)', fontsize=14, fontweight='bold')
        
        cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.set_ylabel('配送时长(小时)', rotation=-90, va="bottom", fontsize=11)
        
        plt.tight_layout()
        plt.savefig('chart_02_region_heatmap.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        print("  已保存: chart_02_region_heatmap.png")
    
    def _plot_region_timeout_bar(self):
        """绘制不同区域超时率分组柱状图"""
        print("\n生成图表3: 区域超时率对比柱状图...")
        
        sender_timeout = self.df.groupby('寄件区域').apply(
            lambda x: (x['是否超时'] == '是').sum() / len(x) * 100
        ).round(2)
        
        receiver_timeout = self.df.groupby('收件区域').apply(
            lambda x: (x['是否超时'] == '是').sum() / len(x) * 100
        ).round(2)
        
        regions = self.df['寄件区域'].unique()
        x = np.arange(len(regions))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        bars1 = ax.bar(x - width/2, [sender_timeout[r] for r in regions], 
                       width, label='寄件区域超时率', color='#3498db')
        bars2 = ax.bar(x + width/2, [receiver_timeout[r] for r in regions], 
                       width, label='收件区域超时率', color='#e74c3c')
        
        ax.set_xlabel('区域', fontsize=12)
        ax.set_ylabel('超时率(%)', fontsize=12)
        ax.set_title('不同区域超时率对比', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(regions, rotation=45, ha='right')
        ax.legend()
        
        def autolabel(bars):
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}%',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)
        
        autolabel(bars1)
        autolabel(bars2)
        
        ax.axhline(y=self.df['是否超时'].eq('是').mean() * 100, 
                   color='gray', linestyle='--', linewidth=1, label='整体超时率')
        
        plt.tight_layout()
        plt.savefig('chart_03_region_timeout.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        print("  已保存: chart_03_region_timeout.png")
    
    def _plot_timeout_reason_pie(self):
        """绘制超时原因分布饼图"""
        print("\n生成图表4: 超时原因分布饼图...")
        
        timeout_df = self.df[self.df['是否超时'] == '是']
        reason_counts = timeout_df['超时原因'].value_counts()
        
        colors = ['#e74c3c', '#f39c12', '#3498db', '#9b59b6', '#1abc9c']
        explode = (0.05, 0.02, 0.02, 0.02, 0.02)[:len(reason_counts)]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        wedges, texts, autotexts = ax.pie(
            reason_counts.values,
            labels=reason_counts.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=colors[:len(reason_counts)],
            explode=explode,
            shadow=True,
            textprops={'fontsize': 12}
        )
        
        for autotext in autotexts:
            autotext.set_fontsize(11)
            autotext.set_fontweight('bold')
        
        ax.set_title('超时原因分布', fontsize=14, fontweight='bold', pad=20)
        
        legend_labels = [f'{reason}: {count}件' for reason, count in reason_counts.items()]
        ax.legend(wedges, legend_labels, title="超时原因", 
                  loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
        
        plt.tight_layout()
        plt.savefig('chart_04_timeout_reason.png', dpi=self.dpi, bbox_inches='tight')
        plt.close()
        print("  已保存: chart_04_timeout_reason.png")


def main():
    """主函数"""
    print("="*60)
    print("        快递配送数据分析系统")
    print("="*60)
    
    generator = LogisticsDataGenerator(num_records=100000)
    df = generator.generate_data()
    
    cleaner = DataCleaner(df)
    df_clean = cleaner.clean_data()
    
    analyzer = StatisticsAnalyzer(df_clean)
    stats = analyzer.analyze_all()
    
    visualizer = Visualizer(df_clean)
    visualizer.create_all_charts()
    
    print("\n" + "="*60)
    print("        分析完成!")
    print("="*60)
    print("\n输出文件:")
    print("  - chart_01_daily_trend.png (每日配送时效趋势)")
    print("  - chart_02_region_heatmap.png (区域配送时长热力图)")
    print("  - chart_03_region_timeout.png (区域超时率对比)")
    print("  - chart_04_timeout_reason.png (超时原因分布)")
    print("="*60)


if __name__ == '__main__':
    main()
