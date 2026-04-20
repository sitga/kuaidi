"""
快递配送数据分析系统
功能：模拟快递配送数据，进行数据清洗、统计分析和可视化
作者：AI Assistant
日期：2026-04-20
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from datetime import datetime, timedelta
import random
import os

# 设置中文字体（Windows系统）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


class LogisticsDataGenerator:
    """快递数据生成器"""
    
    def __init__(self, n_records=100000):
        self.n_records = n_records
        self.regions = ['北京', '上海', '广州', '深圳', '杭州', '南京', '成都', '武汉', '西安', '重庆']
        self.delay_reasons = ['无', '天气', '交通', '分拣延迟', '其他']
        np.random.seed(42)
        random.seed(42)
    
    def generate_tracking_number(self):
        """生成快递单号：SF + 12位数字"""
        return 'SF' + ''.join([str(random.randint(0, 9)) for _ in range(12)])
    
    def generate_data(self):
        """生成模拟快递数据"""
        print("=" * 60)
        print("开始生成快递配送数据...")
        print("=" * 60)
        
        data = []
        base_date = datetime(2026, 1, 1)
        
        # 生成快递员ID池（200名快递员）
        courier_ids = [f'C{str(i).zfill(4)}' for i in range(1, 201)]
        
        for i in range(self.n_records):
            # 生成寄件和收件区域
            sender_region = random.choice(self.regions)
            receiver_region = random.choice(self.regions)
            
            # 判断是否为同城配送
            is_same_city = sender_region == receiver_region
            
            # 生成寄件时间（近90天内）
            days_offset = random.randint(0, 89)
            hours_offset = random.randint(8, 20)
            minutes_offset = random.randint(0, 59)
            send_time = base_date + timedelta(days=days_offset, hours=hours_offset, minutes=minutes_offset)
            
            # 生成配送时长（小时）
            # 同城：6-30小时，跨城：12-60小时
            if is_same_city:
                delivery_hours = np.random.normal(18, 5)
                delivery_hours = max(6, min(delivery_hours, 36))
            else:
                delivery_hours = np.random.normal(36, 10)
                delivery_hours = max(12, min(delivery_hours, 72))
            
            # 添加一些异常值（约2%）
            if random.random() < 0.02:
                delivery_hours = random.uniform(72, 120)  # 超长配送
            
            delivery_hours = round(delivery_hours, 2)
            
            # 计算签收时间
            delivery_duration = timedelta(hours=delivery_hours)
            receive_time = send_time + delivery_duration
            
            # 判断是否超时
            # 同城>24小时，跨城>48小时
            timeout_threshold = 24 if is_same_city else 48
            is_timeout = delivery_hours > timeout_threshold
            
            # 确定超时原因
            if is_timeout:
                # 根据权重选择超时原因
                weights = [0, 0.25, 0.30, 0.30, 0.15]  # 无、天气、交通、分拣延迟、其他
                delay_reason = np.random.choice(self.delay_reasons, p=weights)
            else:
                delay_reason = '无'
            
            # 选择快递员
            courier_id = random.choice(courier_ids)
            
            # 构建记录
            record = {
                '快递单号': self.generate_tracking_number(),
                '寄件区域': sender_region,
                '收件区域': receiver_region,
                '寄件时间': send_time,
                '签收时间': receive_time,
                '配送时长_小时': delivery_hours,
                '是否超时': is_timeout,
                '超时原因': delay_reason,
                '快递员ID': courier_id
            }
            data.append(record)
            
            # 进度显示
            if (i + 1) % 20000 == 0:
                print(f"已生成 {(i + 1) / self.n_records * 100:.1f}% 的数据...")
        
        df = pd.DataFrame(data)
        print(f"\n数据生成完成！共生成 {len(df)} 条记录")
        return df


class DataCleaner:
    """数据清洗器"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.original_count = len(df)
    
    def clean(self):
        """执行数据清洗"""
        print("\n" + "=" * 60)
        print("开始数据清洗...")
        print("=" * 60)
        
        # 1. 处理缺失值
        missing_before = self.df.isnull().sum().sum()
        self.df = self.df.dropna()
        missing_after = self.df.isnull().sum().sum()
        print(f"\n1. 缺失值处理:")
        print(f"   - 清洗前缺失值数量: {missing_before}")
        print(f"   - 清洗后缺失值数量: {missing_after}")
        print(f"   - 删除记录数: {self.original_count - len(self.df)}")
        
        # 2. 处理异常值
        abnormal_count = 0
        
        # 2.1 配送时长 > 72小时（极端异常）
        extreme_delivery = self.df['配送时长_小时'] > 72
        extreme_count = extreme_delivery.sum()
        
        # 2.2 签收时间早于寄件时间
        time_invalid = self.df['签收时间'] < self.df['寄件时间']
        time_invalid_count = time_invalid.sum()
        
        # 2.3 配送时长 <= 0
        non_positive = self.df['配送时长_小时'] <= 0
        non_positive_count = non_positive.sum()
        
        # 删除异常记录
        valid_mask = ~(extreme_delivery | time_invalid | non_positive)
        abnormal_count = len(self.df) - valid_mask.sum()
        self.df = self.df[valid_mask].copy()
        
        print(f"\n2. 异常值处理:")
        print(f"   - 配送时长>72小时: {extreme_count} 条")
        print(f"   - 签收时间早于寄件时间: {time_invalid_count} 条")
        print(f"   - 配送时长<=0: {non_positive_count} 条")
        print(f"   - 共删除异常记录: {abnormal_count} 条")
        
        # 3. 处理重复记录
        duplicate_count = self.df.duplicated(subset=['快递单号']).sum()
        self.df = self.df.drop_duplicates(subset=['快递单号'], keep='first')
        print(f"\n3. 重复记录处理:")
        print(f"   - 发现重复单号: {duplicate_count} 条")
        print(f"   - 已删除重复记录")
        
        # 4. 数据类型转换和校验
        self.df['是否超时'] = self.df['是否超时'].astype(bool)
        self.df['寄件日期'] = self.df['寄件时间'].dt.date
        self.df['月份'] = self.df['寄件时间'].dt.to_period('M').astype(str)
        
        # 重新校验超时标记
        self.df['是否同城'] = self.df['寄件区域'] == self.df['收件区域']
        self.df['超时阈值'] = self.df['是否同城'].apply(lambda x: 24 if x else 48)
        self.df['是否超时'] = self.df['配送时长_小时'] > self.df['超时阈值']
        
        # 更新超时原因
        self.df.loc[~self.df['是否超时'], '超时原因'] = '无'
        
        print(f"\n4. 数据校验:")
        print(f"   - 重新校验超时标记完成")
        
        # 清洗结果汇总
        final_count = len(self.df)
        removed_count = self.original_count - final_count
        print(f"\n" + "=" * 60)
        print("数据清洗完成!")
        print(f"原始记录数: {self.original_count}")
        print(f"清洗后记录数: {final_count}")
        print(f"删除记录总数: {removed_count} ({removed_count/self.original_count*100:.2f}%)")
        print("=" * 60)
        
        return self.df


class LogisticsAnalyzer:
    """物流数据分析器"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.results = {}
    
    def analyze(self):
        """执行全部分析"""
        print("\n" + "=" * 60)
        print("开始统计分析...")
        print("=" * 60)
        
        self._analyze_overall()
        self._analyze_regional()
        self._analyze_delay_reasons()
        self._analyze_courier_performance()
        self._analyze_monthly_trend()
        
        return self.results
    
    def _analyze_overall(self):
        """整体统计分析"""
        avg_delivery_time = self.df['配送时长_小时'].mean()
        timeout_rate = self.df['是否超时'].mean() * 100
        total_orders = len(self.df)
        timeout_orders = self.df['是否超时'].sum()
        
        self.results['overall'] = {
            '总订单数': total_orders,
            '平均配送时长_小时': round(avg_delivery_time, 2),
            '超时订单数': int(timeout_orders),
            '超时率_百分比': round(timeout_rate, 2)
        }
        
        print("\n【整体统计指标】")
        print(f"  总订单数: {total_orders:,}")
        print(f"  平均配送时长: {avg_delivery_time:.2f} 小时")
        print(f"  超时订单数: {int(timeout_orders):,}")
        print(f"  超时率: {timeout_rate:.2f}%")
    
    def _analyze_regional(self):
        """区域配送分析"""
        # 按寄件区域统计
        sender_stats = self.df.groupby('寄件区域').agg({
            '配送时长_小时': 'mean',
            '是否超时': 'mean',
            '快递单号': 'count'
        }).rename(columns={'快递单号': '订单数'})
        sender_stats['超时率'] = sender_stats['是否超时'] * 100
        sender_stats = sender_stats.round(2)
        
        # 按收件区域统计
        receiver_stats = self.df.groupby('收件区域').agg({
            '配送时长_小时': 'mean',
            '是否超时': 'mean',
            '快递单号': 'count'
        }).rename(columns={'快递单号': '订单数'})
        receiver_stats['超时率'] = receiver_stats['是否超时'] * 100
        receiver_stats = receiver_stats.round(2)
        
        # 同城vs跨城
        city_type_stats = self.df.groupby('是否同城').agg({
            '配送时长_小时': 'mean',
            '是否超时': 'mean',
            '快递单号': 'count'
        }).rename(columns={'快递单号': '订单数'})
        city_type_stats['超时率'] = city_type_stats['是否超时'] * 100
        city_type_stats.index = ['跨城', '同城']
        city_type_stats = city_type_stats.round(2)
        
        self.results['regional'] = {
            '寄件区域统计': sender_stats,
            '收件区域统计': receiver_stats,
            '配送类型统计': city_type_stats
        }
        
        print("\n【区域配送分析】")
        print("\n  寄件区域统计:")
        print(sender_stats.to_string())
        print("\n  收件区域统计:")
        print(receiver_stats.to_string())
        print("\n  同城vs跨城统计:")
        print(city_type_stats.to_string())
    
    def _analyze_delay_reasons(self):
        """超时原因分析"""
        delay_stats = self.df[self.df['是否超时'] == True]['超时原因'].value_counts()
        delay_percentages = self.df[self.df['是否超时'] == True]['超时原因'].value_counts(normalize=True) * 100
        
        delay_analysis = pd.DataFrame({
            '数量': delay_stats,
            '占比_百分比': delay_percentages.round(2)
        })
        
        self.results['delay_reasons'] = delay_analysis
        
        print("\n【超时原因分析】")
        print(delay_analysis.to_string())
    
    def _analyze_courier_performance(self):
        """快递员绩效分析"""
        courier_stats = self.df.groupby('快递员ID').agg({
            '快递单号': 'count',
            '配送时长_小时': 'mean',
            '是否超时': 'mean'
        }).rename(columns={
            '快递单号': '配送量',
            '配送时长_小时': '平均配送时长',
            '是否超时': '超时率'
        })
        
        # 只统计配送量>=50的快递员
        courier_stats = courier_stats[courier_stats['配送量'] >= 50]
        
        # 计算综合评分
        # 评分标准：配送量权重40%，时效权重35%，超时率权重25%
        # 配送量得分（越高越好）
        courier_stats['配送量得分'] = (courier_stats['配送量'] - courier_stats['配送量'].min()) / \
                                    (courier_stats['配送量'].max() - courier_stats['配送量'].min()) * 100
        
        # 时效得分（越低越好）
        courier_stats['时效得分'] = (courier_stats['平均配送时长'].max() - courier_stats['平均配送时长']) / \
                                   (courier_stats['平均配送时长'].max() - courier_stats['平均配送时长'].min()) * 100
        
        # 超时率得分（越低越好）
        courier_stats['超时率得分'] = (courier_stats['超时率'].max() - courier_stats['超时率']) / \
                                     (courier_stats['超时率'].max() - courier_stats['超时率'].min()) * 100
        
        # 综合评分
        courier_stats['综合评分'] = (
            courier_stats['配送量得分'] * 0.4 +
            courier_stats['时效得分'] * 0.35 +
            courier_stats['超时率得分'] * 0.25
        ).round(2)
        
        # 排名
        courier_stats = courier_stats.sort_values('综合评分', ascending=False)
        courier_stats['排名'] = range(1, len(courier_stats) + 1)
        
        # 保留需要的列
        courier_stats = courier_stats[['排名', '配送量', '平均配送时长', '超时率', '综合评分']]
        courier_stats['超时率'] = (courier_stats['超时率'] * 100).round(2)
        courier_stats['平均配送时长'] = courier_stats['平均配送时长'].round(2)
        
        self.results['courier_performance'] = courier_stats
        
        print("\n【快递员绩效排名（前20名）】")
        print(courier_stats.head(20).to_string())
        print(f"\n  参与排名的快递员总数: {len(courier_stats)}")
    
    def _analyze_monthly_trend(self):
        """月度趋势分析"""
        monthly_stats = self.df.groupby('月份').agg({
            '配送时长_小时': 'mean',
            '是否超时': 'mean',
            '快递单号': 'count'
        }).rename(columns={'快递单号': '订单数'})
        monthly_stats['超时率'] = (monthly_stats['是否超时'] * 100).round(2)
        monthly_stats['平均配送时长'] = monthly_stats['配送时长_小时'].round(2)
        
        self.results['monthly_trend'] = monthly_stats
        
        print("\n【月度配送趋势】")
        print(monthly_stats[['订单数', '平均配送时长', '超时率']].to_string())


class LogisticsVisualizer:
    """物流数据可视化器"""
    
    def __init__(self, df, results, output_dir='./output'):
        self.df = df
        self.results = results
        self.output_dir = output_dir
        
        # 创建输出目录
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def visualize_all(self):
        """生成所有可视化图表"""
        print("\n" + "=" * 60)
        print("开始生成可视化图表...")
        print("=" * 60)
        
        self._plot_daily_trend()
        self._plot_heatmap()
        self._plot_regional_comparison()
        self._plot_delay_reasons()
        
        print(f"\n所有图表已保存到: {os.path.abspath(self.output_dir)}")
    
    def _plot_daily_trend(self):
        """绘制每日配送趋势图（双Y轴）"""
        print("\n  生成图表1: 近90天每日配送趋势...")
        
        # 按日期聚合数据
        daily_stats = self.df.groupby('寄件日期').agg({
            '配送时长_小时': 'mean',
            '是否超时': 'mean'
        }).reset_index()
        daily_stats['寄件日期'] = pd.to_datetime(daily_stats['寄件日期'])
        daily_stats = daily_stats.sort_values('寄件日期')
        daily_stats['超时率'] = daily_stats['是否超时'] * 100
        
        # 创建图表
        fig, ax1 = plt.subplots(figsize=(14, 6))
        
        # 左Y轴 - 配送时长
        color1 = '#2E86AB'
        ax1.set_xlabel('日期', fontsize=12)
        ax1.set_ylabel('平均配送时长（小时）', color=color1, fontsize=12)
        line1 = ax1.plot(daily_stats['寄件日期'], daily_stats['配送时长_小时'], 
                         color=color1, linewidth=2, label='平均配送时长', marker='o', markersize=3)
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(True, alpha=0.3)
        
        # 右Y轴 - 超时率
        ax2 = ax1.twinx()
        color2 = '#A23B72'
        ax2.set_ylabel('超时率（%）', color=color2, fontsize=12)
        line2 = ax2.plot(daily_stats['寄件日期'], daily_stats['超时率'], 
                         color=color2, linewidth=2, label='超时率', marker='s', markersize=3, linestyle='--')
        ax2.tick_params(axis='y', labelcolor=color2)
        
        # 设置标题和图例
        plt.title('近90天每日平均配送时长与超时率趋势', fontsize=14, fontweight='bold')
        
        # 合并图例
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        # 旋转x轴标签
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # 保存图表
        output_path = os.path.join(self.output_dir, 'daily_trend.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"     已保存: {output_path}")
    
    def _plot_heatmap(self):
        """绘制区域配送时长热力图"""
        print("\n  生成图表2: 寄件-收件区域配送时长热力图...")
        
        # 创建区域配送时长矩阵
        heatmap_data = self.df.groupby(['寄件区域', '收件区域'])['配送时长_小时'].mean().unstack()
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # 绘制热力图
        im = ax.imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto')
        
        # 设置坐标轴
        ax.set_xticks(np.arange(len(heatmap_data.columns)))
        ax.set_yticks(np.arange(len(heatmap_data.index)))
        ax.set_xticklabels(heatmap_data.columns)
        ax.set_yticklabels(heatmap_data.index)
        
        # 旋转x轴标签
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        # 添加数值标注
        for i in range(len(heatmap_data.index)):
            for j in range(len(heatmap_data.columns)):
                text = ax.text(j, i, f'{heatmap_data.values[i, j]:.1f}',
                              ha="center", va="center", color="black", fontsize=9)
        
        # 添加颜色条
        cbar = ax.figure.colorbar(im, ax=ax, shrink=0.8)
        cbar.ax.set_ylabel('平均配送时长（小时）', rotation=-90, va="bottom", fontsize=11)
        
        # 设置标题
        ax.set_title('寄件区域 × 收件区域 平均配送时长热力图', fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('收件区域', fontsize=12)
        ax.set_ylabel('寄件区域', fontsize=12)
        
        plt.tight_layout()
        
        # 保存图表
        output_path = os.path.join(self.output_dir, 'regional_heatmap.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"     已保存: {output_path}")
    
    def _plot_regional_comparison(self):
        """绘制区域超时率对比图"""
        print("\n  生成图表3: 不同区域超时率对比...")
        
        # 获取区域超时率数据
        sender_timeout = self.results['regional']['寄件区域统计']['超时率'].sort_values(ascending=False)
        receiver_timeout = self.results['regional']['收件区域统计']['超时率'].sort_values(ascending=False)
        
        # 创建图表
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # 寄件区域超时率
        ax1 = axes[0]
        colors1 = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(sender_timeout)))
        bars1 = ax1.bar(sender_timeout.index, sender_timeout.values, color=colors1, edgecolor='black', linewidth=0.5)
        ax1.set_title('各寄件区域超时率对比', fontsize=13, fontweight='bold')
        ax1.set_xlabel('寄件区域', fontsize=11)
        ax1.set_ylabel('超时率（%）', fontsize=11)
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # 收件区域超时率
        ax2 = axes[1]
        colors2 = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(receiver_timeout)))
        bars2 = ax2.bar(receiver_timeout.index, receiver_timeout.values, color=colors2, edgecolor='black', linewidth=0.5)
        ax2.set_title('各收件区域超时率对比', fontsize=13, fontweight='bold')
        ax2.set_xlabel('收件区域', fontsize=11)
        ax2.set_ylabel('超时率（%）', fontsize=11)
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        # 保存图表
        output_path = os.path.join(self.output_dir, 'regional_timeout_comparison.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"     已保存: {output_path}")
    
    def _plot_delay_reasons(self):
        """绘制超时原因分布饼图"""
        print("\n  生成图表4: 超时原因分布饼图...")
        
        # 获取超时原因数据（排除"无"）
        delay_data = self.results['delay_reasons']
        if '无' in delay_data.index:
            delay_data = delay_data.drop('无')
        
        # 创建图表
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 颜色方案
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        explode = (0.05, 0.05, 0.05, 0.05)  # 突出显示
        
        # 绘制饼图
        wedges, texts, autotexts = ax.pie(
            delay_data['数量'],
            labels=delay_data.index,
            autopct='%1.1f%%',
            startangle=90,
            colors=colors,
            explode=explode,
            shadow=True,
            textprops={'fontsize': 11}
        )
        
        # 设置百分比文字样式
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
            autotext.set_fontsize(12)
        
        # 设置标题
        ax.set_title('超时原因分布', fontsize=14, fontweight='bold', pad=20)
        
        # 添加图例
        legend_labels = [f'{idx}: {row["数量"]}单 ({row["占比_百分比"]:.1f}%)' 
                        for idx, row in delay_data.iterrows()]
        ax.legend(wedges, legend_labels, title="超时原因详情", loc="center left", 
                 bbox_to_anchor=(1, 0, 0.5, 1), fontsize=10)
        
        plt.tight_layout()
        
        # 保存图表
        output_path = os.path.join(self.output_dir, 'delay_reasons_pie.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"     已保存: {output_path}")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("       快递配送数据分析系统")
    print("=" * 60)
    
    # 1. 生成数据
    generator = LogisticsDataGenerator(n_records=100000)
    raw_data = generator.generate_data()
    
    # 2. 数据清洗
    cleaner = DataCleaner(raw_data)
    clean_data = cleaner.clean()
    
    # 3. 数据分析
    analyzer = LogisticsAnalyzer(clean_data)
    results = analyzer.analyze()
    
    # 4. 数据可视化
    visualizer = LogisticsVisualizer(clean_data, results)
    visualizer.visualize_all()
    
    print("\n" + "=" * 60)
    print("       分析完成！")
    print("=" * 60)
    print("\n输出文件:")
    print("  - 图表文件保存在 ./output/ 目录下")
    print("    1. daily_trend.png - 近90天每日配送趋势")
    print("    2. regional_heatmap.png - 区域配送时长热力图")
    print("    3. regional_timeout_comparison.png - 区域超时率对比")
    print("    4. delay_reasons_pie.png - 超时原因分布")
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
