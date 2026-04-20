# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

def generate_logistics_data(n_records=100000):
    print("=" * 60)
    print("正在生成配送数据...")
    print("=" * 60)
    
    regions = ['北京', '上海', '广州', '深圳', '杭州', '南京', '成都', '武汉', '西安', '天津']
    courier_ids = [f'C{i:03d}' for i in range(1, 51)]
    timeout_reasons = ['无', '天气', '交通', '分拣延迟', '其他']
    
    data = []
    start_date = datetime.now() - timedelta(days=90)
    
    for i in range(n_records):
        send_region = random.choice(regions)
        receive_region = random.choice(regions)
        
        send_time = start_date + timedelta(
            days=random.randint(0, 89),
            hours=random.randint(6, 22),
            minutes=random.randint(0, 59)
        )
        
        is_same_city = send_region == receive_region
        
        if is_same_city:
            base_hours = random.gauss(12, 4)
        else:
            base_hours = random.gauss(30, 8)
        
        base_hours = max(2, base_hours)
        
        is_timeout = False
        if is_same_city and base_hours > 24:
            is_timeout = True
        elif not is_same_city and base_hours > 48:
            is_timeout = True
        
        if random.random() < 0.08:
            extra_hours = random.uniform(5, 30)
            base_hours += extra_hours
            is_timeout = True
        
        delivery_hours = round(base_hours, 2)
        receive_time = send_time + timedelta(hours=delivery_hours)
        
        if is_timeout:
            reason_weights = [0, 0.25, 0.35, 0.30, 0.10]
            timeout_reason = random.choices(timeout_reasons, weights=reason_weights)[0]
        else:
            timeout_reason = '无'
        
        if random.random() < 0.01:
            delivery_hours = np.nan
        if random.random() < 0.005:
            delivery_hours = random.uniform(80, 200)
        if random.random() < 0.003:
            receive_time = send_time - timedelta(hours=random.uniform(1, 10))
        
        data.append({
            '快递单号': f'KD{(i+1):08d}',
            '寄件区域': send_region,
            '收件区域': receive_region,
            '寄件时间': send_time,
            '签收时间': receive_time,
            '配送时长（小时）': delivery_hours,
            '是否超时': is_timeout,
            '超时原因': timeout_reason,
            '快递员ID': random.choice(courier_ids)
        })
    
    df = pd.DataFrame(data)
    
    if n_records > 100:
        duplicate_indices = random.sample(range(n_records), 50)
        for idx in duplicate_indices:
            df = pd.concat([df, df.iloc[idx:idx+1]], ignore_index=True)
    
    print(f"数据生成完成，共 {len(df)} 条记录")
    return df

def clean_data(df):
    print("\n" + "=" * 60)
    print("开始数据清洗...")
    print("=" * 60)
    
    initial_count = len(df)
    print(f"清洗前记录数: {initial_count}")
    
    df = df.drop_duplicates(subset=['快递单号'], keep='first')
    dedup_count = initial_count - len(df)
    print(f"移除重复记录: {dedup_count} 条")
    
    df = df.dropna(subset=['配送时长（小时）'])
    nan_count = initial_count - dedup_count - len(df)
    print(f"移除缺失值记录: {nan_count} 条")
    
    df = df[df['配送时长（小时）'] <= 72]
    abnormal_hours_count = initial_count - dedup_count - nan_count - len(df)
    print(f"移除配送时长异常(>72小时)记录: {abnormal_hours_count} 条")
    
    df = df[df['签收时间'] >= df['寄件时间']]
    abnormal_time_count = initial_count - dedup_count - nan_count - abnormal_hours_count - len(df)
    print(f"移除签收时间早于寄件时间记录: {abnormal_time_count} 条")
    
    df['是否同城'] = df['寄件区域'] == df['收件区域']
    
    def check_timeout(row):
        if row['是否同城']:
            return row['配送时长（小时）'] > 24
        else:
            return row['配送时长（小时）'] > 48
    
    df['是否超时'] = df.apply(check_timeout, axis=1)
    
    df.loc[~df['是否超时'], '超时原因'] = '无'
    
    final_count = len(df)
    print(f"\n清洗完成，剩余 {final_count} 条记录")
    print(f"总移除记录数: {initial_count - final_count} 条")
    
    return df

def statistical_analysis(df):
    print("\n" + "=" * 60)
    print("统计分析结果")
    print("=" * 60)
    
    avg_delivery = df['配送时长（小时）'].mean()
    timeout_rate = df['是否超时'].mean() * 100
    
    print(f"\n【整体统计】")
    print(f"平均配送时长: {avg_delivery:.2f} 小时")
    print(f"整体超时率: {timeout_rate:.2f}%")
    print(f"总配送单数: {len(df)}")
    print(f"超时单数: {df['是否超时'].sum()}")
    
    print(f"\n【区域配送分析 - 按寄件区域】")
    send_region_stats = df.groupby('寄件区域').agg({
        '配送时长（小时）': 'mean',
        '是否超时': ['mean', 'count']
    }).round(4)
    send_region_stats.columns = ['平均配送时长', '超时率', '配送量']
    send_region_stats['超时率'] = send_region_stats['超时率'] * 100
    send_region_stats = send_region_stats.sort_values('超时率', ascending=False)
    print(send_region_stats.round(2))
    
    print(f"\n【超时原因分布】")
    timeout_reason_dist = df[df['超时原因'] != '无']['超时原因'].value_counts(normalize=True) * 100
    print(timeout_reason_dist.round(2))
    
    print(f"\n【快递员绩效排名 TOP 10】")
    courier_stats = df.groupby('快递员ID').agg({
        '快递单号': 'count',
        '配送时长（小时）': 'mean',
        '是否超时': 'mean'
    }).round(4)
    courier_stats.columns = ['配送量', '平均配送时长', '超时率']
    courier_stats['超时率'] = courier_stats['超时率'] * 100
    
    max_volume = courier_stats['配送量'].max()
    courier_stats['配送量得分'] = (courier_stats['配送量'] / max_volume) * 40
    max_duration = courier_stats['平均配送时长'].max()
    courier_stats['时效得分'] = (1 - courier_stats['平均配送时长'] / max_duration) * 30
    max_timeout = courier_stats['超时率'].max() if courier_stats['超时率'].max() > 0 else 1
    courier_stats['超时得分'] = (1 - courier_stats['超时率'] / max_timeout) * 30
    courier_stats['综合评分'] = courier_stats['配送量得分'] + courier_stats['时效得分'] + courier_stats['超时得分']
    
    courier_ranking = courier_stats.sort_values('综合评分', ascending=False)
    print(courier_ranking[['配送量', '平均配送时长', '超时率', '综合评分']].head(10).round(2))
    
    print(f"\n【月度配送时效趋势】")
    df['月份'] = df['寄件时间'].dt.to_period('M')
    monthly_stats = df.groupby('月份').agg({
        '配送时长（小时）': 'mean',
        '是否超时': 'mean'
    }).round(4)
    monthly_stats.columns = ['平均配送时长', '超时率']
    monthly_stats['超时率'] = monthly_stats['超时率'] * 100
    print(monthly_stats.round(2))
    
    return send_region_stats, timeout_reason_dist, courier_ranking, monthly_stats

def create_visualizations(df):
    print("\n" + "=" * 60)
    print("正在生成可视化图表...")
    print("=" * 60)
    
    print("1. 生成折线图：每日平均配送时长+超时率双Y轴趋势")
    df['日期'] = df['寄件时间'].dt.date
    daily_stats = df.groupby('日期').agg({
        '配送时长（小时）': 'mean',
        '是否超时': 'mean'
    }).reset_index()
    
    fig, ax1 = plt.subplots(figsize=(16, 8), dpi=300)
    
    color1 = '#2E86AB'
    ax1.set_xlabel('日期', fontsize=12)
    ax1.set_ylabel('平均配送时长(小时)', color=color1, fontsize=12)
    line1 = ax1.plot(daily_stats['日期'], daily_stats['配送时长（小时）'], color=color1, 
                     linewidth=2, marker='o', markersize=3, label='平均配送时长')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.tick_params(axis='x', rotation=45, labelsize=8)
    
    ax2 = ax1.twinx()
    color2 = '#A23B72'
    ax2.set_ylabel('超时率(%)', color=color2, fontsize=12)
    line2 = ax2.plot(daily_stats['日期'], daily_stats['是否超时'] * 100, color=color2,
                     linewidth=2, marker='s', markersize=3, label='超时率')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper left')
    
    plt.title('近90天每日平均配送时长与超时率趋势', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('daily_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("2. 生成热力图：寄件区域×收件区域的平均配送时长矩阵")
    regions = sorted(df['寄件区域'].unique())
    heatmap_data = df.pivot_table(
        index='寄件区域', 
        columns='收件区域', 
        values='配送时长（小时）',
        aggfunc='mean'
    ).reindex(index=regions, columns=regions)
    
    fig, ax = plt.subplots(figsize=(12, 10), dpi=300)
    im = ax.imshow(heatmap_data.values, cmap='YlOrRd')
    
    ax.set_xticks(np.arange(len(regions)))
    ax.set_yticks(np.arange(len(regions)))
    ax.set_xticklabels(regions)
    ax.set_yticklabels(regions)
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    for i in range(len(regions)):
        for j in range(len(regions)):
            text = ax.text(j, i, f'{heatmap_data.values[i, j]:.1f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.set_label('平均配送时长(小时)')
    
    ax.set_title('寄件区域×收件区域 平均配送时长热力图', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('region_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("3. 生成分组柱状图：不同区域的超时率对比")
    region_stats = df.groupby('寄件区域').agg({
        '是否超时': 'mean',
        '是否同城': lambda x: x.sum() / len(x)
    }) * 100
    
    fig, ax = plt.subplots(figsize=(14, 8), dpi=300)
    x = np.arange(len(region_stats.index))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, region_stats['是否超时'], width, 
                   label='超时率(%)', color='#E63946', alpha=0.8)
    bars2 = ax.bar(x + width/2, region_stats['是否同城'], width,
                   label='同城配送占比(%)', color='#457B9D', alpha=0.8)
    
    ax.set_xlabel('寄件区域', fontsize=12)
    ax.set_ylabel('百分比(%)', fontsize=12)
    ax.set_title('不同区域超时率与同城配送占比对比', fontsize=14, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(region_stats.index)
    ax.legend()
    
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('region_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("4. 生成饼图：超时原因分布")
    timeout_data = df[df['超时原因'] != '无']['超时原因'].value_counts()
    
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'][:len(timeout_data)]
    explode = [0.05] + [0] * (len(timeout_data) - 1)
    
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    wedges, texts, autotexts = ax.pie(
        timeout_data.values,
        labels=timeout_data.index,
        autopct='%1.1f%%',
        colors=colors,
        explode=explode,
        startangle=90,
        textprops={'fontsize': 10}
    )
    
    ax.set_title('超时原因分布', fontsize=14, pad=20)
    plt.tight_layout()
    plt.savefig('timeout_reasons.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n所有图表已保存为PNG格式!")

def main():
    print("\n" + "=" * 60)
    print("    快递公司配送数据分析系统")
    print("=" * 60)
    
    df = generate_logistics_data(100000)
    
    df_clean = clean_data(df)
    
    send_region_stats, timeout_reason_dist, courier_ranking, monthly_stats = statistical_analysis(df_clean)
    
    create_visualizations(df_clean)
    
    print("\n" + "=" * 60)
    print("数据分析完成！")
    print("=" * 60)
    print("\n生成的文件：")
    print("  - daily_trend.png (每日配送趋势折线图)")
    print("  - region_heatmap.png (区域配送热力图)")
    print("  - region_comparison.png (区域对比柱状图)")
    print("  - timeout_reasons.png (超时原因饼图)")
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
