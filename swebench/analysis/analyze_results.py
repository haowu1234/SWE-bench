#!/usr/bin/env python3
"""
SWE-bench 评测结果分析脚本

用法:
    # 分析推理结果（预评测分析）
    python -m swebench.analysis.analyze_results --file outputs/vLLM-SR-MoM__SWE-bench_Lite__test.jsonl

    # 分析评测结果（后评测分析）  
    python -m swebench.analysis.analyze_results --eval-dir ./evaluation_results

    # 对比多个模型
    python -m swebench.analysis.analyze_results --compare vLLM-SR-MoM DeepSeek-V3.2 --output-dir outputs
"""

import os
import json
import argparse
import glob
from pathlib import Path
from typing import Dict, List, Optional, Any
from collections import defaultdict


def load_jsonl(filepath: str) -> List[dict]:
    """加载 JSONL 文件"""
    results = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return results


def load_json(filepath: str) -> Any:
    """加载 JSON 文件"""
    with open(filepath, 'r') as f:
        return json.load(f)


def analyze_inference_results(data: List[dict]) -> Dict:
    """分析推理阶段的结果（预评测）"""
    stats = {
        'total': len(data),
        'has_patch': 0,
        'empty_patch': 0,
        'has_error': 0,
        'patch_lengths': [],
        'by_repo': defaultdict(lambda: {'total': 0, 'has_patch': 0}),
    }
    
    for item in data:
        instance_id = item.get('instance_id', '')
        model_patch = item.get('model_patch')
        
        # 解析 repo 名称
        repo = instance_id.split('__')[0] if '__' in instance_id else 'unknown'
        stats['by_repo'][repo]['total'] += 1
        
        if item.get('error'):
            stats['has_error'] += 1
        
        if model_patch and model_patch.strip():
            stats['has_patch'] += 1
            stats['patch_lengths'].append(len(model_patch))
            stats['by_repo'][repo]['has_patch'] += 1
        else:
            stats['empty_patch'] += 1
    
    # 计算平均 patch 长度
    if stats['patch_lengths']:
        stats['avg_patch_length'] = sum(stats['patch_lengths']) / len(stats['patch_lengths'])
        stats['max_patch_length'] = max(stats['patch_lengths'])
        stats['min_patch_length'] = min(stats['patch_lengths'])
    
    return stats


def analyze_eval_results(eval_dir: str) -> Dict:
    """分析评测结果（后评测）"""
    # 查找评测报告文件
    report_files = glob.glob(os.path.join(eval_dir, '**/*.json'), recursive=True)
    
    stats = {
        'total': 0,
        'resolved': 0,
        'patch_applied': 0,
        'patch_exists': 0,
        'by_repo': defaultdict(lambda: {'total': 0, 'resolved': 0}),
        'by_status': defaultdict(int),
    }
    
    for report_file in report_files:
        try:
            report = load_json(report_file)
            
            # 处理不同的报告格式
            if isinstance(report, dict):
                for instance_id, result in report.items():
                    if not isinstance(result, dict):
                        continue
                    
                    stats['total'] += 1
                    repo = instance_id.split('__')[0] if '__' in instance_id else 'unknown'
                    stats['by_repo'][repo]['total'] += 1
                    
                    if result.get('resolved'):
                        stats['resolved'] += 1
                        stats['by_repo'][repo]['resolved'] += 1
                    
                    if result.get('patch_successfully_applied'):
                        stats['patch_applied'] += 1
                    
                    if result.get('patch_exists'):
                        stats['patch_exists'] += 1
                    
                    # 统计状态分布
                    if result.get('patch_is_None'):
                        stats['by_status']['patch_is_None'] += 1
                    elif not result.get('patch_successfully_applied'):
                        stats['by_status']['patch_failed'] += 1
                    elif result.get('resolved'):
                        stats['by_status']['resolved'] += 1
                    else:
                        stats['by_status']['tests_failed'] += 1
        except Exception as e:
            print(f"Warning: Error loading {report_file}: {e}")
    
    return stats


def print_inference_stats(name: str, stats: Dict, filepath: str = None):
    """打印推理结果统计"""
    print('=' * 70)
    print(f'📋 {name} SWE-bench 推理结果分析')
    if filepath:
        print(f'   文件: {filepath}')
    print('=' * 70)
    
    print(f'\n📊 总体统计:')
    print(f'  总实例数: {stats["total"]}')
    print(f'  生成 Patch: {stats["has_patch"]} ({stats["has_patch"]/stats["total"]*100:.1f}%)')
    print(f'  空 Patch: {stats["empty_patch"]} ({stats["empty_patch"]/stats["total"]*100:.1f}%)')
    print(f'  出错: {stats["has_error"]}')
    
    if stats.get('avg_patch_length'):
        print(f'\n📏 Patch 长度统计:')
        print(f'  平均长度: {stats["avg_patch_length"]:.0f} 字符')
        print(f'  最长: {stats["max_patch_length"]} 字符')
        print(f'  最短: {stats["min_patch_length"]} 字符')
    
    print(f'\n📁 按仓库分布 (前10):')
    sorted_repos = sorted(stats['by_repo'].items(), key=lambda x: x[1]['total'], reverse=True)
    for repo, repo_stats in sorted_repos[:10]:
        rate = repo_stats['has_patch'] / repo_stats['total'] * 100 if repo_stats['total'] > 0 else 0
        print(f'  {repo:30s}: {repo_stats["has_patch"]:3d}/{repo_stats["total"]:3d} = {rate:5.1f}%')
    
    print('=' * 70)


def print_eval_stats(name: str, stats: Dict, eval_dir: str = None):
    """打印评测结果统计"""
    print('=' * 70)
    print(f'📋 {name} SWE-bench 评测结果分析')
    if eval_dir:
        print(f'   目录: {eval_dir}')
    print('=' * 70)
    
    if stats['total'] == 0:
        print('\n⚠️  未找到评测结果')
        return
    
    print(f'\n📊 总体结果:')
    print(f'  总实例数: {stats["total"]}')
    print(f'  ✅ 完全解决 (Resolved): {stats["resolved"]} ({stats["resolved"]/stats["total"]*100:.2f}%)')
    print(f'  📝 Patch 存在: {stats["patch_exists"]}')
    print(f'  ✔️  Patch 成功应用: {stats["patch_applied"]}')
    
    print(f'\n📈 状态分布:')
    for status, count in sorted(stats['by_status'].items()):
        rate = count / stats['total'] * 100
        print(f'  {status:20s}: {count:4d} ({rate:5.1f}%)')
    
    print(f'\n📁 按仓库解决率 (前10):')
    sorted_repos = sorted(
        stats['by_repo'].items(), 
        key=lambda x: (x[1]['resolved'] / x[1]['total'] if x[1]['total'] > 0 else 0, x[1]['total']), 
        reverse=True
    )
    for repo, repo_stats in sorted_repos[:10]:
        rate = repo_stats['resolved'] / repo_stats['total'] * 100 if repo_stats['total'] > 0 else 0
        print(f'  {repo:30s}: {repo_stats["resolved"]:3d}/{repo_stats["total"]:3d} = {rate:5.1f}%')
    
    print('=' * 70)


def compare_models(models_data: Dict[str, Dict], output_file: str = None):
    """对比多个模型结果"""
    print('\n' + '=' * 90)
    print('📊 模型对比')
    print('=' * 90)
    
    # 表头
    header = f'{"模型":<25} {"总数":>8} {"生成Patch":>10} {"解决":>8} {"解决率":>10}'
    print(header)
    print('-' * 90)
    
    rows = []
    for model_name, stats in models_data.items():
        total = stats.get('total', 0)
        has_patch = stats.get('has_patch', 0)
        resolved = stats.get('resolved', '-')
        
        if isinstance(resolved, int):
            resolve_rate = f'{resolved/total*100:.2f}%' if total > 0 else '-'
        else:
            resolve_rate = '-'
        
        patch_rate = f'{has_patch}' if has_patch else '-'
        
        row = f'{model_name:<25} {total:>8} {patch_rate:>10} {resolved if isinstance(resolved, int) else "-":>8} {resolve_rate:>10}'
        print(row)
        rows.append({
            'model': model_name,
            'total': total,
            'has_patch': has_patch,
            'resolved': resolved,
        })
    
    print('=' * 90)
    
    # 导出 CSV
    if output_file:
        import csv
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['model', 'total', 'has_patch', 'resolved'])
            writer.writeheader()
            writer.writerows(rows)
        print(f'\n✅ 对比结果已导出到: {output_file}')


def find_inference_file(model_name: str, output_dir: str) -> Optional[str]:
    """查找模型的推理结果文件"""
    patterns = [
        f"{model_name}__*.jsonl",
        f"{model_name.replace('/', '__')}__*.jsonl",
        f"*{model_name}*.jsonl",
    ]
    
    for pattern in patterns:
        files = glob.glob(os.path.join(output_dir, pattern))
        if files:
            return max(files, key=os.path.getmtime)
    return None


def main():
    parser = argparse.ArgumentParser(description='SWE-bench 评测结果分析')
    parser.add_argument('--file', '-f', type=str, help='推理结果文件路径 (JSONL)')
    parser.add_argument('--eval-dir', '-e', type=str, help='评测结果目录')
    parser.add_argument('--model', '-m', type=str, help='模型名称')
    parser.add_argument('--output-dir', '-o', type=str, default='outputs', help='输出目录')
    parser.add_argument('--compare', '-c', nargs='+', help='对比多个模型')
    parser.add_argument('--export-csv', type=str, help='导出 CSV 文件路径')
    parser.add_argument('--list', '-l', action='store_true', help='列出所有可用的结果')
    
    args = parser.parse_args()
    
    # 列出所有可用结果
    if args.list:
        print('\n📂 可用的推理结果:')
        if os.path.exists(args.output_dir):
            for f in glob.glob(os.path.join(args.output_dir, '*.jsonl')):
                print(f'  - {os.path.basename(f)}')
        return
    
    models_data = {}
    
    # 对比模式
    if args.compare:
        for model_name in args.compare:
            filepath = find_inference_file(model_name, args.output_dir)
            if filepath:
                data = load_jsonl(filepath)
                stats = analyze_inference_results(data)
                models_data[model_name] = stats
                print_inference_stats(model_name, stats, filepath)
            else:
                print(f'⚠️  未找到模型 {model_name} 的推理结果')
        
        if len(models_data) > 1:
            compare_models(models_data, args.export_csv)
    
    # 分析单个推理文件
    elif args.file:
        if os.path.exists(args.file):
            data = load_jsonl(args.file)
            stats = analyze_inference_results(data)
            model_name = Path(args.file).stem.split('__')[0]
            models_data[model_name] = stats
            print_inference_stats(model_name, stats, args.file)
        else:
            print(f'⚠️  文件不存在: {args.file}')
    
    # 分析评测目录
    elif args.eval_dir:
        if os.path.exists(args.eval_dir):
            stats = analyze_eval_results(args.eval_dir)
            model_name = Path(args.eval_dir).name
            print_eval_stats(model_name, stats, args.eval_dir)
        else:
            print(f'⚠️  目录不存在: {args.eval_dir}')
    
    # 分析指定模型
    elif args.model:
        filepath = find_inference_file(args.model, args.output_dir)
        if filepath:
            data = load_jsonl(filepath)
            stats = analyze_inference_results(data)
            print_inference_stats(args.model, stats, filepath)
        else:
            print(f'⚠️  未找到模型 {args.model} 的结果')
    
    else:
        parser.print_help()
        print('\n示例:')
        print('  # 分析推理结果')
        print('  python -m swebench.analysis.analyze_results --file outputs/vLLM-SR-MoM__SWE-bench_Lite__test.jsonl')
        print('')
        print('  # 分析评测结果')
        print('  python -m swebench.analysis.analyze_results --eval-dir ./evaluation_results/vLLM-SR-MoM')
        print('')
        print('  # 对比多个模型')
        print('  python -m swebench.analysis.analyze_results --compare vLLM-SR-MoM DeepSeek-V3.2')
        print('')
        print('  # 列出可用结果')
        print('  python -m swebench.analysis.analyze_results --list')


if __name__ == '__main__':
    main()
