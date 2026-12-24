#!/usr/bin/env python3
"""Compares the CSV files written by the camera nodes.

    python3 compare_performance.py [--output folder] trt_cuda=a.csv trt_adaptive=b.csv
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

STAGES = {'preprocess_ms': 'Pre', 'inference_ms': 'Inference', 'postprocess_ms': 'Post'}


def summarize(name, data):
    latency = data['latency_ms']
    row = {'Configuration': name, 'Images': len(data), 'Mean (ms)': latency.mean(), 'P50 (ms)': latency.median(),
           'P95 (ms)': latency.quantile(0.95), 'P99 (ms)': latency.quantile(0.99), 'Std (ms)': latency.std()}
    row.update({f'{label} (ms)': data[column].mean() for column, label in STAGES.items()})
    # From the mean latency: the mean of 1/latency overestimates the rate
    row['Max rate (Hz)'] = 1000.0 / latency.mean()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('files', nargs='+', metavar='name=file.csv')
    parser.add_argument('--output', default='.')
    parser.add_argument('--skip', type=int, default=10, help='images to ignore at the beginning')
    args = parser.parse_args()

    runs = {}
    for item in args.files:
        name, path = item.split('=', 1)
        data = pd.read_csv(path).iloc[args.skip:]
        if data.empty:
            print(f'{name}: no data in {path}')
        else:
            runs[name] = data
    if not runs:
        raise SystemExit('Nothing to compare.')

    table = pd.DataFrame([summarize(name, data) for name, data in runs.items()])
    text = table.to_string(index=False, float_format='%.2f')
    print(text)
    counts = {len(data) for data in runs.values()}
    if len(counts) > 1:
        print('Note: the configurations processed a different number of images: the slower ones skipped some.')
    with open(os.path.join(args.output, 'benchmark_report.txt'), 'w', encoding='utf-8') as f:
        f.write(text + '\n')

    fig, (over_time, stages) = plt.subplots(1, 2, figsize=(13, 5))
    for name, data in runs.items():
        over_time.plot((data['timestamp'] - data['timestamp'].iloc[0]) * 1e-9, data['latency_ms'], label=name, linewidth=1)
    over_time.set(xlabel='Time (s)', ylabel='Latency (ms)', ylim=(0, None))
    over_time.legend()
    left = pd.Series(0.0, index=table.index)
    for label in STAGES.values():
        stages.barh(table['Configuration'], table[f'{label} (ms)'], left=left, label=label)
        left += table[f'{label} (ms)']
    stages.set(xlabel='Mean time (ms)')
    stages.legend()
    fig.tight_layout()
    path = os.path.join(args.output, 'benchmark_comparison.png')
    fig.savefig(path, dpi=150)
    print(f'Plot: {path}')


if __name__ == '__main__':
    main()
