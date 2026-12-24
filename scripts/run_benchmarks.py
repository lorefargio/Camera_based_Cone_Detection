#!/usr/bin/env python3
"""Runs the same bag through every configuration of the camera node and compares the times.

    python3 run_benchmarks.py <bag> <engine> [--pt best_yolo26.pt] [--output results]

  trt_cpu       TensorRT inference, pre- and post-processing on the CPU
  trt_cuda      TensorRT inference, CUDA kernels for every image
  trt_adaptive  like trt_cuda, but masks on the CPU when there are few detections
  pytorch       PyTorch model with the same input, thresholds and output masks (with --pt)
"""
import argparse
import os
import signal
import subprocess
import sys
import time

SCRIPTS = os.path.dirname(os.path.abspath(__file__))


def run(name, command, bag, output, startup):
    print(f'\n=== {name}\n{" ".join(command)}')
    with open(os.path.join(output, name + '.log'), 'w', encoding='utf-8') as log:
        # Own process group: ros2 launch must receive SIGINT together with its nodes, otherwise they keep running
        node = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            time.sleep(startup)
            if node.poll() is not None:
                print(f'The node stopped: see {log.name}')
                return
            subprocess.run(['ros2', 'bag', 'play', bag], check=True)
        finally:
            if node.poll() is None:
                os.killpg(node.pid, signal.SIGINT)
                try:
                    node.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(node.pid, signal.SIGKILL)
                    node.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('bag')
    parser.add_argument('engine')
    parser.add_argument('--pt', help='PyTorch model')
    parser.add_argument('--conf', type=float, default=0.6)
    parser.add_argument('--output', default='benchmark_results')
    parser.add_argument('--startup', type=float, default=10.0, help='time to load the model (s)')
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)

    configurations = {}
    for name, cuda, adaptive in (('trt_cpu', False, False), ('trt_cuda', True, False), ('trt_adaptive', True, True)):
        configurations[name] = ['ros2', 'launch', 'camera_perception', 'camera_perception_launch.py',
                                f'engine_path:={os.path.abspath(args.engine)}', f'conf_threshold:={args.conf}',
                                f'use_cuda_kernels:={str(cuda).lower()}', f'adaptive_postprocess:={str(adaptive).lower()}']
    if args.pt:
        configurations['pytorch'] = [sys.executable, os.path.join(SCRIPTS, 'pytorch_mask_node.py'), '--ros-args',
                                     '-p', f'model_path:={os.path.abspath(args.pt)}', '-p', f'conf_threshold:={args.conf}']

    files = []
    for name, command in configurations.items():
        path = os.path.abspath(os.path.join(args.output, name + '.csv'))
        if os.path.exists(path):
            os.remove(path)  # never compare the results of a previous run
        command += ['-p', f'output_csv:={path}'] if name == 'pytorch' else [f'stats_path:={path}']
        run(name, command, args.bag, args.output, args.startup)
        if os.path.exists(path):
            files.append(f'{name}={path}')
    if not files:
        sys.exit('No results.')
    subprocess.run([sys.executable, os.path.join(SCRIPTS, 'compare_performance.py'), '--output', args.output, *files], check=True)


if __name__ == '__main__':
    main()
