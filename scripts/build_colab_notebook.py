"""Bundle the checked-in pipeline into an uploadable, self-contained Colab notebook."""

import base64
import argparse
import io
import json
from pathlib import Path
from textwrap import dedent
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", action="store_true", help="Build the four-group experiment notebook")
    parser.add_argument("--only", nargs="+", help="Limit a suite notebook to named circuits")
    parser.add_argument("--output", type=Path, help="Write a suite notebook to this location")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = [root / "requirements_colab.txt", *root.glob("configs/*.json"),
             *root.glob("scripts/*.sh"), *root.glob("scripts/*.py"), *root.glob("src/**/*.py")]
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(files):
            if file.resolve() != Path(__file__).resolve():
                member = zipfile.ZipInfo(file.relative_to(root).as_posix())
                archive.writestr(member, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    encoded = base64.b64encode(bundle.getvalue()).decode("ascii")
    if args.suite:
        build_suite(root, encoded, args.only, args.output)
        return

    cells = []

    def cell(name, content, kind="code"):
        data = {"cell_type": kind, "id": name, "metadata": {},
                "source": dedent(content).strip().splitlines(keepends=True)}
        if kind == "code":
            data.update(execution_count=None, outputs=[])
        cells.append(data)

    cell("intro", """
        # Project 7 · Standard-cell placement with flow matching

        默认用 Colab CPU 完成合成数据、Masked Flow Matching、布局合法化与官方 HPWL。
        直接上传此笔记本即可运行，项目代码已打包在下方单元。默认只运行 adaptec1。
    """, "markdown")
    cell("parameters", """
        USE_DRIVE = True  # 关闭后使用 /content，运行时重置会清空结果。
        RUN_ALL = False   # True 将依次处理 ISPD 2005 的全部八个电路。
        TRAIN_STEPS = 300
        DATASET = 'pure'  # 'hybrid' 添加跨区网，训练参考 HPWL 作为上界。
        ARCH = 'global'   # 'local' 关闭全局注意力，用于消融。
        TRAIN_DEVICE = 'cpu'
        USE_DREAMPLACE = False  # 默认用项目自带的 CPU 行合法化。
        RUN_DETAILED = False    # 可选独立运行 DREAMPlace LG+DP。
    """)
    cell("setup", f"""
        import base64
        import io
        import os
        from pathlib import Path
        import subprocess
        import sys
        import zipfile

        project_dir = Path('/content/project7-flowplace')
        project_dir.mkdir(parents=True, exist_ok=True)
        work_dir = Path('/content/project7_flowplace')
        if USE_DRIVE:
            from google.colab import drive
            drive.mount('/content/drive')
            work_dir = Path('/content/drive/MyDrive/project7_flowplace')
        bundle = '{encoded}'
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(bundle))) as archive:
            archive.extractall(project_dir)

        env = {{**os.environ, 'PYTHON_BIN': sys.executable}}
        def run(*command, capture=False):
            return subprocess.run(command, cwd=project_dir, env=env, check=True,
                                  text=True, stdout=subprocess.PIPE if capture else None)

        benchmark = 'all' if RUN_ALL else 'adaptec1'
        run('bash', 'scripts/setup_colab.sh', '--work_dir', str(work_dir), '--benchmark', benchmark)
        run(sys.executable, '-m', 'scripts.smoke_test')
    """)
    cell("train", """
        run_name = f'small-{DATASET}-{ARCH}-{TRAIN_STEPS}'
        run(sys.executable, '-m', 'scripts.train', '--work_dir', str(work_dir),
            '--resume', '--dataset', DATASET, '--arch', ARCH, '--run-name', run_name,
            '--device', TRAIN_DEVICE, '--steps', str(TRAIN_STEPS))
        checkpoint = work_dir / 'checkpoints' / run_name / 'best.pt'
    """)
    cell("evaluate", """
        import csv
        from IPython.display import Markdown, display

        designs = [f'{prefix}{i}' for prefix in ('adaptec', 'bigblue') for i in range(1, 5)] if RUN_ALL else ['adaptec1']
        backend_options = [('cpu-lg', [])]
        if USE_DREAMPLACE or RUN_DETAILED:
            install = run('bash', 'scripts/setup_colab.sh', '--work_dir', str(work_dir),
                          '--dreamplace', capture=True)
            print(install.stdout)
            placer = next(line.removeprefix('DREAMPlace entry point: ')
                          for line in install.stdout.splitlines() if line.startswith('DREAMPlace entry point: '))
            backend_options = [('dreamplace-lg', ['--placer', placer])]
            if RUN_DETAILED:
                backend_options.append(('dreamplace-dp', ['--placer', placer, '--detailed']))

        records = []
        for design in designs:
            for backend, flags in backend_options:
                report = work_dir / 'reports' / design / backend / run_name / 'summary.csv'
                try:
                    run(sys.executable, '-m', 'scripts.eval_benchmark', '--work_dir', str(work_dir),
                        '--benchmark', design, '--checkpoint', str(checkpoint), '--label', run_name, *flags)
                except subprocess.CalledProcessError:
                    if not RUN_ALL:
                        raise
                    records.append(dict(benchmark=design, method='run failed', backend=backend, legal='', hpwl=''))
                else:
                    with report.open() as stream:
                        records.extend(csv.DictReader(stream))

        rows = ['| Benchmark | Method | Legalizer | Legal | HPWL |',
                '| --- | --- | --- | --- | ---: |']
        for row in records:
            rows.append(f"| {row['benchmark']} | {row['method']} | {row['backend']} | {row['legal']} | {row['hpwl']} |")
        display(Markdown('\\n'.join(rows)))
        print('Results:', work_dir)
    """)
    cell("artifacts", """
        # 打包模型、最终合法布局与评测日志。
        from zipfile import ZIP_DEFLATED, ZipFile

        archive_path = (work_dir if USE_DRIVE else Path('/content')) / 'Project7_CPU_results.zip'
        folders = [checkpoint.parent]
        for design in designs:
            for backend, _ in backend_options:
                folders.extend(work_dir / kind / design / backend / run_name for kind in ('placements', 'reports'))
        with ZipFile(archive_path, 'w', compression=ZIP_DEFLATED) as archive:
            for folder in folders:
                for file in folder.glob('**/*'):
                    if file.is_file() and not file.name.endswith('.input.pl'):
                        archive.write(file, file.relative_to(work_dir))
        print(f'{archive_path} ({archive_path.stat().st_size:,} bytes)')
    """)
    notebook = {"cells": cells, "metadata": {"colab": {"name": "Project7_Colab_Pipeline.ipynb"},
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    output = root / "notebooks" / "Project7_Colab_Pipeline.ipynb"
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)


def build_suite(root, encoded, designs=None, output=None):
    cells = []

    def cell(name, text, kind="code", form=False):
        content = {"cell_type": kind, "id": name, "metadata": {"cellView": "form"} if form else {},
                   "source": dedent(text).strip().splitlines(keepends=True)}
        if kind == "code":
            content.update(execution_count=None, outputs=[])
        cells.append(content)

    cell("overview", """
        # Project 7 · 四组消融与八电路官方评测

        运行 Small / Pure、Small / Hybrid、GAT-only / Hybrid、Medium / Hybrid。
        同一随机基线、初始随机种子、聚类、CPU 行合法化和官方 ISPD 评测。
        已得到合法性、HPWL 和密度结果的布局会复用。
    """, "markdown")
    selection = repr(designs)
    cell("settings", f"""
        USE_DRIVE = False  # 挂载后可将原始数据、检查点和结果保存在 Drive。
        TRAIN_STEPS = 300
        TRAIN_DEVICE = 'cpu'
        EVAL_WORKERS = 2
        TRAIN_THREADS = 2
        RUN_NAME = 'ablation-v1'
        DESIGNS = {selection}
    """)
    cell("unpack", f"""
        #@title 准备环境与官方基准
        import base64
        import io
        import os
        from pathlib import Path
        import subprocess
        import sys
        from zipfile import ZipFile

        project_dir = Path('/content/project7-experiments')
        project_dir.mkdir(parents=True, exist_ok=True)
        work_dir = Path('/content/project7_flowplace')
        if USE_DRIVE:
            from google.colab import drive
            drive.mount('/content/drive')
            work_dir = Path('/content/drive/MyDrive/project7_flowplace')
        bundle = '{encoded}'
        with ZipFile(io.BytesIO(base64.b64decode(bundle))) as archive:
            archive.extractall(project_dir)

        env = {{**os.environ, 'PYTHON_BIN': sys.executable, 'PYTHONUNBUFFERED': '1'}}
        def stream(*command, raise_error=True):
            with subprocess.Popen(command, cwd=project_dir, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1) as job:
                for line in job.stdout:
                    print(line, end='', flush=True)
                code = job.wait()
            if raise_error and code:
                raise subprocess.CalledProcessError(code, command)
            return code

        suite = (sys.executable, '-u', '-m', 'scripts.run_experiments', '--work_dir', str(work_dir),
                 '--run-name', RUN_NAME, '--train-steps', str(TRAIN_STEPS), '--device', TRAIN_DEVICE,
                 '--workers', str(EVAL_WORKERS), '--threads', str(TRAIN_THREADS))
        if DESIGNS:
            suite += ('--designs', *DESIGNS)
        root = work_dir / 'experiments' / RUN_NAME
        for design in DESIGNS or ['all']:
            stream('bash', 'scripts/setup_colab.sh', '--work_dir', str(work_dir), '--benchmark', design)
        stream(sys.executable, '-m', 'scripts.smoke_test')
    """, form=True)
    cell("training", """
        stream(*suite, '--stage', 'train')
        import hashlib
        import torch
        for path in sorted((root / 'checkpoints').glob('*/best.pt')):
            state = torch.load(path, map_location='cpu', weights_only=True)
            digest = hashlib.sha256()
            for name, tensor in state['model'].items():
                digest.update(name.encode())
                digest.update(tensor.numpy().tobytes())
            print(f'{path.parent.name} model SHA256: {digest.hexdigest()}')
    """)
    cell("official", """
        # 每个布局保存官方合法性、HPWL 与密度。可中断后重跑本单元。
        evaluation_status = stream(*suite, '--stage', 'evaluate', raise_error=False)
        print('Official evaluation process exit code:', evaluation_status)
    """)
    cell("figures", """
        from IPython.display import Image, Markdown, display
        stream(*suite, '--stage', 'diagnostic')
        stream(*suite, '--stage', 'report')
        display(Markdown((root / 'results.md').read_text()))
        for image in sorted((root / 'figures').glob('*.png')):
            display(Image(filename=str(image)))
    """)
    cell("artifacts", """
        from zipfile import ZIP_DEFLATED
        archive_path = (work_dir if USE_DRIVE else Path('/content')) / 'Project7_Official_Experiments.zip'
        with ZipFile(archive_path, 'w', compression=ZIP_DEFLATED) as bundle:
            for name in ('protocol.json', 'summary.csv', 'results.md', 'synthetic_reference.csv',
                         'ablation_summary.csv'):
                bundle.write(root / name, name)
            for folder in ('checkpoints', 'reports', 'figures', 'plot_data'):
                for file in sorted((root / folder).rglob('*')):
                    if file.is_file():
                        bundle.write(file, file.relative_to(root))
        print(f'Results archive: {archive_path} ({archive_path.stat().st_size:,} bytes)')
        print(f'Legal Bookshelf placements: {root / "placements"}')
    """)
    filename = output.name if output else "Project7_Colab_Experiments.ipynb"
    notebook = {"cells": cells, "metadata": {"colab": {"name": filename},
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    output = output or root / "notebooks" / filename
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
