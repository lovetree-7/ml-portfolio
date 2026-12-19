"""Run the five independent examples and their tests without third-party packages."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECTS = ("darcy-fno", "ovarian-imaging", "event-signals", "screening-modeling", "support-agent")


def run(folder, *args):
    # 分进程执行项目，避免相同模块名和外部依赖干扰测试。
    subprocess.run([sys.executable, "-B", "-S", "-X", "utf8", *args],
                   cwd=ROOT / folder, check=True)


def main():
    # 逐项运行默认示例、固定评估案例和单元测试，失败时立即退出。
    for folder in PROJECTS:
        print(f"\n=== {folder} ===", flush=True)
        run(folder, "demo.py")
        if folder == "support-agent":
            run(folder, "demo.py", "--evaluate")
        run(folder, "-m", "unittest", "discover")
    print("\nAll five projects passed.")


if __name__ == "__main__":
    main()
