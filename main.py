import os
import subprocess
import sys
import time

# 获取当前 main.py 所在的根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_step(step_name, script_name):
    """
    执行单个步骤的辅助函数
    """
    print(f"\n" + "=" * 50)
    print(f"🚀 开始执行：{step_name} ({script_name})")
    print("=" * 50)

    script_path = os.path.join(BASE_DIR, script_name)

    # 检查文件是否存在
    if not os.path.exists(script_path):
        print(f"❌ 错误：找不到脚本文件 {script_name}！请检查文件名是否拼写正确。")
        sys.exit(1)  # 停止运行

    start_time = time.time()

    # 使用 sys.executable 确保使用当前环境的 Python 运行
    result = subprocess.run([sys.executable, script_path], cwd=BASE_DIR)

    # 判断是否执行成功 (returncode 为 0 代表成功)
    if result.returncode == 0:
        cost_time = time.time() - start_time
        print(f"✅ {step_name} 执行完毕！耗时：{cost_time:.2f} 秒")
    else:
        print(f"❌ {step_name} 执行失败！请往上翻查看报错信息。")
        print("🛑 程序已中断，后续步骤不再执行。")
        sys.exit(1)


if __name__ == "__main__":
    print("🎬 开始运行项目完整流水线...")
    total_start = time.time()

    # 按照你的文件名，依次执行
    run_step("第一步：数据抽样", "step1_sample_data.py")
    run_step("第二步：手工特征提取", "step2_extract_features.py")
    run_step("第三步：手工特征 SVM 训练与混淆矩阵", "step3_train_svm.py")
    run_step("第四步：错分样本可视化", "step4_show_errors.py")

    # --- 深度特征对比模块 ---
    run_step("第五步：CNN特征提取与SVM训练", "step5_cnn_svm.py")
    run_step("第六步：手工特征与深度特征结果综合比较", "step6.py")

    total_time = time.time() - total_start
    print(f"\n🎉 恭喜！整个项目流水线全部执行成功！总耗时：{total_time / 60:.2f} 分钟。")
