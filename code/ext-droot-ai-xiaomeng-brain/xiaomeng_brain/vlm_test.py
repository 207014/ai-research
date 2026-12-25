# -*- coding: utf-8 -*-
"""VLM 单帧延迟测试：Qwen2.5-VL-7B + mmproj（Vulkan GPU 构建）"""
import subprocess, time, sys, os

BUILD = r'D:\ai\xiaomeng_brain\llama-b10211'
MODEL = r'D:\ai\xiaomeng_brain\models\Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf'
MMPROJ = r'D:\ai\xiaomeng_brain\models\mmproj-F16.gguf'
# 生成一张测试图（纯色 + 简单形状，避免依赖外部图片）
TEST_IMG = r'D:\ai\xiaomeng_brain\test_img.png'

def make_test_image():
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print('PIL 不可用，跳过图片生成')
        return False
    img = Image.new('RGB', (512, 512), (240, 240, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([50, 50, 200, 200], fill=(255, 0, 0))
    d.ellipse([300, 100, 450, 250], fill=(0, 128, 255))
    d.text((100, 300), 'TEST 123', fill=(0, 0, 0))
    img.save(TEST_IMG)
    print(f'测试图已生成: {TEST_IMG}')
    return True

if __name__ == '__main__':
    make_test_image()
    cli = BUILD + r'\llama-qwen2vl-cli.exe'
    prompt = 'Describe this image in one sentence.'
    cmd = [cli, '-m', MODEL, '--mmproj', MMPROJ, '-ngl', '99', '-t', '8',
           '-p', prompt, '-i', TEST_IMG, '-n', '64', '--no-display-prompt']
    print('CMD:', ' '.join(cmd), flush=True)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        dt = time.time() - t0
        print(f'exit={r.returncode} ({dt:.0f}s)', flush=True)
        print('--- STDOUT tail ---', flush=True)
        print((r.stdout or '')[-3000:], flush=True)
        print('--- STDERR tail ---', flush=True)
        print((r.stderr or '')[-1500:], flush=True)
        print(f'RESULT: {"SUCCESS" if r.returncode == 0 else "FAIL/CRASH"}', flush=True)
    except subprocess.TimeoutExpired:
        print(f'TIMEOUT ({time.time()-t0:.0f}s)', flush=True)
