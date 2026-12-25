"""
text_chat_simple.py — 简单文字对话测试

直接使用 ConversationHandler 的文字输入接口
"""

import sys
import time


def main():
    print("\n" + "="*60)
    print("启动 DN-Growth 通用智能 文字对话系统")
    print("="*60)
    
    # 初始化对话处理器（文本模式）
    print("\n初始化系统...")
    from conversation_handler import ConversationHandler
    
    conv = ConversationHandler(use_audio=False)  # 纯文本模式
    conv.start()
    
    time.sleep(1)
    print("\n✓ 系统就绪")
    print("="*60)
    print("开始对话（输入 'quit' 退出）")
    print("="*60)
    
    turn = 0
    try:
        while True:
            try:
                user_input = input("\n你: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ['quit', 'exit', '退出']:
                    print("\n再见！")
                    break
                
                # 调用 通用智能 系统处理
                response = conv.handle_user_input(user_input, speaker_id="主人")
                
                if response:
                    print(f"小萌: {response}")
                else:
                    print("小萌: (无回应)")
                
                turn += 1
                
            except KeyboardInterrupt:
                print("\n\n对话中断")
                break
            except Exception as e:
                print(f"\n错误: {e}")
                import traceback
                traceback.print_exc()
    
    finally:
        print(f"\n总对话轮数: {turn}")
        print("停止系统...")
        conv.stop()
        print("✓ 系统已停止")


if __name__ == "__main__":
    main()
