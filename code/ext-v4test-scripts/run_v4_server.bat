@echo off
setlocal enabledelayedexpansion

cd /d "C:\AI\DeepSeek harness\09_临时\v4test\src"

set TA_SHIM=C:\AI\DeepSeek harness\09_临时\finetune\scripts\ta_shim
set PYTHONPATH=%TA_SHIM%;%PYTHONPATH%

echo Starting V4 API server...
echo PYTHONPATH=%PYTHONPATH%

python api.py ^
  -s "C:\AI\DeepSeek harness\09_临时\v4test\pretrained\s2Gv4.pth" ^
  -g "C:\AI\DeepSeek harness\09_临时\v4test\pretrained\s1v3.ckpt" ^
  -dr "C:\AI\DeepSeek harness\09_临时\finetune\weights\ref_audio_xier_long.wav" ^
  -dt "太阳从东方升起，照耀着这片大地。" ^
  -dl "zh" ^
  -d cpu ^
  -p 9880 ^
  -a 127.0.0.1 ^
  -fp

echo Server exited with code %ERRORLEVEL%
pause