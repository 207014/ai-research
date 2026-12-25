@echo off
setlocal enabledelayedexpansion
echo === GPT-SoVITS Green-Gate Test Suite ===

set TA_SHIM=C:\AI\DeepSeek harness\09_临时\finetune\scripts\ta_shim
set PYTHONPATH=%TA_SHIM%;%PYTHONPATH%

python C:\v4test_scripts\run_acceptance_suite.py
set EXIT_CODE=%ERRORLEVEL%

echo.
if %EXIT_CODE%==0 (
    echo ALL TESTS PASSED - Green Gate Clear
) else (
    echo SOME TESTS FAILED - exit code %EXIT_CODE%
)

pause