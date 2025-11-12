@echo off
REM Script to create an Ollama model from the fine-tuned GGUF file (Windows)
REM Run this after fine-tuning completes

echo ==============================================================================
echo Creating Ollama Model from Fine-tuned GGUF
echo ==============================================================================

REM Check if Ollama is installed
where ollama >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Ollama is not installed!
    echo.
    echo Please install Ollama first:
    echo   Download from https://ollama.com/download
    echo.
    pause
    exit /b 1
)

echo OK: Ollama is installed

REM Check if GGUF file exists
set GGUF_DIR=model_gguf_q4_k_m
if not exist "%GGUF_DIR%\*.gguf" (
    echo Error: GGUF file not found in %GGUF_DIR%\
    echo Please run finetune_model.py first to create the GGUF file
    pause
    exit /b 1
)

REM Find the GGUF file
for %%f in (%GGUF_DIR%\*.gguf) do set GGUF_FILE=%%f

echo OK: Found GGUF file: %GGUF_FILE%

REM Create Modelfile
echo.
echo Creating Modelfile...

(
echo FROM ./%GGUF_FILE%
echo.
echo # Model parameters
echo PARAMETER temperature 0.7
echo PARAMETER top_p 0.9
echo PARAMETER top_k 40
echo PARAMETER repeat_penalty 1.1
echo.
echo # System prompt
echo SYSTEM You are a helpful AI assistant. You always start your responses with "I like DSEG660." before continuing with your answer.
) > Modelfile

echo OK: Modelfile created

REM Create the model in Ollama
set MODEL_NAME=dseg660-model

echo.
echo Creating Ollama model: %MODEL_NAME%
echo.

ollama create %MODEL_NAME% -f Modelfile

if %errorlevel% equ 0 (
    echo.
    echo ==============================================================================
    echo SUCCESS: Ollama model created successfully!
    echo ==============================================================================
    echo.
    echo To use the model, run:
    echo   ollama run %MODEL_NAME%
    echo.
    echo ==============================================================================
) else (
    echo.
    echo Error: Failed to create Ollama model
    echo Please check the error messages above
    pause
    exit /b 1
)

pause
