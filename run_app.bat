@echo off
setlocal
cd /d "%~dp0"
title Paper2Code (Gemini + Streamlit)

where python >nul 2>nul
if errorlevel 1 (
  echo Python nahi mila. Pehle Python 3.10+ install karo: https://www.python.org/downloads/
  echo Install ke time "Add python.exe to PATH" tick zaroor karna.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Virtual environment bana raha hu...
  python -m venv .venv
  if errorlevel 1 ( echo venv nahi bana. & pause & exit /b 1 )
)

echo [2/4] Requirements install ho rahi hain...
".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt
if errorlevel 1 ( echo Install fail hua. Upar ka error dekho. & pause & exit /b 1 )

if not exist ".env" (
  echo [3/4] .env file nahi mili, bana raha hu.
  set /p KEY=Apni Gemini API key paste karo: 
  > .env echo GEMINI_API_KEY=%KEY%
  >> .env echo GEMINI_MODEL=gemini-3.8-flash
  >> .env echo GEMINI_FALLBACK_MODELS=gemini-3.5-flash-lite,gemini-4-hydrogen
) else (
  echo [3/4] .env mil gayi.
)

echo [4/4] Streamlit start ho raha hai... browser me http://localhost:8501 khulega.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
