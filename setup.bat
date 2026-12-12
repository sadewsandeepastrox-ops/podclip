@echo off
echo Installing PodClip requirements...
python -m pip install -U anthropic yt-dlp faster-whisper "opencv-python<5" requests pydantic
where claude >nul 2>nul || if not exist "%USERPROFILE%\.local\bin\claude.exe" powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://claude.ai/install.ps1 | iex"
where ffmpeg >nul 2>nul || winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
if not exist .env copy .env.example .env
echo.
echo Done. Double-click run.bat, click "Connect Claude" and sign in with your Claude account.
pause
