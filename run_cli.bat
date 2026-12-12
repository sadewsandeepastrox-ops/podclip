@echo off
cd /d "%~dp0"
set /p LINK=Paste podcast link: 
set /p NUM=How many clips? (5-10, Enter = 8): 
if "%NUM%"=="" set NUM=8
python podclip.py "%LINK%" --clips %NUM%
pause
