@echo off
echo ============================================================
echo  Claude sign-in token for the PodClip Google Colab notebook
echo ============================================================
echo A browser page opens - sign in with your Claude account.
echo Then copy the token printed below (starts with sk-ant-oat)
echo and add it in Colab's key icon as  CLAUDE_CODE_OAUTH_TOKEN
echo Keep it private: it lets someone use your Claude plan.
echo.
where claude >nul 2>nul && (claude setup-token) || ("%USERPROFILE%\.local\bin\claude.exe" setup-token)
pause
