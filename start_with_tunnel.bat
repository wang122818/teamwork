@echo off
chcp 65001 >nul
title 智能问答系统 - 公网隧道
echo.
echo ============================================
echo  智能问答系统 - 启动中...
echo  本机: http://localhost:5000
echo  局域网: http://你的IP:5000
echo  点击网页中的 [公网] 按钮生成外网地址
echo  按 Ctrl+C 停止服务
echo ============================================
echo.
python web_app.py
pause
