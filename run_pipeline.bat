@echo off
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

echo Running data downloader...
python data\data_downloader.py
if errorlevel 1 exit /b 1

echo Running data processor...
python data\data_processor.py
if errorlevel 1 exit /b 1

echo Training ML models...
python models\ml_models.py
if errorlevel 1 exit /b 1

echo.
echo Pipeline complete! Start the dashboard with:
echo   streamlit run notebooks\dashboard.py
