@echo off
rem Runs the International Hub SharePoint filing and appends to a log.
rem Scheduled every 15 minutes by the Windows task "Yochi Intl Hub - SharePoint filing".
cd /d "%~dp0.."
py -I scripts\file_uploads.py >> "%LOCALAPPDATA%\yochi-intl-hub-filing.log" 2>&1
