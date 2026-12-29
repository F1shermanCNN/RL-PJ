@echo off
setlocal
cd /d "%~dp0"
where cl >nul 2>nul || call "%ProgramFiles(x86)%\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat"
cl /O2 /std:c++17 /nologo /EHsc /LD engine.cpp /Fe:engine.dll
