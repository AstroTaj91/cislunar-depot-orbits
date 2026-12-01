@echo off
set KIT=C:\Users\User\Documents\depot-orbits\gmat_kit
cd /d C:\Users\User\Downloads\gmat-win-R2026a\bin
for %%N in (NRHO_9to2 L2halo_14d axialL4_6838 axialL4_6799 axialL4_6763) do (
  echo Running %%N ...
  GmatConsole.exe "%KIT%\persist_%%N.script" > "%KIT%\log_%%N.txt" 2>&1
)
echo ALL DONE > "%KIT%\run_done.txt"
echo Finished. You can close this window.
