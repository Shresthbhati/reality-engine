PY=C:/Users/shres/OneDrive/Desktop/codes/reality-engine/.venv/Scripts/python.exe
cd C:/Users/shres/OneDrive/Desktop/codes/re-w-timings
export PYTHONUTF8=1
for s in A B C; do bash C:/rr_timings/run.sh qa04$s 3300 $PY C:/rr_timings/qa04.py $s; done
bash C:/rr_timings/run.sh qa01 5600 $PY C:/rr_timings/qa01.py
