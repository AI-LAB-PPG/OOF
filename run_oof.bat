@echo off
chcp 65001 > nul
REM ============================================================
REM  OOF 파이프라인 실행용 (step3_retrain 폴더에 두고 실행)
REM  아래 경로 4개와 RUN 이름만 바꿔서 쓰면 됩니다.
REM ============================================================
set DATA_ROOT=D:\watch7_pyppgdb_algorithm
set FULL_ROOT=D:\워치7 숨참기 데이터
set TEST_ROOT=final_test_data
set STEP1_MODEL=..\step1_apnea_model\output_train\best_c_stream_change_model.pt
set RUN=oof_runs\run01

python oof_pipeline.py ^
  --data_root "%DATA_ROOT%" ^
  --full_data_root "%FULL_ROOT%" ^
  --test_root "%TEST_ROOT%" ^
  --step2_dir ..\step2_calib_model ^
  --step1_model "%STEP1_MODEL%" ^
  --outdir "%RUN%" ^
  --with_baseline %*

pause