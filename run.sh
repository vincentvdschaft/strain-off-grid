FILE=source/phantom_ischemic.hdf5
OUT=out/sweep/my_run/frame-000
mkdir -p $OUT
uv run solve $FILE --config config/cardiac.toml --first-frame 0 --transmits 0-2 --solution-path $OUT/tx000-004.hdf5
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run evaluate_strain_generic out/sweep/my_run/frame-000/tx000-004.hdf5