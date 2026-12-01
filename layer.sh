.venv/bin/python -m recur_model.evaluate_outputs \
	configs2/neo_fsr6 \
	/mnt/f/recur2/runs/neo_fsr6 \
	--layers --loops --even-ffn \
	--batch-size 1 --compile

.venv/bin/python -m recur_model.evaluate_outputs \
  configs2/r6 \
  /mnt/f/recur2/runs/r6 \
  --layers --loops --even-ffn \
  --batch-size 8 \
  --compile

.venv/bin/python -m recur_model.evaluate_outputs \
  configs2/r4 \
  /mnt/f/recur2/runs/r4 \
  --layers --loops --even-ffn \
  --batch-size 4 \
  --compile

.venv/bin/python -m recur_model.evaluate_outputs \
  configs2/r2 \
  /mnt/f/recur2/runs/r2 \
  --layers --loops --even-ffn \
  --batch-size 8 \
  --compile

.venv/bin/python -m recur_model.evaluate_outputs \
	configs2/neo_fsr2 \
	/mnt/f/recur2/runs/neo_fsr2 \
	--layers --loops --even-ffn \
	--batch-size 4 --compile

.venv/bin/python -m recur_model.evaluate_outputs \
	configs2/neo_fsr4 \
	/mnt/f/recur2/runs/neo_fsr4 \
	--layers --loops --even-ffn \
	--batch-size 2 --compile
