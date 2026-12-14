# CMAD stage
python src/main.py --gpu 0 --method CMAD_v2 --clip_type l14 -d qvhighlight --use_ML --multi_ratio 2 --ignore
# GDB stage
python src/main.py --gpu 0 --method GDB_v2 --clip_type l14 -d qvhighlight --use_ML --multi_ratio 2 --ignore