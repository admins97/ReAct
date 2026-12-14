# [AAAI 2027] ReAct: Revitalizing Action-Centric Representation for Partially Relevant Video Retrieval

> MinSeok Jung\*, SuBeen Lee\*, Woojin Jun, Hyun Seok Seong, Cheol-Ho Cho, Jae-Pil Heo <br>
> \* Equal contribution

##### Extended version with appendix: [[arXiv](#)]

The arXiv link will be added soon.

## Train
To train our ReAct, use follow instructions:
```
cd ReAct

sh train.sh

```
### eval
To evaluate our ReAct with pretrained ckpt, use follow instructions:
```
cd src
python src/main.py --gpu 0 --method GDB_v2 --clip_type l14 -d qvhighlight --use_ML --multi_ratio 2 --ignore --resume path_to_ckpt/best.ckpt
```
