python scripts/run_mot_challenge.py \
    --BENCHMARK MyUAV \
    --SPLIT_TO_EVAL test \
    --TRACKERS_TO_EVAL diffmot \
    --METRICS HOTA CLEAR Identity VACE \
    --USE_PARALLEL True \
    --NUM_PARALLEL_CORES 8

python scripts/run_mot_challenge.py \
    --BENCHMARK yjt \
    --SPLIT_TO_EVAL val \
    --TRACKERS_TO_EVAL botsort \
    --METRICS HOTA CLEAR Identity VACE \
    --USE_PARALLEL True \
    --NUM_PARALLEL_CORES 8  \

python scripts/run_mot_challenge.py \
    --BENCHMARK drone \
    --SPLIT_TO_EVAL val \
    --TRACKERS_TO_EVAL ocsort \
    --METRICS HOTA CLEAR Identity VACE \
    --USE_PARALLEL True \
    --NUM_PARALLEL_CORES 8

python /home/ye-jingtao/uav_mot/TrackEval/tools/remap_tracker_ids.py --input /home/ye-jingtao/uav_mot/TrackEval/data/trackers/mot_challenge/yjt-val/ocsort/data_origin --output /home/ye-jingtao/uav_mot/TrackEval/data/trackers/mot_challenge/yjt-val/ocsort/data