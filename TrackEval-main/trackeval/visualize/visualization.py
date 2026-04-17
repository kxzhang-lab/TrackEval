# 离线脚本：从错误数据中抽样可视化，考察错误类型。
import argparse
import os
import glob
import random
import yaml

from snapshot_processor.frame_processor.single_frame import sample_videos_fp_fn
from snapshot_processor.frame_processor.stride_frame import sample_events

# 参考指标类别集合
REF_METRIC_CATES = {
    'SINGLE_FRAME':{'metrics':['HOTA_FN','HOTA_FP','CLR_FN','CLR_FP'],'func':sample_videos_fp_fn},
    'STRIDE_FRAME':{'metrics':['IDSW','Frag'],'func':sample_events},
}

def visualize_entry():
    """该函数为可视化错误模式的主入口
    """
    # 1. 获取所有的待可视化失败模式的跟踪器。
    # 逻辑：如果没有传有效的跟踪器名称列表，则评估所有的抓取了快照的跟踪器。
    tracker_list = args.tracker if args.tracker else os.listdir(args.snap_dir)  
    # 2. 对所有的评估指标进行分类
    cate_metrics = categorize_metrics(args.metrics)
    # 3. 针对每个跟踪器-指标，进行错误模式可视化。
    prepare_visualization_data(tracker_list, cate_metrics)
    
    
def categorize_metrics(eval_metrics):
    """对所有的评估指标进行分类

    Args:
        eval_metrics (list): 输入参数空间中传过来的待评估指标集
    """
    cate_metrics = {}  # 已经分类的指标集→键为类别，值为指标列表。
    for eval_metric in eval_metrics:  # 针对每组指标
        for category in REF_METRIC_CATES.keys():  # 考察每组参考类别
            # 如果当前键还不存在，则进行初始化
            if cate_metrics.get(category,None) is None:  # 同时完成分类指标的类别初始化和读取
                cate_metrics[category] = []
            if eval_metric in REF_METRIC_CATES[category]['metrics']:  # 匹配待对于的指标，归类
                cate_metrics[category].append(eval_metric)
                break  # 当前指标归类完成后，无需再进行后面指标的归类
    return cate_metrics


def prepare_visualization_data(tracker_list,cate_metrics):
    """按照跟踪器-指标的顺序依次进行抽样和可视化

    Args:
        tracker_lists (list): 待评估的跟踪器
        cate_metrics (dict): 类别-指标字典
    """
    # 第一层遍历：待错误可视化的跟踪器。
    for tracker in tracker_list:
        tracker_dir = os.path.join(args.snap_dir,tracker)
        # 第一轮判断：看看该跟踪器是否存在相应的结果文件夹
        if not os.path.exists(tracker_dir):
            print(f"the result folder {tracker_dir} of tracker {tracker} doesn't exists.")
            continue
        
        # 如果该跟踪器的结果文件夹存在，看看相应的快照文件夹存不存在
        snap_dir = os.path.join(tracker_dir,"data/snapshots")
        if not os.path.exists(snap_dir):
            print(f"the snapshot folder {snap_dir} of tracker {tracker} doesn't exists.")
            continue
            
        # 第二层遍历：待错误可视化的指标类别。
        # ① 按指标类型进行I层遍历→不同指标类型的可视化逻辑不一致，需要调用相应的接口
        for category in cate_metrics.keys():
            # ② 每组类型下的不同指标的细粒度可视化。
            for eval_metric in cate_metrics[category]:
                # 第一层判断：看看该指标的相应文件夹存不存在
                metric_dir = os.path.join(snap_dir,eval_metric)
                if not os.path.exists(metric_dir):
                    print(f"the snap dir {metric_dir} of metric {eval_metric} doesn't exist.")
                    continue
                # 后面的具体判断按照指标类型确定
                sample_params = args.sample_v_freq, args.sample_v_num, args.sample_e_num, args.sample_t_num
                REF_METRIC_CATES[category]['func'](metric_dir,sample_params)
        
    
if __name__ == '__main__':
    # 1. 定义输入参数
    parser = argparse.ArgumentParser(allow_abbrev = False, description = "offline failure pattern visualization of MOT tracker.")
    parser.add_argument("--snap_dir", type = str, default = "./data/trackers/mot_challenge/zhangkexin-val")  # 所有快照数据的输入路径
    parser.add_argument("--tracker", type = list, default = ["adaptrack_cmc"])  # 可视化哪些跟踪器的失败模式
    parser.add_argument("--metrics", type = list, default = ['Frag','IDSW'])  #['HOTA_FN','HOTA_FP','CLR_FN','CLR_FP','Frag','IDSW'])  # 可视化每个跟踪器在哪些指标下的失败模式
    parser.add_argument("--sample_v_num", type = int, default = 2)  # 参与可视化的抽样视频数目
    parser.add_argument("--sample_e_num", type = int, default = 5)  # 参与可视化的抽样错误条目数目
    parser.add_argument("--sample_v_freq", type = int, default = 3)  # 对视频的随机采样次数
    parser.add_argument("--sample_t_num", type = int, default = 3)  # 参与可视化的轨迹数目
    args = parser.parse_args()
    
    # 2. 可视化流程开启
    visualize_entry()