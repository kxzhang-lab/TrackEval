import numpy as np
import yaml
import re
import os
from pathlib import Path
import glob
import random

from ..utils import draw_a_bbox, make_save_path

# MOT任务中的FN、FP指标的快照抓取和详细可视化逻辑。
def FN_FP_snapshot(snap_dict,eval_fields):
    """FN/FP指标的快照抓取代码

    Args:
        snap_dict (dict): 快照字典
        {
            't':int,  # 时间戳序号
            'gt_dets':ndarray→(N,4),  # 真值边界框位置列表
            'tracker_dets':ndarray→(M,4),  # 跟踪器边界框位置列表
            'TP_gt_index':ndarray→(N,),  # TP真值边界框在该帧中的下标列表
            'TP_tracker_index':ndarray→(M,),  # TP跟踪器边界框在该帧中的下标列表
            'metric_category':str,  # 帧间类型指标
        }
        eval_fields (dict): 该指标对应的快照保存路径字典
        {
            '*_FN':str,  # FN指标快照保存路径
            '*_FP':str,  # FP指标快照保存路径
        }
    """
    # 解析快照字典
    t = snap_dict.get("t")
    gt_dets = snap_dict.get("gt_dets")
    tracker_dets = snap_dict.get("tracker_dets")
    TP_gt_index = snap_dict.get("TP_gt_index")
    TP_tracker_index = snap_dict.get("TP_tracker_index")
    
    # 分别获取FN和FP。
    FN_dets = get_false_detections(gt_dets,TP_gt_index)
    FP_dets = get_false_detections(tracker_dets,TP_tracker_index)
    
    # 保存快照
    FN_FP_save(FN_dets,FP_dets,t,eval_fields)
    
 
def get_false_detections(all_bboxes,matched_indices):
    """获取未匹配的边界框

    Args:
        all_bboxes (ndarray): 所有边界框，shape=(N,4)
        matched_indices (list): 已匹配边界框的下标列表
    Returns:
        false_bboxes (ndarray): 未匹配边界框，shape=(M,4)
    """
    false_indices = [i for i in range(len(all_bboxes)) if i not in matched_indices]
    false_bboxes = all_bboxes[false_indices] if len(false_indices) else np.array([]).reshape(0,4)
    return false_bboxes


def FN_FP_save(FN_dets,FP_dets,t,eval_fields):
    """保存FN和FP快照到对应的yaml文件中

    Args:
        FN_dets (ndarray): FN边界框，shape=(N,4)
        FP_dets (ndarray): FP边界框，shape=(M,4)
        t (int): 当前时间戳 序号        
        eval_fields (dict): 该指标对应的快照保存路径字典
        {
            '*_FN':str,  # FN指标快照保存路径
            '*_FP':str,  # FP指标快照保存路径
        }           
    """ 
    for metric_name in eval_fields.keys():
        if re.search('FN',metric_name):
            if len(FN_dets):
                save_single_shot(eval_fields,metric_name,FN_dets,t)
        elif re.search('FP',metric_name):
            if len(FP_dets):
                save_single_shot(eval_fields,metric_name,FP_dets,t)
        else:
            raise ValueError("metric name invalid in FN_FP_save.")
            

def save_single_shot(eval_fields,metric_name,result,t):
    """保存单个指标

    Args:
        eval_fields (dict): 该指标对应的快照保存路径字典
        {
            '*_FN':str,  # FN指标快照保存路径
            '*_FP':str,  # FP指标快照保存路径
        }  
        metric_name (str): 指标名称
        result (ndarray): 抓取结果
        t:(int): 时间戳序号
    """
    save_path = eval_fields.get(metric_name)
    with open(save_path, "r") as f:
        data = yaml.safe_load(f)
        f.close()
    frame_data = data.get("frame",{})
    frame_data[str(t)] = result.tolist()
    data["frame"] = frame_data
    with open(save_path, "w") as f:
        yaml.dump(data,f)
        f.close()
        
        
def visualize_error_fp_fn(video_path, bboxes, frame_index, save_dir):
    """FN/FP错误可视化函数

    Args:
        video_path (str): 视频路径
        bboxes (list): 当前时间戳下的错误边界框
        frame_index (str): 时间戳→从.yaml文件里读出来的，是str型。
        save_dir (str): 可视化结果保存路径
    """
    save_path = make_save_path(save_dir,frame_index)
    for idx, bbox in enumerate(bboxes):
        draw_a_bbox(video_path, frame_index, bbox, save_path, f"{str(idx)}.jpg")
        

def sample_videos_fp_fn(metric_dir,params):
    """针对FP/FN以视频为.yaml单位保存的条目进行抽样

    Args:
        metric_dir (string): 指标文件夹路径".../f"{trackers}"/f"{sub_tracker}/snap_shot/f"{metric}"
    return:
        异常标志位
    """
    # 第二层判断：指标文件夹存在了，看看有没有视频的.yaml文件夹。
    video_yamls = glob.glob(f"{metric_dir}/**/*.yaml",recursive=True)
    if not video_yamls:
        print(f"there is no video .yaml file in the dir {metric_dir}")
        return False
    
    # 要是在跟踪器-指标文件夹下找到了视频.yaml文件，则开始抽样。
    sample_dict = sample_video_er_item(video_yamls,params)
    if sample_dict["is_invalid"]:
        eval_metric,tracker = Path(metric_dir).parts[-1], Path(metric_dir).parts[-4]
        print(f"There doesn't exist valid .yaml file witch contains error items of metric {eval_metric} in tracker {tracker}.")
        return False
    
    # 视频-错误条目抽样出来了。则现在就按照视频-抽样条目的顺序进行可视化。
    visualize_sample_videos(sample_dict['video'], visualize_error_fp_fn)


def sample_video_er_item(video_paths,params):
    """根据该指标下的所有.yaml快照文件进行视频-错误条目的抽样

    Args:
        video_paths (list): 所有.yaml快照文件路径列表
        params (tuple): 抽样相关参数
    return:
        sample_dict (dict): 采样字典，结构如下：
        sample_dict = {
            'video':{
                ...
                'seq_i':{
                    'yaml_path':yaml_path : (str),
                    'item_keys':item_keys : (list)
                }
                ...
            }
            'is_invalid':is_invalid : (bool) → 要是填成True，那么该指标底下没有包含有效错误条目的.yaml文件。这时跳过该文件。
        }
    """
    # 采样是否有效的标志位
    sample_dict = {
        'video' : {},  # 抽样抽中的视频，包括：.yaml文件路径和错误条目的键构成的列表。
        'is_invalid' : True  # 一开始设该指标下不存在包含有效错误条目的视频.yaml文件→采样无效。
    }  
    sample_v_num, sample_e_num, _ = params

    # 将包含错误帧数最多的视频先采集一波。
    valid_video_paths, timestamp_counts = [], []
    for video_path in video_paths:
        with open(video_path, 'r') as f:
            data = yaml.safe_load(f)
            f.close()
        frame_data = data.get("frame",{})
        if not frame_data: continue
        timestamp_count = len(frame_data.keys())
        valid_video_paths.append(video_path)
        timestamp_counts.append(timestamp_count)
    if len(timestamp_counts) == 0: return sample_dict
    # 每组采集到的视频里，把出错最多的时间戳都采集出来。

    video_sort_idx = np.argsort(np.array(timestamp_counts))[::-1]
    sample_video_paths = [valid_video_paths[video_sort_idx[i]] for i in range(min(len(valid_video_paths),sample_v_num))]
    
    # 每组视频采样错误条目，并将错误条目的键和该.yaml文件的路径一起保存到sample_dict字典中。
    is_invalid = True
    for sample_video_path in sample_video_paths:
        with open(sample_video_path, 'r') as f:
            data = yaml.safe_load(f)
            f.close()
        frame_data = data.get("frame",{})
        valid_frames,valid_nums = [],[]
        for frame in list(frame_data.keys()):
            items = frame_data.get(f"{frame}",None)
            if not items: continue
            is_invalid = is_invalid and (not(len(items)>0))
            valid_frames.append(frame)
            valid_nums.append(len(items))
        item_sort_idx = np.argsort(np.array(valid_nums))[::-1]
        sample_keys = [valid_frames[item_sort_idx[i]] for i in range(min(sample_e_num,len(valid_frames)))]
        video_dict = {"yaml_path":sample_video_path,"item_keys":list(sample_keys)}
        video_name = os.path.basename(sample_video_path).split('.')[0]
        sample_dict['video'][video_name] = video_dict
    sample_dict["is_invalid"] = is_invalid
    return sample_dict


def is_contain_error_items(video_path):
    """判断当前视频是否包含有效的错误条目

    Args:
        video_path (str): .yaml文件路径
    return:
        is_video_valid (bool): .yaml文件的有效标志位
    """
    with open(video_path,"r") as f:
        data = yaml.safe_load(f)
        f.close()
    if data is None: return False
    frame_data = data.get("frame",{})
    if not frame_data:
        is_video_valid = False  # 帧字段为空，无有效条目。
    else:
        is_video_valid = True  # 反之存在有效条目
    return is_video_valid


def visualize_sample_videos(sample_videos,visualize_func):
    """对抽样到的视频进行可视化
    
    Args:
        sample_videos:{   # 抽样的视频
            ...
            'seq_i':{   
                'yaml_path':yaml_path : (str),
                'item_keys':item_keys : (list)
            }
            ...
        }
        visualize_func:可视化函数的名称/地址
    """
    for video_index in sample_videos.keys():
        yaml_path = sample_videos[video_index]['yaml_path']  # 当前抽样视频的.yaml路径
        save_path = os.path.join(os.path.dirname(yaml_path),os.path.basename(yaml_path).split('.')[0])  #相应可视化结果的保存文件夹路径——和.yaml文件的路径同级。
        # 1. 从.yaml文件读取视频路径和帧数据。
        with open(yaml_path,'r') as f:
            data = yaml.safe_load(f)
            f.close()
        video_path = data['video_path']  # 当前视频的路径
        frame_data = data['frame']  # 当前视频的错误快照数据
        # 2. 依次对每个抽样条目进行可视化。
        item_keys = sample_videos[video_index]['item_keys']  # 当前抽样视频的抽取错误条目标识
        for item_key in item_keys:
            item_data = frame_data[item_key]
            visualize_func(video_path,item_data,item_key,save_path)
                                  
    
    
    
    