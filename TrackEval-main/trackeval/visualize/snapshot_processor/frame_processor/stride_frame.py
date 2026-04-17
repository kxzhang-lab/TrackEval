# IDSW和Frag的指标快照预处理
import numpy as np
import os
import yaml
from pathlib import Path
import random
from typing import List, Dict
from ..utils import make_save_path,draw_a_bbox,uniform_sample_2d,get_image_path
from ..drawing_tools import annotate_object_with_zoom

def preprocess_idsw_events(IDSW_dict):
    """单个IDSW事件预处理
    
    Args:
        IDSW_dict (dict): 单个IDSW事件的相关信息字典
        {
            "frame_data":frame_data,  # 当前时间戳与发生IDSW前的历史事件戳数据。
            "current":{
                        "gt_index":match_rows,  # 该时间戳下{TP}对的真值下标
                        "tracker_index":match_cols,  # 该时间戳下{TP}对的跟踪值下标
                      },
            "prev_id":prev_id,  # 发生IDSW前的历史跟踪ID
            "idsw_index":idsw_index  # 当前时间戳下发生IDSW的索引
        }
        frame_data (dict): 当前时间戳与发生IDSW前的历史事件戳数据。
        {
            "gt_ids":  # 真值ID数据
            {
                "cur":video_data["gt_ids"][cur_t],  # 当前时间戳下的gt_ids
                "prev":video_data["gt_ids"][prev_t],  # 发生IDSW前的历史时间戳下的gt_ids
            },
            "gt_dets":  # 真值边界框数据
            {
                "cur":video_data["gt_dets"][cur_t],  # 当前时间戳下的gt_bboxes
                "prev":video_data["gt_dets"][prev_t],  # 发生IDSW前的历史时间戳下的gt_bboxes
            },
            "tracker_ids":  # 跟踪ID数据
            {
                "cur":video_data["tracker_ids"][cur_t],  # 当前时间戳下的tracker_ids
                "prev":video_data["tracker_ids"][prev_t],  # 发生IDSW前的历史时间戳下的tracker_ids
            },
            "tracker_dets":  # 跟踪边界框数据
            {
                "cur":video_data["tracker_dets"][cur_t],  # 当前时间戳下的tracker_bboxes
                "prev":video_data["tracker_dets"][prev_t],  # 发生IDSW前的历史时间戳下的tracker_bboxes
            },
            "timestamp":  # 时间戳信息
            {
                "cur":cur_t,  # 当前时间戳
                "prev":prev_t,  # 发生IDSW前的历史时间戳 
            },
        }
    """
    # 1. 获取当前时间戳下发生的IDSW的下标位置。
    idsw_index = IDSW_dict["idsw_index"]  
    
    # 2. 获取当前时间戳和历史时间戳下的gt/track的id与bbox还有相应时间戳。
    frame_data = IDSW_dict["frame_data"]  
    # 3. 获取IDSW事件在当前时间戳下的相关信息
    # 3.1 获取当前时间戳下的各类数据
    cur_data = {f_k:frame_data[f_k]["cur"] for f_k in frame_data.keys() \
                if (isinstance(frame_data[f_k], dict) and "cur" in frame_data[f_k].keys())}
    cur_TP = IDSW_dict["current"]  # 当前时间戳下的TP对下标数组
    # 3.2 获取当前时间戳下的IDSW相关信息
    IDSW_cur = get_current_tracklet(cur_data, cur_TP, idsw_index)
    
    # 4. 获取IDSW事件在历史时间戳下的相关信息
    # 4.1 获取历史时间戳下的各类数据
    prev_id = IDSW_dict["prev_id"]  # 发生IDSW前的历史跟踪ID
    prev_data = {f_k:frame_data[f_k]["prev"] for f_k in frame_data.keys() \
                if (isinstance(frame_data[f_k], dict) and "prev" in frame_data[f_k].keys())}
    # 4.2 获取历史时间戳下的IDSW相关信息
    gt_id = IDSW_cur["gt_id"]  # 真值ID
    IDSW_prev = get_previous_tracklet(prev_data, prev_id, gt_id)
    
    # 5. 构造IDSW事件预处理结果字典
    IDSW_event = {
        "cur":IDSW_cur,  
        "prev":IDSW_prev,  
    }
    return IDSW_event


def get_current_tracklet(cur_data, cur_TP, idsw_index):
    """获取当前时刻下的gt_bbox、gt_id、tracker_bbox和tracker_id
    Args:
        cur_data (dict): 当前时间戳下的各类数据
        {
            "gt_ids":  # 真值ID数据
                [...],
            "gt_dets":  # 真值边界框数据
                [...],
            "tracker_ids":  # 跟踪ID数据
                [...],
            "tracker_dets":  # 跟踪边界框数据
                [...],
        }
        cur_TP (dict): 当前时间戳下的TP对下标数组
        {
            "gt_index":match_rows,  # 该时间戳下{TP}对的真值下标
            "tracker_index":match_cols,  # 该时间戳下{TP}对的跟踪值下标
        }
        idsw_index (int): 当前时间戳下发生IDSW的索引
    """
    # 1. 对“真值”进行处理
    gt_ids, gt_dets, gt_index = cur_data["gt_ids"], cur_data["gt_dets"], cur_TP["gt_index"]
    gt_bbox, gt_id = get_bbox_id_from_TP(gt_dets, gt_ids, gt_index, idsw_index)
    # 2. 对“预测”进行处理
    trk_ids, trk_dets, trk_index = cur_data["tracker_ids"], cur_data["tracker_dets"], cur_TP["tracker_index"]
    trk_bbox, trk_id = get_bbox_id_from_TP(trk_dets, trk_ids, trk_index, idsw_index)

    # 3. 构造IDSW事件当前时间戳下的相关信息字典
    IDSW_cur = {
        "gt_bbox":gt_bbox,  # 真值边界框
        "gt_id":gt_id,  # 真值ID 
        "trk_bbox":trk_bbox,  # 跟踪边界框
        "trk_id":trk_id,  # 跟踪ID
    }
    IDSW_cur.update({"timestamp":int(cur_data["timestamp"])})  # 当前时间戳下的相关信息
    return IDSW_cur


def get_bbox_id_from_TP(dets, ids, TP_indexs, idsw_index):
    """根据TP对的下标获取对应的bbox和id
    Args:
        dets (np.array)→(n,4): 边界框列表
        ids (np.ndarray)→(n,): ID列表
        TP_indexs (np.ndarray)→(M,): TP对的下标列表
        idsw_index (int): 当前时间戳下发生IDSW的索引
    Returns:
        bbox (np.array)→(4,): 边界框
        id_list (int): ID
    """
    TP_index = TP_indexs[idsw_index]  # 获取当前IDSW事件对应的TP对下标
    bbox = dets[TP_index].copy().tolist()  # 获取对应的边界框
    idd = ids[TP_index].copy()  # 获取对应的ID
    return bbox, int(idd)


def get_previous_tracklet(prev_data, prev_id, gt_id):
    """获取历史时间戳下的gt_bbox、gt_id、tracker_bbox和tracker_id
    Args:
        prev_data (dict): 历史时间戳下的各类数据
        {
            "gt_ids":  # 真值ID数据
                [...],
            "gt_dets":  # 真值边界框数据
                [...],
            "tracker_ids":  # 跟踪ID数据
                [...],
            "tracker_dets":  # 跟踪边界框数据
                [...],
        }
        prev_id (int): 发生IDSW前的历史跟踪ID
        gt_id (int): 真值ID
    """
    # 1. 获取历史时间戳下的真值边界框
    gt_ids, gt_dets = prev_data["gt_ids"], prev_data["gt_dets"]
    gt_bbox = gt_dets[np.where(gt_ids==gt_id)[0]].copy().squeeze(0)
    # 2. 获取历史时间戳下的跟踪边界框
    tracker_ids, tracker_dets = prev_data["tracker_ids"], prev_data["tracker_dets"]
    tracker_bbox = tracker_dets[np.where(tracker_ids==prev_id)[0]].copy().squeeze(0)

    # 3. 构造IDSW事件历史时间戳下的相关信息字典
    IDSW_prev = {
        "gt_bbox":gt_bbox.tolist(),  # 真值边界框
        "gt_id":int(gt_id),  # 真值ID 
        "trk_bbox":tracker_bbox.tolist(),  # 跟踪边界框
        "trk_id":int(prev_id),  # 跟踪ID
    }
    IDSW_prev.update({"timestamp":int(prev_data["timestamp"])})  # 发生IDSW前的历史时间戳下的相关信息
    return IDSW_prev


def IDSW_snapshot(snap_dict, eval_fields):
    """IDSW指标的快照抓取代码

    Args:
        snap_dict (dict): 某ID在当前时刻下的IDSW事件
        {
            "cur":  # 当前时刻下的相关状态
            {
                "gt_bbox":np.ndarray→(4,)  # 真值边界框
                "gt_id":int  # 真值ID
                "trk_bbox":np.ndarray→(4,)  # 跟踪边界框
                "trk_id":int  # 跟踪ID
                "timestamp":int  # 当前时间戳
            },  
            "prev":,  # 发生IDSW前的历史状态→同上
            "metric_category":'IDSW'  # 指标类别
        }
        eval_fields (dict): 该指标对应的快照保存路径字典
        {
            'IDSW':str,  # IDSW指标快照保存路径
        }
    """
    # 加一个防错判断：eval_fields里能且只能包含一个'IDSW'键
    if ('IDSW' not in eval_fields.keys()) or (len(eval_fields.keys())!=1):
        raise KeyError("eval_fields for IDSW_snapshot should only contain one key 'IDSW'.")
    # 构建该IDSW事件的唯一标识符————以身份切换前后时间戳命名
    cur_time = snap_dict["cur"]["timestamp"]
    prev_time = snap_dict["prev"]["timestamp"]
    event_key = f"{cur_time}_{prev_time}"
    # 构建快照事件字典
    # 把指标判断的键"metric_category"移除
    del_key = ["metric_category"]
    snap_dict = {k:v for k,v in snap_dict.items() if k not in del_key}
    IDSW_event = {event_key:snap_dict}
    return IDSW_event


def save_events_each_ID(ID_events,metric_name,save_dir):
    """
    brief:以轨迹为单位保存若干IDSW/Frag事件
    params:
        ID_events：一个字典，每个键为gt_id，值为该gt_id下若干IDSW/Frag事件。
        metric_name：指标名称
        save_dir：该指标的保存路径
    """
    for gt_id in ID_events.keys():
        file_name = f"traj_{gt_id}.yaml" if metric_name == 'IDSW' else f"{gt_id}.yaml"
        save_path = os.path.join(save_dir,file_name)
        with open(save_path, "w") as f:
            yaml.dump(ID_events[gt_id], f)
            f.close()

    
def visualize_error_idsw(video_path, error_item, error_key, save_dir):
    """IDSW错误可视化函数

    Args:
        video_path (str): 视频路径
        error_item (**): 当前标识下的错误条目
        error_key (**): 错误条目的唯一标识
        save_dir (str): 可视化结果保存路径
    """
    save_path = make_save_path(save_dir, error_key)
    prev_path = get_image_path(video_path,error_item["prev"]["timestamp"])
    cur_path = get_image_path(video_path,error_item["cur"]["timestamp"])
    if prev_path is None or cur_path is None: return
    annotate_object_with_zoom(prev_path,
                              [error_item["prev"]["gt_bbox"],error_item["prev"]["trk_bbox"]],
                              os.path.join(save_path,f"frame_{int(error_item['prev']['timestamp']):6d}.jpg"),
                              [error_item["prev"]["gt_id"],error_item["prev"]["trk_id"]],
                              colors=["red","blue"])
    annotate_object_with_zoom(cur_path,
                              [error_item["cur"]["gt_bbox"],error_item["cur"]["trk_bbox"]],
                              os.path.join(save_path,f"frame_{int(error_item['cur']['timestamp']):6d}.jpg"),
                              [error_item["cur"]["gt_id"],error_item["cur"]["trk_id"]],
                              colors=["red","blue"])

    
def visualize_error_frag(video_path, error_item, error_key, save_dir):
    """Frag错误可视化函数

    Args:
        video_path (str): 视频路径
        error_item (**): 当前标识下的错误条目
        error_key (**): 错误条目的唯一标识
        save_dir (str): 可视化结果保存路径
    """
    save_path = make_save_path(save_dir, error_key)
    # 1. 断裂前的那一帧
    pre_frame = error_item["break_start"] - 1
    pre_bbox = error_item["pre_bbox"]
    draw_a_bbox(video_path,pre_frame,pre_bbox,save_path,f"frame_{int(pre_frame):06d}.jpg")

    # 2. 画中间的缺失帧
    vis_misses = uniform_sample_2d(error_item["missing_frames"],4)
    for vis_mis in vis_misses:
        mis_frame = vis_mis["frame"]
        mis_bbox = vis_mis["gt_bbox"]
        draw_a_bbox(video_path,mis_frame,mis_bbox,save_path,f"frame_{int(mis_frame):06d}.jpg")
    
    # 3. 重新接上后的第一帧
    reconnect_frame = error_item["reconnect_frame"]
    reconnect_bbox = error_item["reconnect_bbox"]
    draw_a_bbox(video_path,reconnect_frame,reconnect_bbox,save_path,f"frame_{int(reconnect_frame):06d}.jpg")


def list_valid_videos(root_dir: str,num_ids_per_video:int) -> List[str]:
    """
    列出所有有效的视频文件夹（包含至少一个非空 gt_id_*.yaml 文件）
    """
    root_path = Path(root_dir)
    valid_videos = []
    
    for seq_dir in root_path.iterdir():
        if not seq_dir.is_dir():
            continue
        
        # 检查是否存在至少一个非空的 gt_id_*.yaml 文件
        has_valid_id ,valid_count = False, 0
        for yaml_file in seq_dir.glob("*.yaml"):
            if Path(yaml_file).stem == "path": continue
            if valid_count >= num_ids_per_video: 
                has_valid_id = True
                break
            if yaml_file.stat().st_size > 0:
                valid_count = valid_count + 1
        
        if has_valid_id:
            valid_videos.append(str(seq_dir.name))
    
    return valid_videos


def list_valid_ids(video_dir: str) -> List[str]:
    """
    列出视频文件夹下所有非空的 gt_id_*.yaml 文件对应的 ID
    """
    video_path = Path(video_dir)
    valid_ids = []
    
    metric_name = Path(video_dir).parts[-2]
    for yaml_file in video_path.glob("*.yaml"):
        if yaml_file.stat().st_size > 0:
            # 提取 ID，假设文件名格式为 "gt_id_123.yaml"
            if Path(yaml_file).stem == "path": continue
            id_str = yaml_file.stem.replace("traj_", "") if metric_name == 'IDSW' else yaml_file.stem
            valid_ids.append(id_str)
    
    return valid_ids


def load_events_from_id(video_dir: str, id_str: str) -> List[Dict]:
    """
    加载指定 ID 的 yaml 文件中的所有事件
    假设 yaml 文件内容为事件列表，每个事件是一个字典
    """
    yaml_name = f"traj_{id_str}.yaml" if Path(video_dir).parts[-2] == 'IDSW' else f"{id_str}.yaml"
    yaml_path = Path(video_dir) / yaml_name
    
    if not yaml_path.exists():
        return []
    
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            events = yaml.safe_load(f)
        
        # 处理不同的 yaml 结构
        if events is None:
            return []
        elif isinstance(events, list):
            return events
        elif isinstance(events, dict):
            # 如果是字典，尝试提取事件列表（根据实际结构调整）
            return events.keys()
        else:
            return []
    
    except (yaml.YAMLError, IOError) as e:
        print(f"加载 {yaml_path} 失败: {e}")
        return []


def sample_events(
    root_dir: str,
    params: tuple,
) -> Dict[str, Dict[str, List[Dict]]]:
    """
    从 IDSW/Frag 数据集中随机抽样事件
    
    参数:
        root_dir: 数据根目录（IDSW/Frag 所在目录）
        params: 抽样相关参数
    返回:
        嵌套字典: {视频名: {ID: [事件列表]}}
    """
    # 1. 获取所有有效视频
    _, num_videos, num_events_per_id, num_ids_per_video = params 
    all_videos = list_valid_videos(root_dir,num_ids_per_video)
    print(f"发现 {len(all_videos)} 个有效视频")
    
    """
        num_videos: 要抽样的视频数量
        num_ids_per_video: 每个视频抽样的 ID 数量
        num_events_per_id: 每个 ID 抽样的事件数量
    """
    if len(all_videos) < num_videos:
        print(f"警告: 有效视频数量 ({len(all_videos)}) 少于抽样数量 ({num_videos})，将使用全部视频")
        sampled_videos = all_videos
    else:
        sampled_videos = random.sample(all_videos, num_videos)
    print(f"抽中视频: {sampled_videos}")
    
    # 结果存储
    result = {}
    # 2. 对每个抽中的视频进行抽样
    for video_name in sampled_videos:
        video_path = Path(root_dir) / video_name
        
        # 获取该视频下所有有效 ID
        valid_ids = list_valid_ids(str(video_path))
        print(f"  视频 {video_name}: 发现 {len(valid_ids)} 个有效 ID")
        
        if len(valid_ids) < num_ids_per_video:
            print(f"    警告: ID 数量 ({len(valid_ids)}) 少于抽样数量 ({num_ids_per_video})，将使用全部")
            sampled_ids = valid_ids
        else:
            sampled_ids = random.sample(valid_ids, num_ids_per_video)
        print(f"  抽中 ID: {sampled_ids}")
        
        video_result = {}
        # 3. 对每个抽中的 ID 进行事件抽样
        for id_str in sampled_ids:
            events = load_events_from_id(str(video_path), id_str)
            print(f"    ID {id_str}: 共 {len(events)} 个事件")
            
            if len(events) == 0:
                print(f"      警告: ID {id_str} 无有效事件，跳过")
                continue
            
            if len(events) < num_events_per_id:
                print(f"      警告: 事件数量 ({len(events)}) 少于抽样数量 ({num_events_per_id})，将使用全部")
                sampled_events = events
            else:
                sampled_events = random.sample(events, num_events_per_id)
            video_result[id_str] = sampled_events
        
        if video_result:
            result[video_name] = video_result
    
    # 3. 可视化每个被采样到的条目
    metric_name = Path(root_dir).parts[-1]
    visualize_fnc = visualize_error_idsw if metric_name == 'IDSW' else visualize_error_frag
    for video_name in result.keys():
        video_yaml = os.path.join(root_dir,video_name,"path.yaml")
        with open(video_yaml,'r') as f:
            video_path = yaml.safe_load(f)["video_path"]
            f.close()
        for id_str in result[video_name].keys():
            yaml_name = f"traj_{id_str}.yaml" if metric_name == "IDSW" else f"{id_str}.yaml"
            yaml_path = os.path.join(root_dir,video_name,yaml_name)
            save_path = os.path.join(os.path.dirname(yaml_path),\
                                     os.path.basename(yaml_path).split('.')[0])  #相应可视化结果的保存文件夹路径——和.yaml文件的路径同级。
            with open(yaml_path, 'r') as f:
                events = yaml.safe_load(f)
            item_keys = result[video_name][id_str]
            for item_key in item_keys:
                event = events[item_key]
                visualize_fnc(video_path,event,item_key,save_path)
            



