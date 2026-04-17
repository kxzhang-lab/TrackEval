import os
from pathlib import Path
import numpy as np
from .drawing_tools import annotate_object_with_zoom

def get_image_path(video_path,frame_index):
    """从视频路径和图像帧序号下获取图像绝对路径

    Args:
        video_path (str): 视频路径
        frame_index (int): 图像帧序号
    return:
        img_path :图像路径→不存在则返回None
    """
    img_path = os.path.join(video_path,"img1",f"frame_{int(frame_index):06d}.jpg")
    if not os.path.exists(img_path):
        print(f"path {img_path} doesn't exist.")
        return None
    return img_path


def make_save_path(save_dir,item_name):
    """根据保存文件夹路径和条目名称构建具体条目的保存路径并返回

    Args:
        save_dir (str): 保存文件夹路径
        file_name (str): 条目名称
    return:
        save_path (str): 具体条目的保存路径
    """
    save_path = os.path.join(save_dir,item_name)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    return save_path


def draw_a_bbox(video_path,frame_index,bbox,save_path,img_name):
    """依次画每一个bbox
    Args:
        video_path (str): 视频文件夹的绝对路径
        frame_index (int): 帧号
        bboxes (list): 每一组[x,y,w,h]边界框构成的二维数组
        save_path (str): 保存路径
        img_name (str): 图像名称
    """
    img_path = get_image_path(video_path, frame_index)
    if img_path is None: return
    video_name = str(Path(video_path).parts[-1])
    assert len(bbox) == 4, "bbox {} invalid of frame {} in video {}".\
        format(bbox,frame_index,video_name)
    annotate_object_with_zoom(img_path, bbox, os.path.join(save_path,img_name))


def uniform_sample_2d(lst_2d, sample_count):
    """
    从二维列表中均匀抽取指定数量的子列表
    
    参数:
        lst_2d: 一维列表，每个列表为一个字典
        sample_count: 要抽取的子列表数量
    
    返回:
        抽取后的二维列表（如果原列表长度不足，返回原列表本身）
    """
    n = len(lst_2d)
    # 如果原列表长度不足，直接返回原列表
    if n <= sample_count:
        return lst_2d
    # 计算均匀采样的步长
    indices = np.linspace(0, n - 1, sample_count, dtype=int)
    return [lst_2d[idx] for idx in indices]