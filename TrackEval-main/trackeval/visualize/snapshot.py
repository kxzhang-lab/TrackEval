# 快照类：评估时抓取错误数据并dump为json文件
import yaml
import os
import glob
from .snapshot_processor.frame_processor.single_frame import FN_FP_snapshot
from .snapshot_processor.frame_processor.stride_frame import IDSW_snapshot

# 指标类的eval_squence在调用快照类抓取的时候需要判断该错误是基于哪种指标的。
CATE_METRICS = {
    'HOTA_FP_FN':{'metrics':['HOTA_FP','HOTA_FN'],'func':FN_FP_snapshot},  # 基于HOTA的FP/FN指标类别
    'CLR_FP_FN':{'metrics':['CLR_FP','CLR_FN'], 'func':FN_FP_snapshot},# 基于CLR的FP/FN指标类别
    'IDSW':{'metrics':['IDSW'],'func':IDSW_snapshot},  # IDSW指标类别
    }

class SnapShot:
    def __init__(self):
        """快照类初始化
        """
        self.data_dir = f"/home/zhang-kexin/UAV_dataset/DynUAVI"  # 数据集图像总文件夹路径
        self.split_list = ["val", "test"]  # 待考察的子数据集名称列表
        # 这两个旨在获取帧图像对应的图像绝对路径，便于visualize时读取
        self.eval_fields = None  # 当前待评估的指标字段列表
        
        
    def make_eval_fields(self,eval_snapshot_fields):
        """设置该快照模块抓取的指标名称

        Args:
            eval_snapshot_fields (list): 指标名称列表
        """
        self.eval_fields = {eval_field:"" for eval_field in eval_snapshot_fields}
        
        
    def process_with_sequence(self, tracker, seq_name, tracker_folder, tracker_sub_folder):
        """创建当前跟踪器/视频序列的快照保存路径
        
        params:
            tracker:str 跟踪器名称
            seq_name:str 视频序列名称
            tracker_folder:str 跟踪结果总路径
            tracker_sub_folder:str 跟踪结果子文件夹名称
        """
        # .json文件保存路径→总路径初步设定为：data.tracker_fol/tracker/data.tracker_sub_fol
        output_dir = os.path.join(tracker_folder, tracker, tracker_sub_folder, "snapshots")  # 总路径
        # 针对每个指标依次进行步骤①和②
        for eval_field in self.eval_fields.keys():
            # ① 设置该指标的快照保存路径
            eval_dir = os.path.join(output_dir,eval_field)
            if not os.path.exists(eval_dir):
                os.makedirs(eval_dir)
            # 情况一：单帧指标→FP/FN→时间戳主导、瞬时/局部事件
            if ('FP' in eval_field) or ('FN' in eval_field):  
                save_path = os.path.join(eval_dir,f"{seq_name}.yaml")
                self.eval_fields[eval_field] = save_path  
                # ② 找出该视频对应的原始文件夹路径，并初步保存到.json文件里。  
                seq_dir = self.get_video_path(seq_name)
                with open(save_path, "w") as f:
                    data = {"video_path":seq_dir,"frame":{}}
                    yaml.dump(data, f)
                    f.close()
            # 情况二：跨帧指标→IDSW/Frag→轨迹主导、事件是“有上下文的、跨时间的”。
            elif eval_field == 'IDSW' or eval_field == 'Frag':
                # 1. 创建该视频的快照文件夹，然后以轨迹为单位记录IDSW或者Frag。
                seq_snap = os.path.join(eval_dir,f"{seq_name}")
                if not os.path.exists(seq_snap):
                    os.makedirs(seq_snap)
                self.eval_fields[eval_field] = seq_snap  # 该指标的快照保存路径
                # 2. 在该目录下单独创建一个.yaml文件用来记录该视频的路径
                seq_dir = self.get_video_path(seq_name)
                video_path_save = os.path.join(seq_snap,"path.yaml")
                with open(video_path_save, "w") as f:
                    data = {"video_path":seq_dir}
                    yaml.dump(data,f)
                    f.close()
    
    
    def get_video_path(self,seq_name):
        """基于该测试视频的名称获取该视频的文件夹路径

        Args:
            seq_name (str): 当前评估的视频段
        return:
            seq_dir (str): 找到的视频路径
        """
        seq_dir = None
        # 从初始化时设置的可选子数据集里依次遍历，看看每个子数据集下有没有该视频。
        for split_dataset in self.split_list:
            seq_dirs = glob.glob(f"{self.data_dir}/{split_dataset}/**/{seq_name}",recursive=True)
            # 要是找到了，则停止遍历，并返回该子数据集的名称。
            if len(seq_dirs):
                seq_dir = seq_dirs[0]
                break
        # 要是一直没找到，则发起异常：该视频没有找到相应的子数据集。
        if not seq_dir:
            raise FileNotFoundError(f"didn't find split dataset for video {seq_name}.")
        return seq_dir
    
    
    def make_snapshot(self,snap_dict):
        """获取指标快照

        Args:
            snap_dict (dict): 指标快照字典，该字典的内容根据具体的考察指标而定。
            传到该函数时，字典需要有"metric_category"键标注指标类型，进一步判断进入哪组处理接口。
        """
        metric_category = snap_dict.get("metric_category")
        if not metric_category or (metric_category not in CATE_METRICS.keys()):  # 没有对应的有效指标类别
            raise ValueError("metric category invalid in snapshot.")
        eval_fields = {}
        for eval_field in list(self.eval_fields.keys()):
            if eval_field in CATE_METRICS[metric_category]['metrics']:
                eval_fields.update({eval_field:self.eval_fields.get(eval_field)})
        _ = CATE_METRICS[metric_category]['func'](snap_dict,eval_fields)
        if metric_category == 'IDSW':
            return _
    
    
    