
from ._base_metric import _BaseMetric
from .. import _timing

from ..visualize.snapshot import SnapShot

class Count(_BaseMetric):
    """Class which simply counts the number of tracker and gt detections and ids."""
    def __init__(self, config=None):
        super().__init__()
        self.integer_fields = ['Dets', 'GT_Dets', 'IDs', 'GT_IDs']
        self.fields = self.integer_fields
        self.summary_fields = self.fields
        
        # 快照设置
        self.is_needsnap = False
        if config.get('NEEDSNAP'):
            is_need_snapshot, snap_metrics = self.judge_need_snapshot()
            self.is_needsnap = is_need_snapshot # 基于指标类内的指标名称，判断是否需要加快照
            if self.is_needsnap:
                self.snapshot = SnapShot()  # 初始化快照类
                # 设置该快照抓取的评估指标名称
                self.snapshot.make_eval_fields(snap_metrics)

    @_timing.time
    def eval_sequence(self, data):
        """Returns counts for one sequence"""
        # Get results
        res = {'Dets': data['num_tracker_dets'],
               'GT_Dets': data['num_gt_dets'],
               'IDs': data['num_tracker_ids'],
               'GT_IDs': data['num_gt_ids'],
               'Frames': data['num_timesteps']}
        return res

    def combine_sequences(self, all_res):
        """Combines metrics across all sequences"""
        res = {}
        for field in self.integer_fields:
            res[field] = self._combine_sum(all_res, field)
        return res

    def combine_classes_class_averaged(self, all_res, ignore_empty_classes=None):
        """Combines metrics across all classes by averaging over the class values"""
        res = {}
        for field in self.integer_fields:
            res[field] = self._combine_sum(all_res, field)
        return res

    def combine_classes_det_averaged(self, all_res):
        """Combines metrics across all classes by averaging over the detection values"""
        res = {}
        for field in self.integer_fields:
            res[field] = self._combine_sum(all_res, field)
        return res
