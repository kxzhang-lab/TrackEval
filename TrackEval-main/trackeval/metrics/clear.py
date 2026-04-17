import os
import yaml
import numpy as np
from scipy.optimize import linear_sum_assignment
from ._base_metric import _BaseMetric
from .. import _timing
from .. import utils
from ..visualize.snapshot import SnapShot  # 引入快照类
from ..visualize.snapshot_processor.frame_processor.stride_frame \
    import preprocess_idsw_events,save_events_each_ID   # IDSW事件预处理函数

class CLEAR(_BaseMetric):
    """Class which implements the CLEAR metrics"""

    @staticmethod
    def get_default_config():
        """Default class config values"""
        default_config = {
            'THRESHOLD': 0.5,  # Similarity score threshold required for a TP match. Default 0.5.
            'PRINT_CONFIG': True,  # Whether to print the config information on init. Default: False.
        }
        return default_config

    def __init__(self, config=None):
        super().__init__()
        main_integer_fields = ['CLR_TP', 'CLR_FN', 'CLR_FP', 'IDSW', 'MT', 'PT', 'ML', 'Frag']
        extra_integer_fields = ['CLR_Frames']
        self.integer_fields = main_integer_fields + extra_integer_fields
        main_float_fields = ['MOTA', 'MOTP', 'MODA', 'CLR_Re', 'CLR_Pr', 'MTR', 'PTR', 'MLR', 'sMOTA']
        extra_float_fields = ['CLR_F1', 'FP_per_frame', 'MOTAL', 'MOTP_sum']
        self.float_fields = main_float_fields + extra_float_fields
        self.fields = self.float_fields + self.integer_fields
        self.summed_fields = self.integer_fields + ['MOTP_sum']
        self.summary_fields = main_float_fields + main_integer_fields

        # Configuration options:
        self.config = utils.init_config(config, self.get_default_config(), self.get_name())
        self.threshold = float(self.config['THRESHOLD'])
        
        # 设置快照的启动开关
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
        """Calculates CLEAR metrics for one sequence"""
        # Initialise results
        res = {}
        for field in self.fields:
            res[field] = 0

        # Return result quickly if tracker or gt sequence is empty
        if data['num_tracker_dets'] == 0:
            res['CLR_FN'] = data['num_gt_dets']
            res['ML'] = data['num_gt_ids']
            res['MLR'] = 1.0
            return res
        if data['num_gt_dets'] == 0:
            res['CLR_FP'] = data['num_tracker_dets']
            res['MLR'] = 1.0
            return res

        # Variables counting global association
        num_gt_ids = data['num_gt_ids']  # 真实轨迹数目
        gt_id_count = np.zeros(num_gt_ids)  # For MT/ML/PT
        gt_matched_count = np.zeros(num_gt_ids)  # For MT/ML/PT
        gt_frag_count = np.zeros(num_gt_ids)  # For Frag

        # Note that IDSWs are counted based on the last time each gt_id was present (any number of frames previously),
        # but are only used in matching to continue current tracks based on the gt_id in the single previous timestep.
        prev_tracker_id = np.nan * np.zeros(num_gt_ids)  # For scoring IDSW
        prev_timestep_tracker_id = np.nan * np.zeros(num_gt_ids)  # For matching IDSW
        prev_tracker_frame = -1 * np.ones(num_gt_ids, dtype=int)  # last frame index where prev_tracker_id was seen

        # Calculate scores for each timestep
        # prepare per-frame IDSW recording
        idsw_per_frame = np.zeros(data['num_timesteps'], dtype=int)

        ### TODO: 对于Frag的抓取增加Frag事件字典，实时跟踪每一个发生了Frag的gt_id的实时状态。
        is_frag = self.is_needsnap and 'Frag' in self.snapshot.eval_fields.keys()  # 是否要抓取Frag事件
        if is_frag: active_frag, save_frag = {}, {}
        is_need_idsw = self.is_needsnap and 'IDSW' in self.snapshot.eval_fields.keys()
        if is_need_idsw: save_idsw = {}

        for t, (gt_ids_t, tracker_ids_t) in enumerate(zip(data['gt_ids'], data['tracker_ids'])):
            # 构建快照字典
            is_FP_FN = self.is_needsnap and 'CLR_FP' in self.snapshot.eval_fields.keys() \
                and 'CLR_FN' in self.snapshot.eval_fields.keys()
            if is_FP_FN:
                snap_dict = {
                    't':t,  # 时间戳序号
                    'gt_dets':data['gt_dets'][t],  # 真值边界框位置列表
                    'tracker_dets':data['tracker_dets'][t],  # 跟踪器边界框位置列表
                    'TP_gt_index':np.array([]),  # TP真值边界框在该帧中的下标列表
                    'TP_tracker_index':np.array([]),  # TP跟踪器边界框在该帧中的下标列表
                    'metric_category':"CLR_FP_FN",  # 帧间类型指标
                }

            # Deal with the case that there are no gt_det/tracker_det in a timestep.
            if len(gt_ids_t) == 0:
                if is_FP_FN: self.snapshot.make_snapshot(snap_dict)
                res['CLR_FP'] += len(tracker_ids_t)
                continue
            if len(tracker_ids_t) == 0:
                if is_FP_FN: self.snapshot.make_snapshot(snap_dict)
                res['CLR_FN'] += len(gt_ids_t)
                gt_id_count[gt_ids_t] += 1
                continue

            # Calc score matrix to first minimise IDSWs from previous frame, and then maximise MOTP secondarily
            similarity = data['similarity_scores'][t]
            score_mat = (tracker_ids_t[np.newaxis, :] == prev_timestep_tracker_id[gt_ids_t[:, np.newaxis]])
            score_mat = 1000 * score_mat + similarity
            score_mat[similarity < self.threshold - np.finfo('float').eps] = 0

            # Hungarian algorithm to find best matches
            match_rows, match_cols = linear_sum_assignment(-score_mat)
            actually_matched_mask = score_mat[match_rows, match_cols] > 0 + np.finfo('float').eps
            match_rows = match_rows[actually_matched_mask]
            match_cols = match_cols[actually_matched_mask]

            # 在单帧相似度矩阵匹配到的{TP}下标处插快照钩子。
            if is_FP_FN:
                snap_dict['TP_gt_index'] = match_rows  # TP真值边界框在该帧中的下标列表
                snap_dict['TP_tracker_index'] = match_cols  # TP跟踪器边界
                self.snapshot.make_snapshot(snap_dict)

            matched_gt_ids = gt_ids_t[match_rows]   # 当前帧下被匹配上预测轨迹的真实轨迹
            matched_tracker_ids = tracker_ids_t[match_cols]   # 当前帧下被匹配上真实轨迹的预测轨迹

            if is_frag:
                # 抓取当前时刻下所有处于FN状态的gt_ids，如果每一组gt_id都在active_frag字典里，那么该gt_id处于Frag中的状态，需要将其计入Frag事件。
                fn_gt_ids = gt_ids_t[np.isin(gt_ids_t, matched_gt_ids, invert=True)]
                for gt_id in fn_gt_ids:
                    if gt_id in active_frag.keys():
                        # 该gt_id处于Frag状态，需要将其计入Frag事件。
                        active_frag[gt_id]["missing_frames"].append({"frame":t,"gt_bbox":(data["gt_dets"][t][data["gt_ids"][t] == gt_id][0]).tolist()})

            # Calc IDSW for MOTA
            prev_matched_tracker_ids = prev_tracker_id[matched_gt_ids]
            prev_matched_frames = prev_tracker_frame[matched_gt_ids]
            is_idsw = (np.logical_not(np.isnan(prev_matched_tracker_ids))) & (
                np.not_equal(matched_tracker_ids, prev_matched_tracker_ids))
            
            if is_need_idsw and np.any(is_idsw):  # 插入IDSW快照
                for idsw_index in np.where(is_idsw)[0]:
                    # 针对当前时刻下发生了IDSW的ID进行处理→IDSW描述的是ID级的事件而不是帧级的事件。
                    prev_t = prev_matched_frames[idsw_index]  # 把发生了IDSW前的历史时刻挑出来。
                    prev_id = prev_matched_tracker_ids[idsw_index]  # 发生了IDSW前的历史ID。
                    # 把gt_ids、gt_bboxes、tracker_ids和tracker_bboxes在当前时刻和历史时刻下的值都拿出来放到IDSW的处理函数中。
                    frame_keys, frame_data= ["gt_ids", "gt_dets", "tracker_ids", "tracker_dets"], {}
                    for frame_key in frame_keys:
                        frame_state = {
                            "cur":data[frame_key][t],
                            "prev":data[frame_key][prev_t]
                        }
                        frame_data[frame_key] = frame_state
                    frame_data["timestamp"] = {"cur":t, "prev": prev_t}
                    IDSW_dict = {
                        "frame_data":frame_data,  # 当前时间戳与发生IDSW前的历史事件戳数据。
                        "current":{
                            "gt_index":match_rows,  # 该时间戳下{TP}对的真值下标
                            "tracker_index":match_cols,  # 该时间戳下{TP}对的跟踪值下标
                         },
                        "prev_id":prev_id,  # 发生IDSW前的历史跟踪ID
                        "idsw_index":idsw_index,  # 当前时间戳下发生IDSW的索引
                        "seq_name":data["seq"],  # 视频段名称
                    }
                    IDSW_event = preprocess_idsw_events(IDSW_dict)
                    IDSW_event.update({"metric_category":'IDSW'})  # 补充指标类型，在快照脚本中根据具体的类型分发给不同的指标细粒度脚本来处理。
                    IDSW_save = self.snapshot.make_snapshot(IDSW_event)
                    gt_id = next(iter(IDSW_save.values()))["cur"]["gt_id"]
                    if gt_id not in save_idsw.keys():save_idsw[gt_id]={}
                    save_idsw[gt_id].update(IDSW_save)
                
            # record and accumulate IDSWs
            idsw_per_frame[t] = int(np.sum(is_idsw))
            res['IDSW'] += idsw_per_frame[t]

            # record detailed events: for each idsw store gt_id, prev_id, prev_frame, change_frame, new_id
            if 'IDSW_events' not in res:
                res['IDSW_events'] = []
            if np.any(is_idsw):
                true_idx = np.where(is_idsw)[0]
                for idx in true_idx:
                    # Map relabeled indices back to original IDs if available in data
                    raw_gt_idx = int(matched_gt_ids[idx])
                    raw_prev_tracker_idx = prev_matched_tracker_ids[idx]
                    raw_new_tracker_idx = int(matched_tracker_ids[idx])

                    if 'orig_gt_ids' in data and raw_gt_idx < len(data['orig_gt_ids']):
                        gt = int(data['orig_gt_ids'][raw_gt_idx])
                    else:
                        gt = raw_gt_idx

                    if not np.isnan(raw_prev_tracker_idx):
                        prev_tracker_idx_i = int(raw_prev_tracker_idx)
                        if 'orig_tracker_ids' in data and prev_tracker_idx_i < len(data['orig_tracker_ids']):
                            prev_id = int(data['orig_tracker_ids'][prev_tracker_idx_i])
                        else:
                            prev_id = prev_tracker_idx_i
                    else:
                        prev_id = -1

                    prev_frame = int(prev_matched_frames[idx]) if prev_matched_frames[idx] >= 0 else -1

                    if 'orig_tracker_ids' in data and raw_new_tracker_idx < len(data['orig_tracker_ids']):
                        new_id = int(data['orig_tracker_ids'][raw_new_tracker_idx])
                    else:
                        new_id = raw_new_tracker_idx

                    res['IDSW_events'].append({'gt_id': gt, 'prev_id': prev_id, 'prev_frame': prev_frame,
                                               'change_frame': int(t), 'new_id': new_id})

            # Update counters for MT/ML/PT/Frag and record for IDSW/Frag for next timestep
            gt_id_count[gt_ids_t] += 1
            gt_matched_count[matched_gt_ids] += 1
            not_previously_tracked = np.isnan(prev_timestep_tracker_id)

            ## TODO：如果要抓取Frag事件，则需要统计从当前时刻开始丢的gt_ids。
            if is_frag: previously_tracked = np.logical_not(not_previously_tracked)  # 上一个时刻下被匹配到的

            prev_tracker_id[matched_gt_ids] = matched_tracker_ids
            prev_tracker_frame[matched_gt_ids] = t
            prev_timestep_tracker_id[:] = np.nan
            prev_timestep_tracker_id[matched_gt_ids] = matched_tracker_ids
            currently_tracked = np.logical_not(np.isnan(prev_timestep_tracker_id))
            gt_frag_count += np.logical_and(not_previously_tracked, currently_tracked)

            ## TODO：抓取Frag事件：当前时刻下开始丢的，前面一直在丢而这一帧重新接上的。
            if is_frag:
                # 当前时刻下开始丢的：上一个时刻被匹配到但这一时刻没有被匹配到的。
                start_frag = np.logical_and(previously_tracked, np.logical_not(currently_tracked))
                # 获取当前时刻下跟丢的所有gt_ids并加入事件字典
                if len(np.nonzero(start_frag)[0]) > 0:
                    for gt_id in np.nonzero(start_frag)[0]:
                        if gt_id in data["gt_ids"][t]:  # 前一个时刻有当前时刻没有也包括轨迹结束的情况，这种情况不算Frag。
                            ## 在字典中增加关于gt_id的Frag事件
                            active_frag[gt_id]={
                                "break_start":t, # 该gt_id开始丢的时间戳
                                "pre_bbox":(data["gt_dets"][t-1][data["gt_ids"][t-1] == gt_id][0]).tolist(), # 该gt_id在开始丢的前一个时间戳下的真值框
                                "missing_frames":[
                                    {"frame":t,"gt_bbox":(data["gt_dets"][t][data["gt_ids"][t] == gt_id][0]).tolist()},
                                ]
                            }
                # 从当前时刻开始重新接上的轨迹
                reconnect_frag = np.logical_and(not_previously_tracked,currently_tracked) 
                if len(np.nonzero(reconnect_frag)[0]) > 0:
                    for gt_id in np.nonzero(reconnect_frag)[0]:
                        if gt_id in active_frag.keys():
                            # 把重新跟上以后的初始时刻下的状态重新保存上
                            active_frag[gt_id]["reconnect_frame"] = t
                            active_frag[gt_id]["reconnect_bbox"] = (data["gt_dets"][t][data["gt_ids"][t] == gt_id][0]).tolist()
                            # 事件保存→视频/f"{gt_id}".yaml→把字典写进去
                            # save_path = os.path.join(self.snapshot.eval_fields["Frag"],f"{gt_id}.yaml")
                            key = f"{active_frag[gt_id]['break_start']}-{active_frag[gt_id]['reconnect_frame']}"
                            frag_event = {key:active_frag[gt_id]}
                            if gt_id not in save_frag.keys():save_frag[gt_id]={}
                            save_frag[gt_id].update(frag_event)
                            _ = active_frag.pop(gt_id)
                            

            # Calculate and accumulate basic statistics
            num_matches = len(matched_gt_ids)
            res['CLR_TP'] += num_matches
            res['CLR_FN'] += len(gt_ids_t) - num_matches
            res['CLR_FP'] += len(tracker_ids_t) - num_matches
            if num_matches > 0:
                res['MOTP_sum'] += sum(similarity[match_rows, match_cols])

        if is_need_idsw: save_events_each_ID(save_idsw,"IDSW",self.snapshot.eval_fields["IDSW"])
        if is_frag: save_events_each_ID(save_frag,"Frag",self.snapshot.eval_fields["Frag"])

        # Calculate MT/ML/PT/Frag/MOTP
        tracked_ratio = gt_matched_count[gt_id_count > 0] / gt_id_count[gt_id_count > 0]
        res['MT'] = np.sum(np.greater(tracked_ratio, 0.8))
        res['PT'] = np.sum(np.greater_equal(tracked_ratio, 0.2)) - res['MT']
        res['ML'] = num_gt_ids - res['MT'] - res['PT']
        res['Frag'] = np.sum(np.subtract(gt_frag_count[gt_frag_count > 0], 1))
        res['MOTP'] = res['MOTP_sum'] / np.maximum(1.0, res['CLR_TP'])

        res['CLR_Frames'] = data['num_timesteps']

        # attach per-frame idsw info for downstream output (non-standard field)
        # stored as a list for JSON/CSV friendliness
        res['IDSW_per_frame'] = list(idsw_per_frame)

        # Calculate final CLEAR scores
        res = self._compute_final_fields(res)
        return res

    def combine_sequences(self, all_res):
        """Combines metrics across all sequences"""
        res = {}
        for field in self.summed_fields:
            res[field] = self._combine_sum(all_res, field)
        res = self._compute_final_fields(res)
        return res

    def combine_classes_det_averaged(self, all_res):
        """Combines metrics across all classes by averaging over the detection values"""
        res = {}
        for field in self.summed_fields:
            res[field] = self._combine_sum(all_res, field)
        res = self._compute_final_fields(res)
        return res

    def combine_classes_class_averaged(self, all_res, ignore_empty_classes=False):
        """Combines metrics across all classes by averaging over the class values.
        If 'ignore_empty_classes' is True, then it only sums over classes with at least one gt or predicted detection.
        """
        res = {}
        for field in self.integer_fields:
            if ignore_empty_classes:
                res[field] = self._combine_sum(
                    {k: v for k, v in all_res.items() if v['CLR_TP'] + v['CLR_FN'] + v['CLR_FP'] > 0}, field)
            else:
                res[field] = self._combine_sum({k: v for k, v in all_res.items()}, field)
        for field in self.float_fields:
            if ignore_empty_classes:
                res[field] = np.mean(
                    [v[field] for v in all_res.values() if v['CLR_TP'] + v['CLR_FN'] + v['CLR_FP'] > 0], axis=0)
            else:
                res[field] = np.mean([v[field] for v in all_res.values()], axis=0)
        return res

    @staticmethod
    def _compute_final_fields(res):
        """Calculate sub-metric ('field') values which only depend on other sub-metric values.
        This function is used both for both per-sequence calculation, and in combining values across sequences.
        """
        num_gt_ids = res['MT'] + res['ML'] + res['PT']
        res['MTR'] = res['MT'] / np.maximum(1.0, num_gt_ids)
        res['MLR'] = res['ML'] / np.maximum(1.0, num_gt_ids)
        res['PTR'] = res['PT'] / np.maximum(1.0, num_gt_ids)
        res['CLR_Re'] = res['CLR_TP'] / np.maximum(1.0, res['CLR_TP'] + res['CLR_FN'])
        res['CLR_Pr'] = res['CLR_TP'] / np.maximum(1.0, res['CLR_TP'] + res['CLR_FP'])
        res['MODA'] = (res['CLR_TP'] - res['CLR_FP']) / np.maximum(1.0, res['CLR_TP'] + res['CLR_FN'])
        res['MOTA'] = (res['CLR_TP'] - res['CLR_FP'] - res['IDSW']) / np.maximum(1.0, res['CLR_TP'] + res['CLR_FN'])
        res['MOTP'] = res['MOTP_sum'] / np.maximum(1.0, res['CLR_TP'])
        res['sMOTA'] = (res['MOTP_sum'] - res['CLR_FP'] - res['IDSW']) / np.maximum(1.0, res['CLR_TP'] + res['CLR_FN'])

        res['CLR_F1'] = res['CLR_TP'] / np.maximum(1.0, res['CLR_TP'] + 0.5*res['CLR_FN'] + 0.5*res['CLR_FP'])
        res['FP_per_frame'] = res['CLR_FP'] / np.maximum(1.0, res['CLR_Frames'])
        safe_log_idsw = np.log10(res['IDSW']) if res['IDSW'] > 0 else res['IDSW']
        res['MOTAL'] = (res['CLR_TP'] - res['CLR_FP'] - safe_log_idsw) / np.maximum(1.0, res['CLR_TP'] + res['CLR_FN'])
        return res
