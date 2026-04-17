# 通用绘图工具脚本
# 每个帧级别的指标错误条目都要用到的操作：图像上标注条目并用放大子图进行表示。
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes

# 可视化单个错误条目的参数设置
VISUAL_SETTING = {
    'standard_resolution':[1920,1080],  # 图像保存标准分辨率：[W,H]
    'zoom_thre_ratio':0.1,  # 使用放大子图的目标尺寸比临界阈值，小于该比例时可视化。
    'zoom_area':3, # 子图区域尺寸相对原目标物边界框尺寸的比例
    'zoom_factor':3, # 放大子图的放大系数
    }  

def annotate_object_with_zoom(img_path,bboxes,save_path,texts=None,colors=None):
    """在图像上标注条目，必要的时候引入放大子图。
    
    Args:
        img_path (str): 图像路径
        bbox (list): 边界框列表，格式 [[x1,y1,w1,h1], [x2,y2,w2,h2]]
                     单个 bbox 时也建议传入二维列表，如 [[x,y,w,h]]
        save_path (str): 结果保存路径
        text (str): 在图像上添加的文字信息
    """
     # ========== 1. 输入格式标准化 ==========
    # 确保 bboxes 是二维列表
    if bboxes and isinstance(bboxes[0], (int, float)):
        bboxes = [bboxes]
    
    num_bboxes = len(bboxes)
    
    # 默认颜色
    if colors is None:
        colors = ["red", "blue"] if num_bboxes == 2 else ["red"]
    else:
        colors = colors[:num_bboxes]

    # 默认文本
    if texts is None:
        texts = [""] * num_bboxes
    else:
        texts = texts[:num_bboxes]

    # ========== 2. 读取并插值图像 ==========
    img = cv2.imread(img_path)[:,:,::-1]  # BGR→RGB
    img, bboxes = interpolate_img_anno(img,bboxes)

    # ========== 3. 计算最小外接矩形（用于子图判断） ==========
    merged_bbox = get_merged_bbox(bboxes)  # 两个 bbox 的最小外接矩形

    # ========== 4. 创建画布并显示图像 ==========
    _,ax_main = plt.subplots(nrows=1,ncols=1,figsize=(10,6))
    ax_main.imshow(img)

    # ========== 5. 在主图上绘制所有 bbox ==========
    ax_process(ax_main, [0,0,img.shape[1],img.shape[0]], bboxes, texts, colors, False)
    # ========== 6. 判断是否需要添加放大子图（基于合并后的 bbox） ==========
    merged_w, merged_h = merged_bbox[2], merged_bbox[3]
    is_add = is_add_zoom([img.shape[0],img.shape[1]], [merged_h,merged_w])
    # 7.1 若不添加，直接保存图像，并返回
    if not is_add:
        plt.savefig(save_path)
        plt.close()
        return
    
    # ========== 7. 添加放大子图 ==========
    #     (1) 计算子图的ROI（基于合并后的 bbox）
    zoom_area_ratio = VISUAL_SETTING['zoom_area']
    zoom_area = get_zoom_bbox(merged_bbox, zoom_area_ratio,img.shape)  # → (x1, y1, x2, y2)
    #     (2) 将子图的 ROI 在原图上画出来（绿色边框）
    zoom_bbox = x1y1x2y2_to_xywh(zoom_area)  # → (x, y, w, h)
    add_bbox_to_ax(ax_main,zoom_bbox,color='g')
    #     (2) 构造子图，并和原画布绑定。
    zoom_locate = judge_zoom_locate(zoom_area,img.shape)
    ax_insert = zoomed_inset_axes(ax_main, zoom=VISUAL_SETTING['zoom_factor'], loc=zoom_locate)
    ax_insert.imshow(img)
    #     (3) 子图坐标轴，显示效果调整。并再在子图上画出标注。
    ax_process(ax_insert, zoom_area, bboxes, texts, colors, is_small_fig = True)
    
    # ========== 8. 可选：添加全局文字说明 ==========
    if texts and any(texts):
        # 在图像左上角添加汇总信息
        summary_text = " | ".join([str(t) for t in texts if t])
        ax_add_text(ax_main, summary_text)
        
    # ========== 9. 保存并关闭 ==========
    plt.savefig(save_path)
    plt.close()


def interpolate_img_anno(img, bboxes):
    """将图像和标注插值到标准分辨率

    Args:
        img (cv:Mat): opencv读取的图像
        bboxes: 边界框列表，每个格式为 [x, y, w, h]
    return:
        std_img:插值为标准分辨率的图像
        std_bbox:相应于标准分辨率的边界框
    """
    W_S,H_S = VISUAL_SETTING['standard_resolution']  # 标准分辨率
    H,W = img.shape[0],img.shape[1]  # 当前图像的分辨率
    if W_S == W and H_S == H:  # 已经是标准分辨率，直接返回
        return img, bboxes
    # 1. 图像插值
    std_img = cv2.resize(img,dsize=(W_S,H_S))
    # 2. 边界框插值
    s_w ,s_h = W_S / W, H_S / H
    std_bboxes = []
    for bbox in bboxes:
        bbox_x = bbox[0] * s_w  # x/W=x'/W'→x'=x·(W'/W)
        bbox_w = bbox[2] * s_w  # w/W=w'/W'→w'=w·(W'/W)
        bbox_y = bbox[1] * s_h  # y/H=y'/H'→y'=y·(H'/H)
        bbox_h = bbox[3] * s_h  # h/H=h'/H'→h'=h·(H'/H)
        std_bbox = [bbox_x,bbox_y,bbox_w,bbox_h]
        std_bboxes.append(std_bbox)
    return std_img, std_bboxes


def get_merged_bbox(bboxes):
    """
    计算多个边界框的最小外接矩形
    
    Args:
        bboxes: 边界框列表，每个格式为 [x, y, w, h]
    
    Returns:
        最小外接矩形 [x, y, w, h]
    """
    if not bboxes:
        return [0, 0, 0, 0]
    
    if len(bboxes) == 1:
        return bboxes[0].copy()
    
    # 计算所有 bbox 的边界
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[0] + b[2] for b in bboxes)
    y2 = max(b[1] + b[3] for b in bboxes)
    
    return [x1, y1, x2 - x1, y2 - y1]


def ax_process(ax, ROI_area, bboxes, texts, colors, is_small_fig = False):
    """画布里的子图处理函数。

    Args:
        ax (axis): 画布fig的子图对象
        ROI_area (tuple): 子图绑定图像区域的边框→[x1,y1,x2,y2]
        bboxes (list): 边界框列表
        texts: 每个边界框对应的文字列表
        colors: 每个边界框的颜色列表
        is_small_fig (bool): 是否为子图的标志位
    """
    # 1. 让图像在画布里全屏显示，去除多余的空白和坐标轴。
    plt.subplots_adjust(left=0, right=1, bottom=0, top=1)  # 去除画布边距
    ax.set_axis_off()  # 完全关闭坐标轴（包括边框）
    ax.set_xticklabels('')  # 去除x轴刻度线
    ax.set_yticklabels('')  # 去除y轴刻度线
    ax.set_xlim(ROI_area[0], ROI_area[2])  # 设置x轴显示范围与图像的宽匹配
    ax.set_ylim(ROI_area[3], ROI_area[1])  # 设置y轴显示范围与图像的高匹配。注意Y轴方向
    
    # 2. 添加物体标识
    # 2. 添加所有边界框
    for bbox, text, color in zip(bboxes, texts, colors):
        add_bbox_to_ax(ax, bbox, color, text)
    
    # 3. 设置边框
    if is_small_fig:
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        
        # 画四条边
        color, linewidth = 'green', 3
        ax.plot([xlim[0], xlim[1]], [ylim[0], ylim[0]], 
            color=color, linewidth=linewidth)  # 底边
        ax.plot([xlim[0], xlim[1]], [ylim[1], ylim[1]], 
                color=color, linewidth=linewidth)  # 顶边
        ax.plot([xlim[0], xlim[0]], [ylim[0], ylim[1]], 
                color=color, linewidth=linewidth)  # 左边
        ax.plot([xlim[1], xlim[1]], [ylim[0], ylim[1]], 
                color=color, linewidth=linewidth)  # 右边


def add_bbox_to_ax(ax,bbox,color,text=""):
    """在图像上添加边界框标识
    ax:(axis) 画布fig的子图像
    bbox:(x,y,w,h) 待显示的边界框
    color:str 边界框显示颜色
    text:str 标注文字
    """
    rect = patches.Rectangle(xy=[bbox[0],bbox[1]],width=bbox[2],height=bbox[3],
                             linewidth=2, edgecolor=color, facecolor='none')
    ax.add_patch(rect)
    # 添加文字标签（如果有）
    if text:
        # 文字位置：边界框左上角外侧
        text_x, text_y = bbox[0], bbox[1] - 5
        
        # 确保文字不超出图像上边界
        ylim = ax.get_ylim()
        if text_y < ylim[1]:  # 注意 y 轴方向
            text_y = bbox[1] + bbox[3] + 5
        ax.text(text_x, text_y, text, 
                fontsize=10, color=color, weight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor=color))
    

def is_add_zoom(img_shape,bbox_shape):
    """是否添加放大子图的函数

    Args:
        img_shape (tuple): 图像尺寸→(H,W)
        bbox_shape (tuple): 边界框尺寸→(h,w)
    return:
        is_add (bool): 添加子图的判断标志位
    """
    H,W = img_shape
    h,w = bbox_shape
    zoom_thre = VISUAL_SETTING['zoom_thre_ratio']
    # 当目标物边界框尺寸和图像尺寸的比例小于阈值时，添加放大子图。否则不加。
    if min(h/H,w/W) <= zoom_thre - 1e-5:
        is_add = True
    else:
        is_add = False
    return is_add


def get_zoom_bbox(object_bbox,scale_factor,img_shape):
    """
    brief:
        通过物体的边界框坐标获取可视化区域的边界框坐标
    Args:
        object_bbox (tuple): (x1,y1,w,h)为物体的边界框坐标
        scale_factor (float): 放大区域相比边界框的尺度缩放倍数.
        shape (tuple) : 原图像尺寸→(H,W)
    return:
        vis_bbox (tuple): (x1,y1,w,h)为放大区域的边界框坐标
    """
    H,W,_ = img_shape
    x1_bbox,y1_bbox,w_bbox,h_bbox = object_bbox
    # 1.1 物体边界框在原图像的中心点坐标
    cx_bbox = x1_bbox + w_bbox / 2
    cy_bbox = y1_bbox + h_bbox / 2
    # 1.2 通过缩放倍数计算可视化区域的高和宽
    w_vis = w_bbox * scale_factor
    h_vis = h_bbox * scale_factor
    # 1.3 计算可视化区域的左上角和右下角坐标
    x1_vis = max(0,cx_bbox - w_vis / 2)
    y1_vis = max(0,cy_bbox - h_vis / 2)
    x2_vis = min(cx_bbox + w_vis / 2,W)
    y2_vis = min(cy_bbox + h_vis / 2,H)
    # 返回结果
    return (x1_vis,y1_vis,x2_vis,y2_vis)


def x1y1x2y2_to_xywh(x1y1x2y2):
    """边界框由(x1,y1,x2,y2)坐标转化为(x1,y1,w,h)坐标

    Args:
        x1y1x2y2 (tuple): 坐标为(x1,y1,x2,y2)的边界框
    return:
        x1y1wh (tuple): 坐标为(x,y,w,h)的边界框
    """
    x1,y1,x2,y2 = x1y1x2y2  # 读取x1、y1、x2、y2
    w, h = x2 - x1, y2 - y1  # 计算宽度和高度
    x1y1wh = (x1,y1,w,h)  # 构造(x,y,w,h)坐标并返回
    return x1y1wh


def judge_zoom_locate(ROI_bbox,img_shape):
    """根据显示ROI在图像中的位置判断子图显示方位

    Args:
        ROI_bbox (tuple): → (x1,y1,x2,y2): 可视化区域的边界框坐标
        img_shape (tuple): → (W,H): 原图像尺寸
    return:
        zoom_locate (str): → 子图位置
        可选参数设置：'upper left' 、 'upper right' 、 'lower left' or 'lower right'
    """
    x1, y1, x2, y2 = ROI_bbox  # 读取可视化区域的左上角坐标和右下角坐标
    bbox_cx, bbox_cy = (x1 + x2) // 2 ,(y1 + y2) // 2  # 获取边界框的中心点坐标
    img_cx, img_cy = img_shape[1] // 2 , img_shape[0] // 2  # 图像的中心点坐标
    
    # “四象限”法判断子图的方位
    if bbox_cx < img_cx and bbox_cy < img_cy:  # 若ROI在左上角，则子图在右下角
        zoom_locate = 'lower right'
    elif bbox_cx >= img_cx and bbox_cy < img_cy:  # 若ROI在右上角，则子图在左下角
        zoom_locate = 'lower left'
    elif bbox_cx < img_cx and bbox_cy >= img_cy:  # 若ROI在左下角，则子图在右上角
        zoom_locate = 'upper right'
    elif bbox_cx >= img_cx and bbox_cy >= img_cy:  # 若ROI在右下角，则子图在左上角
        zoom_locate = 'upper left'
    return zoom_locate


def ax_add_text(ax, test):
    """在画布显示的图像上添加文字信息

    Args:
        ax (axis): 画布fig的子图对象
        test (str): 子图像上要增添的文字信息
    """
    ax.text(0.5,                  # x位置（0-1之间，0.5是水平居中）
                0.02,                 # y位置（0-1之间，0.02是底部）
                f"{test}",    # 文字内容：帧序号
                transform=ax.transAxes,  # 关键！使用相对坐标系
                ha='center',          # 水平对齐方式：'center', 'left', 'right'
                va='bottom',          # 垂直对齐方式：'bottom', 'top', 'center'
                fontsize=20,          # 字体大小
                bbox=dict(facecolor='white', alpha=0.8, 
                            edgecolor='white', boxstyle='round,pad=0.5')  # 可选：添加背景框
        )