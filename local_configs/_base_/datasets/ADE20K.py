from .. import *

# Dataset config
"""Dataset Path"""
C.dataset_name = "ADE20K"
C.dataset_path = osp.join(C.root_dir, "ADEChallengeData2016")
C.rgb_root_folder = osp.join(C.dataset_path, "images")
C.rgb_format = ".jpg"
C.gt_root_folder = osp.join(C.dataset_path, "annotations")
C.gt_format = ".png"
C.gt_transform = True
# True when label 0 is invalid, you can also modify the function _transform_gt in dataloader.RGBXDataset
# ADE20K的标签从1开始，0是背景
C.x_root_folder = ""  # ADE20K没有深度信息
C.x_format = ""
C.x_is_single_channel = False
# 创建训练和验证文本文件的路径
C.train_source = osp.join(C.dataset_path, "train.txt")
C.eval_source = osp.join(C.dataset_path, "val.txt")
C.is_test = True
C.num_train_imgs = 20210  # ADE20K训练集图像数量
C.num_eval_imgs = 2000   # ADE20K验证集图像数量
C.num_classes = 150      # ADE20K有150个类别
C.x_modal = ["d"]        # 保持与原代码兼容

# 从objectInfo150.txt读取类名
C.class_names = [
    "wall", "building, edifice", "sky", "floor, flooring", "tree", "ceiling", "road, route", "bed", 
    "windowpane, window", "grass", "cabinet", "sidewalk, pavement", 
    "person, individual, someone, somebody, mortal, soul", "earth, ground", "door, double door", 
    "table", "mountain, mount", "plant, flora, plant life", "curtain, drape, drapery, mantle, pall", 
    "chair", "car, auto, automobile, machine, motorcar", "water", "painting, picture", 
    "sofa, couch, lounge", "shelf", "house", "sea", "mirror", "rug, carpet, carpeting", "field", 
    "armchair", "seat", "fence, fencing", "desk", "rock, stone", "wardrobe, closet, press", 
    "lamp", "bathtub, bathing tub, bath, tub", "railing, rail", "cushion", "base, pedestal, stand", 
    "box", "column, pillar", "signboard, sign", "chest of drawers, chest, bureau, dresser", 
    "counter", "sand", "sink", "skyscraper", "fireplace, hearth, open fireplace", 
    "refrigerator, icebox", "grandstand, covered stand", "path", "stairs, steps", "runway", 
    "case, display case, showcase, vitrine", "pool table, billiard table, snooker table", 
    "pillow", "screen door, screen", "stairway, staircase", "river", "bridge, span", "bookcase", 
    "blind, screen", "coffee table, cocktail table", "toilet, can, commode, crapper, pot, potty, stool, throne", 
    "flower", "book", "hill", "bench", "countertop", "stove, kitchen stove, range, kitchen range, cooking stove", 
    "palm, palm tree", "kitchen island", "computer, computing machine, computing device, data processor, electronic computer, information processing system", 
    "swivel chair", "boat", "bar", "arcade machine", "hovel, hut, hutch, shack, shanty", 
    "bus, autobus, coach, charabanc, double-decker, jitney, motorbus, motorcoach, omnibus, passenger vehicle", 
    "towel", "light, light source", "truck, motortruck", "tower", "chandelier, pendant, pendent", 
    "awning, sunshade, sunblind", "streetlight, street lamp", "booth, cubicle, stall, kiosk", 
    "television receiver, television, television set, tv, tv set, idiot box, boob tube, telly, goggle box", 
    "airplane, aeroplane, plane", "dirt track", "apparel, wearing apparel, dress, clothes", "pole", 
    "land, ground, soil", "bannister, banister, balustrade, balusters, handrail", 
    "escalator, moving staircase, moving stairway", "ottoman, pouf, pouffe, puff, hassock", 
    "bottle", "buffet, counter, sideboard", "poster, posting, placard, notice, bill, card", 
    "stage", "van", "ship", "fountain", "conveyer belt, conveyor belt, conveyer, conveyor, transporter", 
    "canopy", "washer, automatic washer, washing machine", "plaything, toy", 
    "swimming pool, swimming bath, natatorium", "stool", "barrel, cask", "basket, handbasket", 
    "waterfall, falls", "tent, collapsible shelter", "bag", "minibike, motorbike", "cradle", 
    "oven", "ball", "food, solid food", "step, stair", "tank, storage tank", 
    "trade name, brand name, brand, marque", "microwave, microwave oven", "pot, flowerpot", 
    "animal, animate being, beast, brute, creature, fauna", "bicycle, bike, wheel, cycle", 
    "lake", "dishwasher, dish washer, dishwashing machine", "screen, silver screen, projection screen", 
    "blanket, cover", "sculpture", "hood, exhaust hood", "sconce", "vase", 
    "traffic light, traffic signal, stoplight", "tray", 
    "ashcan, trash can, garbage can, wastebin, ash bin, ash-bin, ashbin, dustbin, trash barrel, trash bin", 
    "fan", "pier, wharf, wharfage, dock", "crt screen", "plate", "monitor, monitoring device", 
    "bulletin board, notice board", "shower", "radiator", "glass, drinking glass", "clock", "flag"
]

"""Image Config"""
C.background = 255
C.image_height = 480
C.image_width = 640
C.norm_mean = np.array([0.485, 0.456, 0.406])
C.norm_std = np.array([0.229, 0.224, 0.225])
