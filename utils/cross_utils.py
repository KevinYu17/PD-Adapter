def build_class_mapping_N2S(nyu_classes, sun_classes):
    mapping = {}
    common_classes = []

    # 手动处理同义词
    name_map = {
        "refridgerator": "fridge",
        "television": "tv",
        "floor mat": "floor_mat",
        "night stand": "night_stand",
        "shower curtain": "shower_curtain",
    }

    # normalize NYU
    nyu_norm = []
    for c in nyu_classes:
        c_new = name_map.get(c, c)
        nyu_norm.append(c_new)

    # 建立 mapping: SUN -> NYU
    for i, sun_c in enumerate(sun_classes):
        if sun_c in nyu_norm:
            nyu_idx = nyu_norm.index(sun_c)
            mapping[i] = nyu_idx
            common_classes.append(sun_c)
        else:
            mapping[i] = -1  # ignore

    return mapping, common_classes


def build_class_mapping_S2N(nyu_classes, sun_classes):
    mapping = {}
    common_classes = []

    # 同义词（方向不用变）
    name_map = {
        "refridgerator": "fridge",
        "television": "tv",
        "floor mat": "floor_mat",
        "night stand": "night_stand",
        "shower curtain": "shower_curtain",
    }

    # normalize NYU
    nyu_norm = []
    for c in nyu_classes:
        c_new = name_map.get(c, c)
        nyu_norm.append(c_new)

    # 建立 mapping: NYU -> SUN
    for i, nyu_c in enumerate(nyu_norm):
        if nyu_c in sun_classes:
            sun_idx = sun_classes.index(nyu_c)
            mapping[i] = sun_idx
            common_classes.append(nyu_c)
        else:
            mapping[i] = -1  # ignore（这3个other类）

    return mapping, common_classes