from enum import Enum

MAX_BBOX_SIZE = 1000
COARSE_PANEL_ID = 6
COARSE_PANEL_LABEL = "Panel"

ID2LABEL_SCIPOSTGEN_LAYOUT = {
    0: "Title",
    1: "Section",
    2: "Text",
    3: "Figure",
    4: "Table",
    5: "Caption",
    # 7: "Author Info",   # HACK: for calc stats
    # 8: "List",          # HACK: for calc stats
}
LABEL2ID_SCIPOSTGEN_LAYOUT = {label: id_ for id_, label in ID2LABEL_SCIPOSTGEN_LAYOUT.items()}

ID2LABEL_SCIPOSTGEN_PAPER = {
    1: "Figure",
    2: "Table",
    3: "Caption",
}
LABEL2ID_SCIPOSTGEN_PAPER = {label: id_ for id_, label in ID2LABEL_SCIPOSTGEN_PAPER.items()}

DUMMY_LAYOUT = {
    "canvasWidth": 1000,
    "canvasHeight": 1000,
    "layoutBlocks": [
        {
            "typeId": 0,
            "layoutStyle": {
                "index": 0,
                "bbox": {
                    "left": 0.0,
                    "top": 0.0,
                    "width": 1000.0,
                    "height": 1000.0,
                }
            },
            "blockType": "Title",
        }
    ],
}

class GPT5Params(Enum):
    MODEL = ""
    MAX_TOKENS = 4000
    FREQUENCY_PENALTY = 0
    PRESENCE_PENALTY = 0
    NUM_RETURNS = 3
    SEED = 42
